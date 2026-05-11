import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from scipy.signal import savgol_filter


# =========================
# 参数配置
# =========================
MAX_LEN = 90
MIN_LEN = 30
STEP = 20

TIME_INTERVAL = 1.0 / 30.0   # 30FPS

# 静止轨迹判断参数
MIN_MOVEMENT_DISTANCE = 1.0   # 最小累计移动距离（米）
MIN_DISPERSION = 0.3          # 最小位置分散度（标准差阈值）
MIN_VELOCITY_VARIANCE = 0.01  # 最小速度方差
MIN_ACTIVE_RATIO = 0.3        # 活跃帧比例（速度>阈值)


# =========================
# 加速度计算
# =========================
def compute_acceleration(velocity):
    acc = np.zeros_like(velocity, dtype=np.float32)

    if velocity.shape[0] >= 2:
        acc[1:] = (velocity[1:] - velocity[:-1]) / TIME_INTERVAL
        if acc.shape[0] > 1:
            acc[0] = acc[1]
    else:
        acc[0] = 0

    return acc


# =========================
# 轨迹平滑（增强版）
# =========================
def smooth_trajectory_enhanced(pos):
    """
    增强的轨迹平滑函数
    """
    if len(pos) < 15:
        return pos
    
    try:
        window_length = min(15, len(pos) - (len(pos) % 2 == 0))
        if window_length < 5:
            return pos
            
        x = savgol_filter(pos[:, 0], window_length, 3)
        y = savgol_filter(pos[:, 1], window_length, 3)
        
        if len(pos) > 30:
            window_length2 = min(21, len(pos) - (len(pos) % 2 == 0))
            x = savgol_filter(x, window_length2, 4)
            y = savgol_filter(y, window_length2, 4)
        
        return np.stack([x, y], axis=1)
    except Exception as e:
        print(f"平滑失败，使用原始轨迹: {e}")
        return pos


# =========================
# 判断轨迹是否静止（改进版）
# =========================
def is_static_trajectory(pos, vel):
    """
    判断轨迹是否基本静止不动
    使用多种统计指标综合判断
    
    参数:
        pos: 位置数组 (N, 2)
        vel: 速度数组 (N, 2)
    
    返回:
        is_static: 是否静止
        stats: 各种统计指标的字典
    """
    
    # 1. 累计移动距离
    total_distance = 0
    for i in range(1, len(pos)):
        total_distance += np.linalg.norm(pos[i] - pos[i-1])
    
    # 2. 位置分散度（标准差）
    pos_std_x = np.std(pos[:, 0])
    pos_std_y = np.std(pos[:, 1])
    pos_dispersion = np.sqrt(pos_std_x**2 + pos_std_y**2)
    
    # 3. 速度统计
    speeds = np.linalg.norm(vel, axis=1)
    avg_speed = np.mean(speeds)
    max_speed = np.max(speeds)
    speed_variance = np.var(speeds)
    
    # 4. 活跃帧比例（速度大于阈值的帧数比例）
    active_threshold = 0.1  # 0.1 m/s
    active_ratio = np.sum(speeds > active_threshold) / len(speeds)
    
    # 5. 方向变化
    if len(pos) >= 3:
        # 计算方向向量
        directions = np.diff(pos, axis=0)
        direction_norms = np.linalg.norm(directions, axis=1, keepdims=True)
        # 避免除零
        direction_norms[direction_norms == 0] = 1
        unit_directions = directions / direction_norms
        
        # 方向变化率（角度变化）
        direction_changes = []
        for i in range(1, len(unit_directions)):
            dot_product = np.clip(np.dot(unit_directions[i], unit_directions[i-1]), -1, 1)
            angle = np.arccos(dot_product)
            direction_changes.append(angle)
        
        avg_direction_change = np.mean(direction_changes) if direction_changes else 0
        max_direction_change = np.max(direction_changes) if direction_changes else 0
    else:
        avg_direction_change = 0
        max_direction_change = 0
    
    # 6. 轨迹包围盒面积
    bbox_width = np.max(pos[:, 0]) - np.min(pos[:, 0])
    bbox_height = np.max(pos[:, 1]) - np.min(pos[:, 1])
    bbox_area = bbox_width * bbox_height
    
    # 综合判断静止的条件
    static_conditions = [
        total_distance < MIN_MOVEMENT_DISTANCE,           # 累计移动距离太小
        pos_dispersion < MIN_DISPERSION,                   # 位置过于集中
        speed_variance < MIN_VELOCITY_VARIANCE,            # 速度变化太小
        active_ratio < MIN_ACTIVE_RATIO,                    # 活跃帧比例太低
        max_speed < 0.2,                                    # 最大速度太小
        bbox_area < 0.5,                                    # 活动范围太小
    ]
    
    # 如果满足多个条件，认为是静止轨迹
    is_static = sum(static_conditions) >= 3
    
    # 收集统计信息
    stats = {
        'total_distance': total_distance,
        'pos_dispersion': pos_dispersion,
        'avg_speed': avg_speed,
        'max_speed': max_speed,
        'speed_variance': speed_variance,
        'active_ratio': active_ratio,
        'avg_direction_change': avg_direction_change,
        'max_direction_change': max_direction_change,
        'bbox_area': bbox_area,
        'static_conditions_met': sum(static_conditions),
        'static_conditions': static_conditions
    }
    
    return is_static, stats


# =========================
# 处理单个 txt 文件
# =========================
def process_single_txt(txt_path, debug=False):

    data = np.loadtxt(txt_path, comments="#")

    assert data.shape[1] == 8, f"{txt_path} 列数错误"

    ped_dict = {}

    for row in data:
        ped_id = int(row[1])

        if ped_id not in ped_dict:
            ped_dict[ped_id] = []

        ped_dict[ped_id].append(row)

    traj_segments = []
    
    if debug:
        print(f"\n{'='*60}")
        print(f"处理文件: {os.path.basename(txt_path)}")
        print(f"{'='*60}")

    for ped_id, rows in ped_dict.items():

        rows = sorted(rows, key=lambda x: int(x[0]))

        # -------------------------
        # 提取位置
        # -------------------------
        pos = np.array([[r[2], r[4]] for r in rows], dtype=np.float32)
        
        # 检查轨迹长度
        if len(pos) < MIN_LEN:
            if debug:
                print(f"\n行人 {ped_id:3d}: 轨迹太短 ({len(pos)} < {MIN_LEN}) - 跳过")
            continue

        # -------------------------
        # 增强的轨迹平滑
        # -------------------------
        original_pos = pos.copy()
        pos_smoothed = smooth_trajectory_enhanced(pos)

        # -------------------------
        # 重新计算速度
        # -------------------------
        vel = np.zeros_like(pos_smoothed)

        if len(pos_smoothed) >= 2:
            vel[1:] = (pos_smoothed[1:] - pos_smoothed[:-1]) / TIME_INTERVAL
            vel[0] = vel[1]
        else:
            vel[0] = 0

        # -------------------------
        # 判断整个轨迹是否静止
        # -------------------------
        is_static_full, full_stats = is_static_trajectory(pos_smoothed, vel)
        
        if debug:
            print(f"\n行人 {ped_id:3d}: 原始长度={len(original_pos)}")
            print(f"  累计移动距离: {full_stats['total_distance']:.3f} m")
            print(f"  位置分散度: {full_stats['pos_dispersion']:.3f} m")
            print(f"  平均速度: {full_stats['avg_speed']:.3f} m/s")
            print(f"  最大速度: {full_stats['max_speed']:.3f} m/s")
            print(f"  速度方差: {full_stats['speed_variance']:.6f}")
            print(f"  活跃帧比例: {full_stats['active_ratio']:.3f}")
            print(f"  平均方向变化: {full_stats['avg_direction_change']:.3f} rad")
            print(f"  包围盒面积: {full_stats['bbox_area']:.3f} m²")
            print(f"  满足静止条件数: {full_stats['static_conditions_met']}/7")
            
        if is_static_full:
            if debug:
                print(f"  → 判定为静止轨迹，跳过")
            continue

        # -------------------------
        # 计算加速度
        # -------------------------
        acc = compute_acceleration(vel)

        # -------------------------
        # 拼接 6维特征
        # -------------------------
        full_traj = np.concatenate([pos_smoothed, vel, acc], axis=1)

        L = full_traj.shape[0]

        # -------------------------
        # 滑动窗口切分
        # -------------------------
        segment_count = 0
        for start in range(0, L - MIN_LEN + 1, STEP):
            end = min(start + MAX_LEN, L)
            seg = full_traj[start:end]
            
            if seg.shape[0] >= MIN_LEN:
                # 对切分的段也进行静止判断
                seg_pos = seg[:, :2]
                seg_vel = seg[:, 2:4]
                seg_is_static, seg_stats = is_static_trajectory(seg_pos, seg_vel)
                
                if not seg_is_static:
                    traj_segments.append(seg)
                    segment_count += 1
                elif debug:
                    print(f"    切分段 [{start}:{end}]: 静止 (满足条件数: {seg_stats['static_conditions_met']})")
        
        if debug and segment_count > 0:
            print(f"  → 成功提取 {segment_count} 个非静止轨迹段")

    return traj_segments


# =========================
# 主流程
# =========================
def main():

    TXT_DIR_PATH = "/home/pc/code/catkin_ws/src/ORB_SLAM3/轨迹数据集"

    TRAIN_PKL = "train.pkl"
    TEST_PKL = "test.pkl"

    all_segments = []

    # 检查目录是否存在
    if not os.path.exists(TXT_DIR_PATH):
        print(f"错误：目录不存在 - {TXT_DIR_PATH}")
        return

    txt_files = [
        os.path.join(TXT_DIR_PATH, f)
        for f in os.listdir(TXT_DIR_PATH)
        if f.endswith(".txt")
    ]

    print(f"发现 {len(txt_files)} 个 txt 文件")

    # 统计信息
    total_files = len(txt_files)
    files_with_data = 0

    # =========================
    # 处理所有txt
    # =========================
    for i, txt in enumerate(txt_files, 1):
        try:
            # 前几个文件开启debug
            debug = i <= 3
            segs = process_single_txt(txt, debug=debug)
            
            if len(segs) > 0:
                files_with_data += 1
            
            all_segments.extend(segs)
            print(f"进度: {i}/{total_files} - 文件: {os.path.basename(txt)} - 提取轨迹段数: {len(segs)}")
        except Exception as e:
            print(f"处理文件 {txt} 时出错: {e}")
            continue

    print(f"\n处理完成！")
    print(f"有效文件数: {files_with_data}/{total_files}")
    print(f"合法轨迹段总数: {len(all_segments)}")

    if len(all_segments) == 0:
        print("没有有效轨迹")
        return

    # =========================
    # 划分训练 / 测试
    # =========================
    train_segs, test_segs = train_test_split(
        all_segments,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )

    # =========================
    # 构建数据结构
    # =========================
    def build_dataset(segs, start_id):

        dataset = []
        tid = start_id

        for traj in segs:
            dataset.append({
                "target_id": tid,
                "self_traj": traj,
                "neighbor_count": 0,
                "neighbor_trajs": []
            })
            tid += 1

        return dataset, tid

    train_data, next_id = build_dataset(train_segs, start_id=0)
    test_data, _ = build_dataset(test_segs, start_id=next_id)

    # =========================
    # 保存
    # =========================
    with open(TRAIN_PKL, "wb") as f:
        pickle.dump(train_data, f)

    with open(TEST_PKL, "wb") as f:
        pickle.dump(test_data, f)

    # =========================
    # 输出统计
    # =========================
    print("\n" + "="*60)
    print(f"{'数据集统计':^60}")
    print("="*60)
    print(f"训练集轨迹数: {len(train_data)}")
    print(f"测试集轨迹数: {len(test_data)}")
    print(f"总轨迹数: {len(train_data) + len(test_data)}")
    
    if train_data:
        sample_traj = train_data[0]['self_traj']
        print(f"\n轨迹形状示例: {sample_traj.shape}")
        print(f"特征维度: [x, y, vx, vy, ax, ay]")
        
        all_lengths = [len(d['self_traj']) for d in train_data]
        print(f"\n轨迹长度统计:")
        print(f"  - 最小长度: {min(all_lengths)}")
        print(f"  - 最大长度: {max(all_lengths)}")
        print(f"  - 平均长度: {np.mean(all_lengths):.1f}")
    
    print("="*60)
    print(f"\n文件已保存:")
    print(f"  - {TRAIN_PKL}")
    print(f"  - {TEST_PKL}")


if __name__ == "__main__":
    main()