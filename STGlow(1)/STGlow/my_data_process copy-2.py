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

# MAX_SPEED = 3.0              # 行人最大速度 m/s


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
        # 如果轨迹太短，加速度设为0
        acc[0] = 0

    return acc


# =========================
# 轨迹平滑
# =========================
def smooth_trajectory(pos):

    if len(pos) < 9:
        return pos

    x = savgol_filter(pos[:, 0], 9, 3)
    y = savgol_filter(pos[:, 1], 9, 3)

    return np.stack([x, y], axis=1)


# =========================
# 处理单个 txt 文件
# =========================
def process_single_txt(txt_path):

    data = np.loadtxt(txt_path, comments="#")

    assert data.shape[1] == 8, f"{txt_path} 列数错误"

    ped_dict = {}

    for row in data:
        ped_id = int(row[1])

        if ped_id not in ped_dict:
            ped_dict[ped_id] = []

        ped_dict[ped_id].append(row)

    traj_segments = []

    for ped_id, rows in ped_dict.items():

        rows = sorted(rows, key=lambda x: int(x[0]))

        # -------------------------
        # 提取位置
        # -------------------------
        pos = np.array([[r[2], r[4]] for r in rows], dtype=np.float32)
        
        # 检查轨迹长度，太短的轨迹跳过
        if len(pos) < 2:
            continue

        # -------------------------
        # 轨迹平滑
        # -------------------------
        pos = smooth_trajectory(pos)

        # -------------------------
        # 重新计算速度
        # -------------------------
        vel = np.zeros_like(pos)

        if len(pos) >= 2:
            vel[1:] = (pos[1:] - pos[:-1]) / TIME_INTERVAL
            vel[0] = vel[1]
        else:
            vel[0] = 0

        # -------------------------
        # 速度异常过滤
        # -------------------------
        speed = np.linalg.norm(vel, axis=1)

    

        # -------------------------
        # 计算加速度
        # -------------------------
        acc = compute_acceleration(vel)

        # -------------------------
        # 拼接 6维特征
        # -------------------------
        full_traj = np.concatenate([pos, vel, acc], axis=1)

        L = full_traj.shape[0]

        # -------------------------
        # 滑动窗口切分
        # -------------------------
        for start in range(0, L - MIN_LEN, STEP):

            end = start + MAX_LEN

            if end > L:
                end = L

            seg = full_traj[start:end]

            if seg.shape[0] >= MIN_LEN:
                traj_segments.append(seg)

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

    # =========================
    # 处理所有txt
    # =========================
    for i, txt in enumerate(txt_files, 1):
        try:
            segs = process_single_txt(txt)
            all_segments.extend(segs)
            print(f"进度: {i}/{len(txt_files)} - 文件: {os.path.basename(txt)} - 提取轨迹段数: {len(segs)}")
        except Exception as e:
            print(f"处理文件 {txt} 时出错: {e}")
            continue

    print(f"合法轨迹段总数：{len(all_segments)}")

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
    print("\n" + "="*50)
    print(f"训练集轨迹数：{len(train_data)}")
    print(f"测试集轨迹数：{len(test_data)}")
    print(f"总轨迹数：{len(train_data) + len(test_data)}")
    
    # 输出轨迹形状示例
    if train_data:
        print(f"\n轨迹形状示例：{train_data[0]['self_traj'].shape}")
        print(f"特征维度：[x, y, vx, vy, ax, ay]")
    
    print("="*50)
    print(f"\n文件已保存：")
    print(f"  - {TRAIN_PKL}")
    print(f"  - {TEST_PKL}")


if __name__ == "__main__":
    main()