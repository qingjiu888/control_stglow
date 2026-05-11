import pickle
import numpy as np
from sklearn.model_selection import train_test_split

def load_homography_matrix(h_file_path):
    """加载H.txt中的单应矩阵（3x3）"""
    H = np.loadtxt(h_file_path)
    assert H.shape == (3, 3), "H.txt 格式错误，需为3x3矩阵"
    return H

def image_to_world_coords(image_coords, H):
    """图像坐标 → 世界坐标（使用单应矩阵H）"""
    n_points = image_coords.shape[0]
    homogeneous_coords = np.hstack([image_coords, np.ones((n_points, 1))])
    world_homogeneous = H @ homogeneous_coords.T
    world_coords = world_homogeneous[:2, :].T / world_homogeneous[2, :].reshape(-1, 1)
    return world_coords

def load_obsmat_data(obsmat_file_path):
    """加载obsmat.txt数据，返回{pedestrian_id: {'frame': 帧号数组, 'image_coords': (N,2)坐标数组}}"""
    data = np.loadtxt(obsmat_file_path)
    assert data.shape[1] == 8, "obsmat.txt 格式错误，需为8列数据"
    
    ped_data = {}
    for row in data:
        frame = int(row[0])
        ped_id = int(row[1])
        pos_x = row[2]
        pos_y = row[4]
        v_x = row[5]  # 从obsmat第6列读取x方向原始速度
        v_y = row[7]  # 从obsmat第8列读取y方向原始速度
        
        if ped_id not in ped_data:
            ped_data[ped_id] = {'frame': [], 'image_coords': [], 'velocity': []}
        ped_data[ped_id]['frame'].append(frame)
        ped_data[ped_id]['image_coords'].append([pos_x, pos_y])
        ped_data[ped_id]['velocity'].append([v_x, v_y])  # 存储原始速度
    
    # 按帧号排序并转换为numpy数组
    for ped_id in ped_data:
        frame_coords_vel = list(zip(ped_data[ped_id]['frame'], ped_data[ped_id]['image_coords'], ped_data[ped_id]['velocity']))
        frame_coords_vel.sort(key=lambda x: x[0])
        frames, coords, velocities = zip(*frame_coords_vel)
        ped_data[ped_id]['frame'] = np.array(frames)
        ped_data[ped_id]['image_coords'] = np.array(coords, dtype=np.float32)
        ped_data[ped_id]['velocity'] = np.array(velocities, dtype=np.float32)
    
    return ped_data


def compute_acceleration(velocity, time_interval=0.4):
    """
    基于原始速度计算加速度（README未提供加速度，需推导）
    :param velocity: 原始速度数组，shape=(N, 2)
    :param time_interval: 相邻帧时间间隔（ETH数据集默认0.4秒/帧）
    :return: 加速度数组，shape=(N, 2)
    """
    n_frames = velocity.shape[0]
    acceleration = np.zeros_like(velocity, dtype=np.float32)
    
    if n_frames >= 2:
        # 加速度 = 速度变化量 / 时间间隔
        acceleration[1:] = (velocity[1:] - velocity[:-1]) / time_interval
        # 第1帧加速度用第2帧近似（保证长度一致）
        acceleration[0] = acceleration[1]
    
    return acceleration

def load_groups_data(groups_file_path):
    """加载groups.txt分组数据，返回{pedestrian_id: [邻居id列表]}"""
    group_neighbors = {}
    with open(groups_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            group_ids = list(map(int, line.split()))
            for ped_id in group_ids:
                neighbors = [gid for gid in group_ids if gid != ped_id]
                group_neighbors[ped_id] = neighbors
    return group_neighbors

def truncate_traj_to_max_length(traj, max_len=16):
    """将轨迹截断到最大长度（保留前max_len帧）"""
    return traj[:max_len] if traj.shape[0] > max_len else traj

def main():
    # 1. 配置文件路径
    H_FILE_PATH = "/home/pc/code/STGlow-UAV/数据集处理/VisDrone_converted_csv/H.txt"
    OBSMAT_FILE_PATH = "/home/pc/code/STGlow-UAV/数据集处理/VisDrone_converted_csv/all_tracks.txt"
    GROUPS_FILE_PATH = "/home/pc/code/STGlow-UAV/数据集处理/VisDrone_converted_csv/groups.txt"
    TRAIN_PICKLE_PATH = "/home/pc/code/STGlow-UAV/数据集处理/VisDrone_converted_csv/VisDrone.pkl"
    TEST_PICKLE_PATH = "/home/pc/code/STGlow-UAV/数据集处理/VisDrone_converted_csv/VisDrone_test.pkl"

    # 2. 初始化轨迹长度计数器（统计原始完整轨迹）
    len_count = {
        "小于16帧": 0,
        "16-32帧": 0,
        "32-48帧": 0,
        "大于48帧": 0
    }
    
    # 3. 加载必要数据
    print("加载单应矩阵...")
    H = load_homography_matrix(H_FILE_PATH)
    
    print("加载obsmat轨迹数据...")
    ped_obs_data = load_obsmat_data(OBSMAT_FILE_PATH)
    
    print("加载分组邻居数据...")
    group_neighbors = load_groups_data(GROUPS_FILE_PATH)
    
    # 4. 第一步：完整提取所有原始轨迹和邻居（不截断）
    print("提取完整轨迹和邻居关系...")
    full_original_data = []
    for ped_id, obs_data in ped_obs_data.items():
        # 坐标转换（完整轨迹）
        image_coords = obs_data['image_coords']
        # print("image_coords:",image_coords)
        # position_world = image_to_world_coords(image_coords, H).astype(np.float32)
        position_world = image_coords
        # 4.2 读取原始速度（已在load_obsmat_data中提取）
        velocity = obs_data['velocity'].astype(np.float32)  # (N,2)，README明确提供
        # print("velocity:",velocity)
        # 4.3 计算加速度（基于原始速度推导）
        acceleration = compute_acceleration(velocity)  # (N,2)
        
        # 4.4 拼接为完整特征轨迹：position + velocity + acceleration → (N,6)
        self_traj_full = np.concatenate([position_world, velocity, acceleration], axis=1)
        traj_length = self_traj_full.shape[0]
        
        # 统计原始轨迹长度分布
        if traj_length < 16:
            len_count["小于16帧"] += 1
        elif 16 <= traj_length <= 32:
            len_count["16-32帧"] += 1
        elif 32 <= traj_length <= 48:
            len_count["32-48帧"] += 1
        else:
            len_count["大于48帧"] += 1
        
        # 收集完整邻居轨迹
        neighbor_ids = group_neighbors.get(ped_id, [])
        neighbor_trajs_full = []
        for neighbor_id in neighbor_ids:
            if neighbor_id not in ped_obs_data:
                continue
            neighbor_image_coords = ped_obs_data[neighbor_id]['image_coords']
            neighbor_position = image_to_world_coords(neighbor_image_coords, H).astype(np.float32)
            # 邻居原始速度
            neighbor_velocity = ped_obs_data[neighbor_id]['velocity'].astype(np.float32)
            # 邻居加速度
            neighbor_acceleration = compute_acceleration(neighbor_velocity)
            # 拼接邻居完整轨迹
            neighbor_traj_full = np.concatenate([neighbor_position, neighbor_velocity, neighbor_acceleration], axis=1)
            neighbor_trajs_full.append(neighbor_traj_full)
        
        # 存储完整原始数据（含ID、完整轨迹、完整邻居轨迹）
        full_original_data.append({
            "target_id": ped_id,
            "self_traj_full": self_traj_full,
            "neighbor_count": len(neighbor_trajs_full),
            "neighbor_trajs_full": neighbor_trajs_full
        })
    
    # 5. 第二步：按原始完整轨迹8:2划分训练集/测试集（随机种子确保可复现）
    print("按原始轨迹8:2划分训练集/测试集...")
    train_original, test_original = train_test_split(
        full_original_data,
        test_size=0.2,  # 20%为测试集
        random_state=42,  # 固定随机种子
        shuffle=True  # 打乱顺序
    )
    
    # 6. 第三步：生成新增轨迹（仅基于训练集的原始长轨迹，避免测试集数据泄露）
    print("生成训练集新增截断轨迹...")
    # 计算新增轨迹起始ID（原始最大ID + 1）
    original_ids = [item["target_id"] for item in full_original_data]
    new_id_start = max(original_ids) + 1 if original_ids else 1
    new_id = new_id_start
    
    # 扩展训练集：对训练集中长度>16的原始轨迹，生成新增截断轨迹
    extended_train_data = []
    for item in train_original:
        # 先添加原始训练轨迹（后续统一截断）
        extended_train_data.append(item)
        
        # 仅对训练集的长轨迹生成新增轨迹（测试集不新增，避免数据泄露）
        if item["self_traj_full"].shape[0] > 16:
            extended_train_data.append({
                "target_id": new_id,
                "self_traj_full": item["self_traj_full"],  # 复用原始完整轨迹
                "neighbor_count": item["neighbor_count"],
                "neighbor_trajs_full": item["neighbor_trajs_full"]  # 复用原始邻居完整轨迹
            })
            new_id += 1
    
    # 7. 第四步：对训练集（原始+新增）和测试集分别截断到最大16帧
    print("截断训练集轨迹到最大16帧...")
    final_train_data = []
    for item in extended_train_data:
        self_traj_truncated = truncate_traj_to_max_length(item["self_traj_full"], max_len=16)
        neighbor_trajs_truncated = [
            truncate_traj_to_max_length(nt, max_len=16) 
            for nt in item["neighbor_trajs_full"]
        ]
        final_train_data.append({
            "target_id": item["target_id"],
            "self_traj": self_traj_truncated,
            "neighbor_count": len(neighbor_trajs_truncated),
            "neighbor_trajs": neighbor_trajs_truncated
        })
    
    print("截断测试集轨迹到最大16帧...")
    final_test_data = []
    for item in test_original:
        self_traj_truncated = truncate_traj_to_max_length(item["self_traj_full"], max_len=16)
        neighbor_trajs_truncated = [
            truncate_traj_to_max_length(nt, max_len=16) 
            for nt in item["neighbor_trajs_full"]
        ]
        final_test_data.append({
            "target_id": item["target_id"],
            "self_traj": self_traj_truncated,
            "neighbor_count": len(neighbor_trajs_truncated),
            "neighbor_trajs": neighbor_trajs_truncated
        })
    
    # 8. 按 target_id 升序排序（核心新增步骤）
    final_train_data.sort(key=lambda x: x["target_id"])  # 训练集按ID排序
    final_test_data.sort(key=lambda x: x["target_id"])    # 测试集按ID排序
    
    # 9. 保存训练集和测试集
    with open(TRAIN_PICKLE_PATH, "wb") as f:
        pickle.dump(final_train_data, f)
    with open(TEST_PICKLE_PATH, "wb") as f:
        pickle.dump(final_test_data, f)
    
    # 10. 输出统计结果
    print("\n" + "="*60)
    print("原始完整轨迹长度分布统计（按帧数）：")
    print("="*60)
    for interval, count in len_count.items():
        percentage = count / len(full_original_data) * 100
        print(f"{interval}：{count} 条（{percentage:.1f}%）")
    print("="*60)
    
    print(f"\n数据集划分统计：")
    print(f"原始总轨迹数：{len(full_original_data)} 条")
    print(f"训练集（原始+新增）：{len(final_train_data)} 条（含新增 {len(extended_train_data)-len(train_original)} 条）")
    print(f"测试集（仅原始）：{len(final_test_data)} 条")
    print(f"训练集ID范围：{final_train_data[0]['target_id']} - {final_train_data[-1]['target_id']}")  # 排序后可直接取首尾ID
    print(f"测试集ID范围：{final_test_data[0]['target_id']} - {final_test_data[-1]['target_id']}")
    print(f"\n训练集保存路径：{TRAIN_PICKLE_PATH}")
    print(f"测试集保存路径：{TEST_PICKLE_PATH}")
    
    # 示例输出（验证6维特征）
    print("\n训练集前5条轨迹（按ID排序，含6维特征）：")
    for i in range(min(5, len(final_train_data))):
        d = final_train_data[i]
        print(f"训练集 - ID：{d['target_id']}，长度：{d['self_traj'].shape[0]}，特征数：{d['self_traj'].shape[1]}，邻居数：{d['neighbor_count']}")
    
    print("\n测试集前5条轨迹（按ID排序，含6维特征）：")
    for i in range(min(5, len(final_test_data))):
        d = final_test_data[i]
        print(f"测试集 - ID：{d['target_id']}，长度：{d['self_traj'].shape[0]}，特征数：{d['self_traj'].shape[1]}，邻居数：{d['neighbor_count']}")


if __name__ == "__main__":
    main()