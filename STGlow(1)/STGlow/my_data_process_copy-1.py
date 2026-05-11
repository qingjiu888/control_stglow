import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split


# =========================
# 参数配置
# =========================
MAX_LEN = 90
MIN_LEN = 30
TIME_INTERVAL = 0.4


# =========================
# 加速度计算
# =========================
def compute_acceleration(velocity):
    acc = np.zeros_like(velocity, dtype=np.float32)
    if velocity.shape[0] >= 2:
        acc[1:] = (velocity[1:] - velocity[:-1]) / TIME_INTERVAL
        acc[0] = acc[1]
    return acc


# =========================
# 处理单个 txt 文件
# =========================
def process_single_txt(txt_path):
    """
    返回该 txt 文件中切分后的合法轨迹段列表
    每个元素是 (N, 6)
    """
    data = np.loadtxt(txt_path, comments="#")
    assert data.shape[1] == 8, f"{txt_path} 列数错误"

    # ped_id -> list of rows
    ped_dict = {}
    for row in data:
        ped_id = int(row[1])
        if ped_id not in ped_dict:
            ped_dict[ped_id] = []
        ped_dict[ped_id].append(row)

    traj_segments = []

    for ped_id, rows in ped_dict.items():
        rows = sorted(rows, key=lambda x: int(x[0]))

        pos = np.array([[r[2], r[4]] for r in rows], dtype=np.float32)
        vel = np.array([[r[5], r[7]] for r in rows], dtype=np.float32)
        acc = compute_acceleration(vel)

        full_traj = np.concatenate([pos, vel, acc], axis=1)
        L = full_traj.shape[0]

        # 切分
        for start in range(0, L, MAX_LEN):
            seg = full_traj[start:start + MAX_LEN]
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

    txt_files = [
        os.path.join(TXT_DIR_PATH, f)
        for f in os.listdir(TXT_DIR_PATH)
        if f.endswith(".txt")
    ]

    print(f"发现 {len(txt_files)} 个 txt 文件")

    for txt in txt_files:
        segs = process_single_txt(txt)
        all_segments.extend(segs)

    print(f"合法轨迹段总数：{len(all_segments)}")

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
    # 重新编码轨迹 ID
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
    print("=" * 50)
    print(f"训练集轨迹数：{len(train_data)}")
    print(f"测试集轨迹数：{len(test_data)}")
    print(f"总轨迹数：{len(train_data) + len(test_data)}")
    print("=" * 50)


if __name__ == "__main__":
    main()