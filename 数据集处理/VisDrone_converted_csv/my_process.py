#!/usr/bin/env python3
"""
VisDrone轨迹处理与人群组检测一体脚本
功能：
1. 转换多个VisDrone TXT文件，处理ID重复问题
2. 降采样：20Hz → 2.5Hz
3. 单应矩阵转换像素坐标到世界坐标
4. 自动检测结伴行走的人群组（基于接近度）
5. 输出人群组（全局ID，不再从0开始）
"""

import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
import math
import sys

# ---------------------------------------------------
#  Config
# ---------------------------------------------------
INPUT_DIR = Path("/home/pc/code/STGlow-UAV/数据集处理/VisDrone_converted_csv/renamed")     # 放你的原始 txt
OUTPUT_TRAJ = Path("/home/pc/code/STGlow-UAV/数据集处理/VisDrone_converted_csv/all_tracks.txt")
OUTPUT_GROUP = Path("/home/pc/code/STGlow-UAV/数据集处理/VisDrone_converted_csv/groups.txt")
H_PATH = Path("/home/pc/code/STGlow-UAV/数据集处理/VisDrone_converted_csv/H.txt")

TARGET_FPS = 2.5
SOURCE_FPS = 20
FRAME_STEP = int(SOURCE_FPS / TARGET_FPS)   # → 8

DIST_THRESHOLD = 1.5   # meters
MIN_CO_OCCUR_FRAMES = 10


# ---------------------------------------------------
#  Load Homography
# ---------------------------------------------------
def load_homography(path):
    if not path.exists():
        print(f"[错误] 找不到单应矩阵文件 {path}")
        sys.exit(1)
    try:
        H = np.loadtxt(path)
        if H.shape != (3, 3):
            print("[错误] H.txt 不是 3x3 矩阵")
            sys.exit(1)
        return H
    except Exception as e:
        print("[错误] 无法读取 H.txt:", e)
        sys.exit(1)


def pixel_to_world(H, x, y):
    """ 将像素坐标转换为世界坐标 """
    pt = np.array([x, y, 1.0])
    w = H @ pt
    w /= w[2]
    return w[0], w[1]   # 地面高度仍为0


# ---------------------------------------------------
#  Union-Find for grouping
# ---------------------------------------------------
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


# ---------------------------------------------------
#  Process Trajectories
# ---------------------------------------------------
def process_all_files(H):

    txt_files = sorted(INPUT_DIR.glob("*.txt"))

    if len(txt_files) == 0:
        print("[错误] input/ 文件夹中没有 txt 文件")
        sys.exit(1)

    print(f"[INFO] 检测到 {len(txt_files)} 个 TXT 文件，将开始处理...\n")

    all_tracks = []
    global_id_counter = 0
    tid_mapping = {}     # (filename, local_tid) -> global_tid

    for txt in txt_files:
        print(f"[INFO] 正在处理文件: {txt.name}")

        df = pd.read_csv(txt, header=None,
                         names=["frame","tid","x","y","w","h","score","cat","trunc","occ"])

        # 过滤
        df = df.query("cat == 1 and trunc == 0 and occ == 0")

        # 分轨迹
        for tid, g in df.groupby("tid"):

            # 全局 ID 映射
            if (txt.name, tid) not in tid_mapping:
                tid_mapping[(txt.name, tid)] = global_id_counter
                global_id_counter += 1
            gid = tid_mapping[(txt.name, tid)]

            g = g.sort_values("frame").reset_index(drop=True)

            # 降采样
            g = g[g.index % FRAME_STEP == 0].reset_index(drop=True)
            if len(g) < 2:
                continue

            frames = g["frame"].values
            xs = g["x"].values + g["w"].values / 2.0
            ys = g["y"].values + g["h"].values / 2.0

            # 世界坐标
            world = [pixel_to_world(H, xs[i], ys[i]) for i in range(len(g))]
            wx = np.array([p[0] for p in world])
            wy = np.array([p[1] for p in world])
            wz = np.zeros_like(wx)

            # 速度
            vx = np.diff(wx, prepend=wx[0])
            vy = np.diff(wy, prepend=wy[0])
            vz = np.zeros_like(vx)

            # 保存记录
            for i in range(len(g)):
                all_tracks.append([
                    int(frames[i]),
                    int(gid),
                    float(wx[i]),
                    float(wz[i]),     # z = 0
                    float(wy[i]),
                    float(vx[i]),
                    float(vz[i]),
                    float(vy[i]),
                ])

    return np.array(all_tracks)


# ---------------------------------------------------
#  Group Detection
# ---------------------------------------------------
def detect_groups(all_tracks):

    tracks_by_id = defaultdict(list)

    # 提取轨迹
    for row in all_tracks:
        frame = int(row[0])
        pid = int(row[1])
        x, y = row[2], row[4]  # world x, world y
        tracks_by_id[pid].append((frame, x, y))

    # 对每个轨迹排序
    for pid in tracks_by_id:
        tracks_by_id[pid] = sorted(tracks_by_id[pid])

    uf = UnionFind()
    ids = list(tracks_by_id.keys())

    # 两两比较
    for i in range(len(ids)):
        for j in range(i+1, len(ids)):
            A, B = ids[i], ids[j]

            trajA = tracks_by_id[A]
            trajB = tracks_by_id[B]

            ia = ib = 0
            close_frames = 0

            while ia < len(trajA) and ib < len(trajB):
                if trajA[ia][0] == trajB[ib][0]:  # 同一帧
                    ax, ay = trajA[ia][1], trajA[ia][2]
                    bx, by = trajB[ib][1], trajB[ib][2]

                    dist = math.hypot(ax - bx, ay - by)
                    if dist < DIST_THRESHOLD:
                        close_frames += 1

                    ia += 1
                    ib += 1
                elif trajA[ia][0] < trajB[ib][0]:
                    ia += 1
                else:
                    ib += 1

            if close_frames >= MIN_CO_OCCUR_FRAMES:
                uf.union(A, B)

    # 输出 groups
    groups = defaultdict(list)
    for pid in ids:
        root = uf.find(pid)
        groups[root].append(pid)

    return [sorted(g) for g in groups.values() if len(g) > 1]


# ---------------------------------------------------
#  main()
# ---------------------------------------------------
def main():

    # 加载单应矩阵
    H = load_homography(H_PATH)

    # 处理轨迹
    all_tracks = process_all_files(H)

    # 保存轨迹结果
    np.savetxt(OUTPUT_TRAJ, all_tracks, fmt="%.6f")
    print(f"\n[OK] 已生成轨迹文件: {OUTPUT_TRAJ}")

    # 分组检测
    groups = detect_groups(all_tracks)

    # 保存 group 结果
    with open(OUTPUT_GROUP, "w") as f:
        for g in groups:
            f.write(" ".join(map(str, g)) + "\n")

    print(f"[OK] 已生成人群组文件: {OUTPUT_GROUP}")

    # 统计 
    print("\n====== 完成 ======")
    print(f"总轨迹点数量: {len(all_tracks)}")
    print(f"检测到行人数: {len(set(all_tracks[:,1]))}")
    print(f"生成组数量: {len(groups)}")
    print("==================\n")


# ---------------------------------------------------
#  Script Entry
# ---------------------------------------------------
if __name__ == "__main__":
    main()
