# -*- coding: utf-8 -*-
"""
功能：
从已筛选好的轨迹文件中，按 ID 截取轨迹：
55-90, 50-90, 40-90,30-90,20-90, 1-90
分别保存为：id{id}_{length}.txt
无表头版本
"""

import os
from collections import defaultdict

# ======================【你只需要改这里】======================
INPUT_FILE = "/home/pc/code/STGlow-UAV/实验轨迹/smooth_trajectory.txt"
SAVE_DIR = "/home/pc/code/STGlow-UAV/实验轨迹/切分轨迹/split_trajectories"
# ==============================================================

START_FRAMES = [55, 50, 40, 30, 20, 1]
END_FRAME = 90


def split_and_save():
    os.makedirs(SAVE_DIR, exist_ok=True)

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    if len(lines) < 1:
        print("文件为空！")
        return

    # 🔥 不读取表头
    data_lines = lines[:]

    trajectories = defaultdict(list)
    current_id = None

    for line in data_lines:
        tid = line.split('\t')[0]
        if tid != current_id:
            current_id = tid
        trajectories[current_id].append(line)

    print(f"✅ 加载到 {len(trajectories)} 个轨迹：{list(trajectories.keys())}")

    for tid, points in trajectories.items():
        total_len = len(points)
        print(f"\n--- ID {tid} 总长度：{total_len} ---")

        if total_len < END_FRAME:
            print(f"   ⚠️ 总长度不足{END_FRAME}，跳过")
            continue

        for start in START_FRAMES:
            cut_points = points[start-1 : END_FRAME]
            length = len(cut_points)

            filename = f"id{tid}_{start}-{END_FRAME}.txt"
            save_path = os.path.join(SAVE_DIR, filename)

            with open(save_path, 'w', encoding='utf-8') as f:
                # ✅ 只写数据，不写任何表头！
                f.write('\n'.join(cut_points) + '\n')

            print(f"   ✅ 保存：{filename}  长度={length}")

    print("\n🎉 截取完成！无表头！")


if __name__ == '__main__':
    split_and_save()