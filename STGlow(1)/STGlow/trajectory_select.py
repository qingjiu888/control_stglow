# -*- coding: utf-8 -*-
"""
功能：
读取 smooth_trajectory.txt
按 ID 分组，连续相同 ID 视为一条轨迹
每个 ID 只保留最长的那一条轨迹
覆盖写回原文件
"""

import collections

def keep_longest_trajectory_per_id():
    # 你的文件路径
    filepath = "/home/pc/code/STGlow-UAV/STGlow(1)/smooth_trajectory.txt"
    
    # 1. 读取所有行
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [line.rstrip('\n') for line in f if line.strip()]

    if not lines:
        print("文件为空")
        return

    header = lines[0]
    data_lines = lines[1:]

    # 2. 按连续 ID 切成一段段轨迹
    trajectories = []
    current_tid = None
    current_seg = []

    for line in data_lines:
        parts = line.split('\t')
        tid = parts[0]

        if tid != current_tid:
            if current_seg:
                trajectories.append((current_tid, current_seg))
            current_tid = tid
            current_seg = [line]
        else:
            current_seg.append(line)

    # 加入最后一段
    if current_seg:
        trajectories.append((current_tid, current_seg))

    # 3. 按 ID 分组，只保留最长段
    id_groups = collections.defaultdict(list)
    for tid, seg in trajectories:
        id_groups[tid].append(seg)

    # 每个 ID 选最长
    final = []
    for tid, segs in id_groups.items():
        longest = max(segs, key=lambda s: len(s))
        final.extend(longest)
        print(f"ID {tid} 保留最长轨迹，长度 = {len(longest)}")

    # 4. 覆盖写回
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(header + '\n')
        f.write('\n'.join(final) + '\n')

    print(f"\n✅ 清理完成！总共保留 {len(final)} 行数据")

if __name__ == '__main__':
    keep_longest_trajectory_per_id()