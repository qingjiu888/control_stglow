
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
离线轨迹预测脚本（无 ROS）
"""

import json
import numpy as np
import time
import argparse
import traceback
import os
import sys

# 添加项目路径
sys.path.append(os.path.realpath('.'))

from tools.my_data_predict import get_predictor


# =========================
# 选择最佳轨迹
# =========================
def select_best_trajectory(preds, hist_traj):
    num_pred = preds.shape[1]
    T = preds.shape[0]

    # ✅ 强制把历史轨迹变成 2 维（不管输入是 6 维还是 2 维）
    hist_traj_2d = hist_traj[:, :2]

    if hist_traj_2d.shape[0] < 3:
        # 历史太短，直接选平均距离最小的
        preds_flat = preds.transpose(1, 0, 2).reshape(num_pred, T*2)
        dist_matrix = np.linalg.norm(preds_flat[:, None, :] - preds_flat[None, :, :], axis=2)
        mean_dist = dist_matrix.mean(axis=1)
        best_idx = np.argmin(mean_dist)
    else:
        # ---- 1. 平均距离选初步代表轨迹 ----
        preds_flat = preds.transpose(1, 0, 2).reshape(num_pred, T*2)
        dist_matrix = np.linalg.norm(preds_flat[:, None, :] - preds_flat[None, :, :], axis=2)
        mean_dist = dist_matrix.mean(axis=1)
        candidate_idx = np.argmin(mean_dist)

        # ---- 2. 历史末端趋势相似度加权选择 ----
        # ✅ 绝对安全：只取 x,y
        trend_vec = hist_traj_2d[-3:, :]
        trend_dir = trend_vec[-1] - trend_vec[0]

        best_score = -np.inf
        best_idx = candidate_idx

        for idx in range(num_pred):
            pred_vec = preds[:, idx, :]
            pred_dir = pred_vec[0:3, :]
            pred_dir = pred_dir[-1] - pred_dir[0]
            
            # ✅ 现在两个都是 2 维，绝不会报错
            cosine_sim = np.dot(trend_dir, pred_dir) / (
                np.linalg.norm(trend_dir) * np.linalg.norm(pred_dir) + 1e-6
            )

            score = cosine_sim - mean_dist[idx]
            if score > best_score:
                best_score = score
                best_idx = idx

    return preds[:, best_idx, :]


# =========================
# 主流程（离线）
# =========================
def main():
    parser = argparse.ArgumentParser(description="Offline trajectory prediction")

    parser.add_argument('--config_file', type=str,
                        default="/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/configs/stglow_ETH.yml")
    parser.add_argument('--gpu', type=str, default='0')

    args = parser.parse_args()

    # ---- 加载模型 ----
    predictor = get_predictor(args.config_file, args.gpu)

    # =========================
    # ✅ 在这里直接写你的轨迹
    # =========================
    raw_data = [
        # 1-8: 直线轨迹 (不同方向和速度)
        {
            "target_id": 1,
            "self_traj": np.array([
                [-5.2, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-4.8, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-4.4, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-4.0, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-3.6, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-3.2, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-2.8, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-2.4, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-2.0, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-1.6, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-1.2, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-0.8, 1.0, 0.625, 0.0, 0.0, 0.0],
                [-0.4, 1.0, 0.625, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.625, 0.0, 0.0, 0.0],
                [0.4, 1.0, 0.625, 0.0, 0.0, 0.0],
                [0.8, 1.0, 0.625, 0.0, 0.0, 0.0]
            ], dtype=np.float32),
            "neighbor_count": 0,
            "neighbor_trajs": []
        },
        {
            "target_id": 2,
            "self_traj": np.array([
                [0.5, 9.0, 0.0, -0.469, 0.0, 0.0],
                [0.5, 8.7, 0.0, -0.469, 0.0, 0.0],
                [0.5, 8.4, 0.0, -0.469, 0.0, 0.0],
                [0.5, 8.1, 0.0, -0.469, 0.0, 0.0],
                [0.5, 7.8, 0.0, -0.469, 0.0, 0.0],
                [0.5, 7.5, 0.0, -0.469, 0.0, 0.0],
                [0.5, 7.2, 0.0, -0.469, 0.0, 0.0],
                [0.5, 6.9, 0.0, -0.469, 0.0, 0.0],
                [0.5, 6.6, 0.0, -0.469, 0.0, 0.0],
                [0.5, 6.3, 0.0, -0.469, 0.0, 0.0],
                [0.5, 6.0, 0.0, -0.469, 0.0, 0.0],
                [0.5, 5.7, 0.0, -0.469, 0.0, 0.0],
                [0.5, 5.4, 0.0, -0.469, 0.0, 0.0],
                [0.5, 5.1, 0.0, -0.469, 0.0, 0.0],
                [0.5, 4.8, 0.0, -0.469, 0.0, 0.0],
                [0.5, 4.5, 0.0, -0.469, 0.0, 0.0]
            ], dtype=np.float32),
            "neighbor_count": 0,
            "neighbor_trajs": []
        },
        {
            "target_id": 3,
            "self_traj": np.array([
                [-4.0, 8.5, 0.391, -0.391, 0.0, 0.0],
                [-3.7, 8.2, 0.391, -0.391, 0.0, 0.0],
                [-3.4, 7.9, 0.391, -0.391, 0.0, 0.0],
                [-3.1, 7.6, 0.391, -0.391, 0.0, 0.0],
                [-2.8, 7.3, 0.391, -0.391, 0.0, 0.0],
                [-2.5, 7.0, 0.391, -0.391, 0.0, 0.0],
                [-2.2, 6.7, 0.391, -0.391, 0.0, 0.0],
                [-1.9, 6.4, 0.391, -0.391, 0.0, 0.0],
                [-1.6, 6.1, 0.391, -0.391, 0.0, 0.0],
                [-1.3, 5.8, 0.391, -0.391, 0.0, 0.0],
                [-1.0, 5.5, 0.391, -0.391, 0.0, 0.0],
                [-0.7, 5.2, 0.391, -0.391, 0.0, 0.0],
                [-0.4, 4.9, 0.391, -0.391, 0.0, 0.0],
                [-0.1, 4.6, 0.391, -0.391, 0.0, 0.0],
                [0.2, 4.3, 0.391, -0.391, 0.0, 0.0],
                [0.5, 4.0, 0.391, -0.391, 0.0, 0.0]
            ], dtype=np.float32),
            "neighbor_count": 0,
            "neighbor_trajs": []
        }
    ]

    # ---- 推理 ----
    try:
        t0 = time.time()
        eval_results = predictor.predict(raw_data, mode='predict')
        t1 = time.time()

        print(f"Inference time: {(t1 - t0)*1000:.2f} ms")

    except Exception as e:
        print("Prediction failed:", e)
        traceback.print_exc()
        return

    # ---- 后处理 ----
    pred_all = eval_results['pred_traj']

    results = []

    for i in range(len(raw_data)):
        preds = pred_all[i]
        hist_traj = raw_data[i]["self_traj"]

        best_traj = select_best_trajectory(preds, hist_traj)

        results.append({
            "target_id": raw_data[i]["target_id"],
            "pred_traj": best_traj.tolist()
        })

    # ---- 输出 ----
    print("\nPrediction Result:")
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()