#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
离线轨迹预测脚本（批量处理文件夹内所有 TXT）
自动计算 ADE/FDE（历史60帧，剩余帧为真值）
"""

import json
import numpy as np
import argparse
import traceback
import os
import sys

sys.path.append(os.path.realpath('.'))
from tools.my_data_predict import get_predictor


# =========================
# 配置参数
# =========================
HISTORY_LEN = 60          # 历史帧数（固定为60）


# =========================
# 选择最佳轨迹（保持不变）
# =========================
def select_best_trajectory(preds, hist_traj):
    num_pred = preds.shape[1]
    T = preds.shape[0]
    hist_traj_2d = hist_traj[:, :2]

    if hist_traj_2d.shape[0] < 3:
        preds_flat = preds.transpose(1, 0, 2).reshape(num_pred, T * 2)
        dist_matrix = np.linalg.norm(preds_flat[:, None, :] - preds_flat[None, :, :], axis=2)
        mean_dist = dist_matrix.mean(axis=1)
        best_idx = np.argmin(mean_dist)
    else:
        preds_flat = preds.transpose(1, 0, 2).reshape(num_pred, T * 2)
        dist_matrix = np.linalg.norm(preds_flat[:, None, :] - preds_flat[None, :, :], axis=2)
        mean_dist = dist_matrix.mean(axis=1)
        candidate_idx = np.argmin(mean_dist)

        trend_vec = hist_traj_2d[-3:, :]
        trend_dir = trend_vec[-1] - trend_vec[0]

        best_score = -np.inf
        best_idx = candidate_idx

        for idx in range(num_pred):
            pred_vec = preds[:, idx, :]
            pred_dir = pred_vec[0:3, :]
            pred_dir = pred_dir[-1] - pred_dir[0]

            cosine_sim = np.dot(trend_dir, pred_dir) / (
                np.linalg.norm(trend_dir) * np.linalg.norm(pred_dir) + 1e-6
            )
            score = cosine_sim - mean_dist[idx]
            if score > best_score:
                best_score = score
                best_idx = idx

    return preds[:, best_idx, :]


# =========================
# 从 txt 文件读取完整轨迹
# =========================
def load_trajectory_from_txt(txt_path):
    """返回 (full_traj, target_id)"""
    with open(txt_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    if lines and lines[0].startswith("target_id"):
        lines = lines[1:]

    traj = []
    current_id = None
    for line in lines:
        parts = line.split('\t')
        tid = parts[0]
        x = float(parts[1])
        y = float(parts[2])
        vx = float(parts[3])
        vy = float(parts[4])
        ax = float(parts[5])
        ay = float(parts[6])

        if current_id is None:
            current_id = int(tid)
        traj.append([x, y, vx, vy, ax, ay])

    full_traj = np.array(traj, dtype=np.float32)  # (total_len, 6)
    return full_traj, current_id


# =========================
# 计算 ADE 和 FDE
# =========================
def compute_ade_fde(pred_traj, gt_traj):
    """pred_traj: (pred_len, 2), gt_traj: (gt_len, 2) -> 自动截断到相同长度"""
    min_len = min(len(pred_traj), len(gt_traj))
    pred = pred_traj[:min_len]
    gt = gt_traj[:min_len]
    errors = np.linalg.norm(pred - gt, axis=1)
    ade = np.mean(errors)
    fde = errors[-1]
    return ade, fde


# =========================
# 主流程：批量预测并评估
# =========================
def main():
    parser = argparse.ArgumentParser(description="批量轨迹预测 + ADE/FDE评估")
    parser.add_argument('--config_file', type=str,
                        default="/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/configs/stglow_ETH.yml")
    parser.add_argument('--gpu', type=str, default='0')

    args = parser.parse_args()

    # ===================== 批量预测的文件夹路径 =====================
    TXT_FOLDER = "/home/pc/code/STGlow-UAV/实验轨迹/对比实验"
    # ==============================================================

    # 加载模型（只加载一次）
    print("[Main] 加载模型...")
    predictor = get_predictor(args.config_file, args.gpu)
    print("[Main] 模型加载完成！\n")

    # 获取所有 txt 文件
    txt_files = [f for f in os.listdir(TXT_FOLDER) if f.endswith('.txt')]
    if not txt_files:
        print("❌ 没有找到txt文件")
        return

    print(f"✅ 找到 {len(txt_files)} 个文件，开始批量预测与评估...\n")

    # 存储误差
    all_ades = []
    all_fdes = []

    # 逐个处理
    for fname in txt_files:
        txt_path = os.path.join(TXT_FOLDER, fname)

        try:
            # 读取完整轨迹
            full_traj, target_id = load_trajectory_from_txt(txt_path)
            total_len = full_traj.shape[0]
            if total_len <= HISTORY_LEN:
                print(f"⚠️ 跳过 {fname}: 总长度 {total_len} ≤ 历史长度 {HISTORY_LEN}")
                continue

            # 切分历史与未来真值
            history = full_traj[:HISTORY_LEN, :]          # (HISTORY_LEN, 6)
            future_gt = full_traj[HISTORY_LEN:, :2]       # (future_len, 2)

            # 构造输入数据（仅用历史）
            raw_data = [{
                "target_id": target_id,
                "self_traj": history,
                "neighbor_count": 0,
                "neighbor_trajs": []
            }]

            # 模型推理
            eval_results = predictor.predict(raw_data, mode='infer')
            pred_all = eval_results['pred_traj']   # (1, num_samples, pred_len, 2)

            # 选择最佳轨迹
            best_pred = select_best_trajectory(pred_all[0], history)   # (pred_len, 2)

            # 计算 ADE/FDE
            ade, fde = compute_ade_fde(best_pred, future_gt)
            all_ades.append(ade)
            all_fdes.append(fde)

            # 保存预测结果（JSON）
            results = [{
                "target_id": target_id,
                "pred_traj": best_pred.tolist()
            }]
            out_path = txt_path.replace(".txt", "_pred.json")
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)

            print(f"✅ {fname} | ADE={ade:.4f} m, FDE={fde:.4f} m")

        except Exception as e:
            print(f"❌ 处理失败：{fname} | 错误：{str(e)}")
            traceback.print_exc()

    # 输出总体统计
    if all_ades:
        print("\n========== 总体统计 ==========")
        print(f"成功评估 {len(all_ades)} 条轨迹")
        print(f"平均 ADE = {np.mean(all_ades):.4f} ± {np.std(all_ades):.4f} m")
        print(f"平均 FDE = {np.mean(all_fdes):.4f} ± {np.std(all_fdes):.4f} m")
    else:
        print("⚠️ 没有成功计算任何轨迹的误差")

    print("\n🎉 所有文件处理完成！")


if __name__ == '__main__':
    main()