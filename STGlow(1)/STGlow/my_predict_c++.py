#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
rosbridge + trajectory prediction 主程序
兼容版本：支持 --config_file 参数
"""

import roslibpy
import json
import numpy as np
import time
import traceback
import argparse
import os
import sys
from scipy.signal import savgol_filter
from collections import defaultdict

# 添加项目根目录到路径
sys.path.append(os.path.realpath('.'))

# 导入预测模块
from tools.my_data_predict  import get_predictor


# =========================
# 轨迹平滑函数
# =========================

# =========================
# 轨迹平滑函数 + 保存到txt
# =========================

import numpy as np
from scipy.signal import savgol_filter
from collections import defaultdict

def smooth_raw_data_trajectory(raw_data):
    """
    输入:
        raw_data: list of dict, 每个元素包含:
            "self_traj": numpy数组 shape (T,2)
            "target_id": 原始轨迹ID (可以是任意类型)
    输出:
        raw_data: 处理后的数据，其中 "self_traj" 被替换为平滑后的 (T,6) 数组
                  [x, y, vx, vy, ax, ay]
    同时将平滑后的轨迹写入文件，每个轨迹的ID会确保唯一性：如果原始ID重复，则添加后缀 _1, _2 等。
    """
    # ========== 打开文件（追加模式） ==========
    save_path = "/home/pc/code/STGlow-UAV/STGlow(1)/smooth_trajectory.txt"
    f = open(save_path, "a")

    # ========== 计数器：记录每个原始ID已写入的次数 ==========
    id_counter = defaultdict(int)

    smoothed_count = 0

    for entry in raw_data:
        traj = entry["self_traj"]          # (T,2)
        target_id = entry["target_id"]
        traj_length = traj.shape[0]

        print(f"📏 轨迹 ID {target_id} | 长度 = {traj_length}")

        # 长度过滤
        if traj_length < 5:
            print(f"   ➡️  长度不足5，跳过不保存\n")
            continue

        pos = traj[:, :2]

        try:
            # ---------- 平滑窗口设置 ----------
            window = min(15, traj_length)
            if window % 2 == 0:
                window -= 1
            if window < 5:
                print(f"   ➡️  窗口过小，跳过不保存\n")
                continue

            # ---------- 平滑位置 ----------
            x_smooth = savgol_filter(pos[:, 0], window, 3)
            y_smooth = savgol_filter(pos[:, 1], window, 3)
            pos_smooth = np.stack([x_smooth, y_smooth], axis=1)

            # ---------- 计算速度和加速度 ----------
            vel = np.gradient(pos_smooth, axis=0)
            acc = np.gradient(vel, axis=0)

            # ---------- 拼接成6维 ----------
            traj6 = np.concatenate([pos_smooth, vel, acc], axis=1).astype(np.float32)

            # ---------- 更新原数据 ----------
            entry["self_traj"] = traj6

    #         # ========== 生成唯一ID并写入文件 ==========
    #         id_counter[target_id] += 1
    #         count = id_counter[target_id]
    #         if count == 1:
    #             final_id = str(target_id)          # 保留原始ID
    #         else:
    #             final_id = f"{target_id}_{count-1}"  # 添加后缀

    #         for point in traj6:
    #             x, y, vx, vy, ax, ay = point
    #             f.write(f"{final_id}\t{x:.4f}\t{y:.4f}\t{vx:.4f}\t{vy:.4f}\t{ax:.4f}\t{ay:.4f}\n")
    #         f.write("========================================================\n")
    #         smoothed_count += 1
    #         print(f"   ✅ ID {target_id} 已平滑并写入文件，最终ID = {final_id}\n")

        except Exception as e:
            print(f"   ❌ ID {target_id} 平滑失败: {e}\n")

    # # ========== 关闭文件并输出统计信息 ==========
    # f.close()
    # print(f"\n✅ 轨迹平滑完成 | 共成功处理并保存 {smoothed_count} 条轨迹")
    # print(f"✅ 平滑轨迹已保存到: {save_path}\n")

    return raw_data


# =========================
# 预测结果后处理
# =========================

def select_best_trajectory(preds, hist_traj):
    """
    从多条预测轨迹中选择最佳的一条
    
    Args:
        preds: shape (T, num_pred, 2) 预测轨迹
        hist_traj: shape (T_hist, 2) 历史轨迹
    
    Returns:
        best_traj: shape (T, 2) 最佳预测轨迹
    """
    num_pred = preds.shape[1]
    T = preds.shape[0]
    
    if hist_traj.shape[0] < 3:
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
        trend_vec = hist_traj[-3:, :]
        trend_dir = trend_vec[-1] - trend_vec[0]

        best_score = -np.inf
        best_idx = candidate_idx

        for idx in range(num_pred):
            pred_vec = preds[:, idx, :]
            pred_dir = pred_vec[0:3, :]
            pred_dir = pred_dir[-1] - pred_dir[0]
            cosine_sim = np.dot(trend_dir, pred_dir) / (np.linalg.norm(trend_dir) * np.linalg.norm(pred_dir) + 1e-6)

            # 综合考虑：平均距离越小越好 + 趋势越相似越好
            score = cosine_sim - mean_dist[idx]
            if score > best_score:
                best_score = score
                best_idx = idx

    return preds[:, best_idx, :]


# =========================
# 处理 ROS 消息
# =========================

def process_and_predict(message, publisher, predictor):
    """
    message: roslibpy.Message, data 字段是 JSON 字符串
    publisher: roslibpy.Topic，用于发布预测结果
    predictor: TrajectoryPredictor 实例
    """
    # ---- 1. 解析 JSON ----
    try:
        data_list = json.loads(message['data'])
        print(f"[Python] 收到原始数据: {len(data_list)} 条轨迹")
    except Exception as e:
        print("JSON 解析失败:", e)
        return

    # ---- 2. 构造 raw_data ----
    raw_data = []
    for obj in data_list:
        hist_traj = np.array(obj["self_traj"], dtype=np.float32)

        entry = {
            "target_id": obj["target_id"],
            "self_traj": hist_traj,
            "neighbor_count": obj.get("neighbor_count", 0),
            "neighbor_trajs": obj.get("neighbor_trajs", [])
        }

        raw_data.append(entry)

    print(f"[Python] 开始预测 {len(raw_data)} 条轨迹")

    # ---- 3. 调用预测接口 ----
    try:
        raw_data = smooth_raw_data_trajectory(raw_data)
        t0 = time.time()

        eval_results = predictor.predict(raw_data, mode='predict')

        t1 = time.time()
        infer_time = (t1 - t0) * 1000
        print(f"预测时间: {infer_time:.2f} ms")
    except Exception as e:
        print("[Python] 预测失败:", e)
        traceback.print_exc()
        return

    # ---- 4. 整理并回传预测结果 ----
    out = []
    pred_all = eval_results['pred_traj']

    for i in range(len(raw_data)):
        preds = pred_all[i]
        hist_traj = raw_data[i]["self_traj"][:, :2]
        
        best_traj = select_best_trajectory(preds, hist_traj)

        out.append({
            "target_id": raw_data[i]["target_id"],
            "pred_traj": best_traj.tolist()
        })

    publisher.publish(roslibpy.Message({"data": json.dumps(out)}))
    print(f"[Python] 已回传 {len(out)} 条预测轨迹")


# =========================
# 主函数（兼容旧参数格式）
# =========================

def main():
    # ---- 解析命令行参数（兼容 --config_file） ----
    parser = argparse.ArgumentParser(description="ROS trajectory prediction server")
    parser.add_argument('--config_file', type=str, 
                        default="/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/configs/stglow_ETH.yml",
                        help="Path to config file")
    parser.add_argument('--gpu', type=str, default='0', help="GPU id to use")
    parser.add_argument('--ros_host', type=str, default='localhost', 
                        help="rosbridge host")
    parser.add_argument('--ros_port', type=int, default=9090, 
                        help="rosbridge port")
    parser.add_argument('--topic_in', type=str, default='/track_in',
                        help="Input topic name")
    parser.add_argument('--topic_out', type=str, default='/track_out',
                        help="Output topic name")
    
    # 同时支持 --config 作为别名
    parser.add_argument('--config', type=str, help="Alternate config file path")
    
    args = parser.parse_args()
    
    # 优先使用 --config，如果没有则使用 --config_file
    config_path = args.config if args.config else args.config_file
    
    print(f"[Main] 使用配置文件: {config_path}")
    print(f"[Main] 使用 GPU: {args.gpu}")

    # ---- 启动时一次性加载模型 ----
    print("[Main] 正在加载模型...")
    try:
        predictor = get_predictor(config_path, args.gpu)
        print("[Main] 模型加载完成！")
    except Exception as e:
        print(f"[Main] 模型加载失败: {e}")
        traceback.print_exc()
        return

    # ---- 连接 rosbridge ----
    client = roslibpy.Ros(host=args.ros_host, port=args.ros_port)
    client.run()
    print(f"[Main] 已连接 rosbridge ws://{args.ros_host}:{args.ros_port}")

    # ---- 订阅和发布 ----
    sub = roslibpy.Topic(client, args.topic_in, 'std_msgs/String')
    pub = roslibpy.Topic(client, args.topic_out, 'std_msgs/String')

    def handle_message(message):
        process_and_predict(message, pub, predictor)

    sub.subscribe(handle_message)
    print(f"[Main] 等待 {args.topic_in} 上的轨迹数据...")

    # ---- 保持进程 ----
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[Main] 用户中断，正在退出...")
        sub.unsubscribe()
        client.terminate()
        print("[Main] 已退出")


if __name__ == '__main__':
    main()