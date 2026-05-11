import os
import numpy as np
import torch
import matplotlib.pyplot as plt
def TC_cal(X,Y):
    X_pos = X[:, :, :2]
    data = np.concatenate([X_pos, Y],axis=1)
    diff = data[:, 1:, :] - data[:, :-1, :]  # (B, T-1, 3)
    dists = np.linalg.norm(diff, axis=2)  # (B, T-1)
    TC = dists.mean(axis=1)

    return TC

def print_info_flow(epoch,optimizer, loss_dict, logger, cfg):
    save_checkpoint_dir = os.path.join(cfg.OUT_DIR, 'no_wandb')
    info = "Epoch:{},\t lr:{:.5f},\t loss_flow:{:.4f}".format(
        epoch, optimizer.param_groups[0]['lr'], loss_dict['loss_flow'])
    if 'loss_traj' in loss_dict:
        info += ", \t loss_traj:{:.4f}".format(loss_dict['loss_traj'])
    if 'loss_goal' in loss_dict:
        info += ", \t loss_goal:{:.4f}".format(loss_dict['loss_goal'])
    if 'loss_inter' in loss_dict:
        info += ", \t loss_inter:{:.4f}".format(loss_dict['loss_inter'])
    if 'loss_sim' in loss_dict:
        info += ", \t loss_sim:{:.4f}".format(loss_dict['loss_sim'])
    if 'loss_rf_traj' in loss_dict:
        info += ", \t loss_rf_traj:{:.4f}".format(loss_dict['loss_rf_traj'])
    if 'loss_kl' in loss_dict:
        info += ", \t loss_kl:{:.4f}".format(loss_dict['loss_kl'])
    if 'loss_f_traj' in loss_dict:
        info += ", \t loss_f_traj:{:.4f}".format(loss_dict['loss_f_traj'])
    if 'loss_b_traj' in loss_dict:
        info += ", \t loss_b_traj:{:.4f}".format(loss_dict['loss_b_traj'])
    if 'loss_info' in loss_dict:
        info += ", \t loss_info:{:.4f}".format(loss_dict['loss_info'])
    if 'loss_path' in loss_dict:
        info += ", \t loss_path:{:.4f}".format(loss_dict['loss_path'])
    if 'loss_v' in loss_dict:
        info += ", \t loss_v:{:.4f}".format(loss_dict['loss_v'])

    if hasattr(logger, 'log_values'):
        logger.info(info)
        logger.log_values(loss_dict)  # , step=max_iters * epoch + iters)
    else:
        print(info)
        with open(os.path.join(save_checkpoint_dir, 'log_%s.txt' % cfg.DATASET.NAME), 'a+') as f:
            f.write(info)
            f.write('\n')

def post_process(cfg, X_global, y_global, pred_traj,means, stds, pred_goal=None, dist_traj=None, dist_goal=None):
    '''post process the prediction output'''


    if len(pred_traj.shape) == 4:
        batch_size, T, K, dim = pred_traj.shape
    else:
        batch_size, T, dim = pred_traj.shape
    # print("dim:",dim)
    # print("batch_size:",batch_size)

    X_global = X_global.detach().to('cpu').numpy()
    y_global = y_global.detach().to('cpu').numpy()
    means = means.detach().to('cpu').numpy()
    stds = stds.detach().to('cpu').numpy()
    TC = TC_cal(X_global,y_global)


    if pred_goal is not None:
        pred_goal = pred_goal.detach().to('cpu').numpy()
    pred_traj = pred_traj.detach().to('cpu').numpy()
    
    if hasattr(dist_traj, 'mus'):
        dist_traj.to('cpu')
        dist_traj.squeeze(1)
    if hasattr(dist_goal, 'mus'):
        dist_goal.to('cpu')
        dist_goal.squeeze(1)
    if dim == 2:
        # #去正太化
        # X_global = X_global * std
        # y_global = y_global * std[:,:,:3]
        # pred_traj = np.transpose(pred_traj,(0,1,3,2))
        # std = np.expand_dims(std,3)
        # pred_traj = pred_traj * std[:,:,:3,:]
        # pred_traj = np.transpose(pred_traj,(0,1,3,2))

         # 扩展维度以匹配pred_traj的形状
        # if len(pred_traj.shape) == 4:  # (batch_size, T, K, 2)
        #     # 为每个样本、每个时间步、每个模式应用反标准化
        #     means_expanded = means[:, :2].reshape(batch_size, 1, 1, 2)  # 只取位置相关的均值和标准差
        #     stds_expanded = stds[:, :2].reshape(batch_size, 1, 1, 2)
        #     pred_traj = pred_traj * stds_expanded + means_expanded
        # else:  # (batch_size, T, 2)
        #     means_expanded = means[:, :2].reshape(batch_size, 1, 2)
        #     stds_expanded = stds[:, :2].reshape(batch_size, 1, 2)
        #     pred_traj = pred_traj * stds_expanded + means_expanded
          # 提取位置相关的均值和标准差（前2维），并调整维度
        # means形状：(batch_size, 1, 6) → 取前2维 → (batch_size, 1, 2)
        pos_means = means[..., :2]  # (batch_size, 1, 2)
        pos_stds = stds[..., :2]    # (batch_size, 1, 2)

        # 根据pred_traj的维度扩展，确保广播正确
        if len(pred_traj.shape) == 4:  # (batch, T, K, 2)
            # 扩展为(batch, 1, 1, 2)以匹配pred_traj的T和K维度
            pos_means_expanded = pos_means[:, None, :, :]  # (batch, 1, 1, 2)
            pos_stds_expanded = pos_stds[:, None, :, :]    # (batch, 1, 1, 2)
        else:  # (batch, T, 2)
            # 保持为(batch, 1, 2)以匹配T维度
            pos_means_expanded = pos_means  # (batch, 1, 2)
            pos_stds_expanded = pos_stds    # (batch, 1, 2)

        # 反标准化：pred_traj = pred_traj * std + mean
        pred_traj = pred_traj * pos_stds_expanded + pos_means_expanded


    if dim == 4:
        # BBOX: denormalize and change the mode
        _min = np.array(cfg.DATASET.MIN_BBOX)[None, None, :] # B, T, dim
        _max = np.array(cfg.DATASET.MAX_BBOX)[None, None, :]
        if cfg.DATASET.NORMALIZE == 'zero-one':
            if pred_goal is not None:
                pred_goal = pred_goal * (_max - _min) + _min
            pred_traj = pred_traj * (_max - _min) + _min
            y_global = y_global * (_max - _min) + _min
            X_global = X_global * (_max - _min) + _min
        elif cfg.DATASET.NORMALIZE == 'plus-minus-one':
            if pred_goal is not None:
                pred_goal = (pred_goal + 1) * (_max - _min)/2 + _min
            pred_traj = (pred_traj + 1) * (_max[None,...] - _min[None,...])/2 + _min[None,...]
            y_global = (y_global + 1) * (_max - _min)/2 + _min
            X_global = (X_global + 1) * (_max - _min)/2 + _min
        elif cfg.DATASET.NORMALIZE == 'none':
            pass
        else:
            raise ValueError()

        # NOTE: June 19, convert distribution from cxcywh to image resolution x1y1x2y2
        if hasattr(dist_traj, 'mus') and cfg.DATASET.NORMALIZE != 'none':
        
            _min = torch.FloatTensor(cfg.DATASET.MIN_BBOX)[None, None, :].repeat(batch_size, T, 1) # B, T, dim
            _max = torch.FloatTensor(cfg.DATASET.MAX_BBOX)[None, None, :].repeat(batch_size, T, 1)
            zeros = torch.zeros_like(_min[..., 0])
            
            if cfg.DATASET.NORMALIZE == 'zero-one':
                A = torch.stack([torch.stack([(_max-_min)[..., 0], zeros, zeros, zeros], dim=-1),
                                torch.stack([zeros, (_max-_min)[..., 1], zeros, zeros], dim=-1),
                                torch.stack([zeros, zeros, (_max-_min)[..., 2], zeros], dim=-1),
                                torch.stack([zeros, zeros, zeros, (_max-_min)[..., 3]], dim=-1),
                                ], dim=-2)
                b = torch.tensor(_min)
            elif cfg.DATASET.NORMALIZE == 'plus-minus-one':
                A = torch.stack([torch.stack([(_max-_min)[..., 0]/2, zeros, zeros, zeros], dim=-1),
                                torch.stack([zeros, (_max-_min)[..., 1]/2, zeros, zeros], dim=-1),
                                torch.stack([zeros, zeros, (_max-_min)[..., 2]/2, zeros], dim=-1),
                                torch.stack([zeros, zeros, zeros, (_max-_min)[..., 3]/2], dim=-1),
                                ], dim=-2)
                b = torch.stack([(_max+_min)[..., 0]/2, (_max+_min)[..., 1]/2, (_max+_min)[..., 2]/2, (_max+_min)[..., 3]/2],dim=-1)
            try:
                traj_mus = torch.matmul(A.unsqueeze(2), dist_traj.mus.unsqueeze(-1)).squeeze(-1) + b.unsqueeze(2)
                traj_cov = torch.matmul(A.unsqueeze(2), dist_traj.cov).matmul(A.unsqueeze(2).transpose(-1,-2))
                goal_mus = torch.matmul(A[:, 0:1, :], dist_goal.mus.unsqueeze(-1)).squeeze(-1) + b[:, 0:1, :]
                goal_cov = torch.matmul(A[:, 0:1, :], dist_goal.cov).matmul(A[:,0:1,:].transpose(-1,-2))
            except:
                raise ValueError()

    return X_global, y_global, pred_goal, pred_traj, dist_traj, dist_goal,TC

def predict_process(cfg, X_global, pred_traj,std, mean,pred_goal=None, dist_traj=None, dist_goal=None):
# def predict_process(cfg, X_global, pred_traj,h, w,pred_goal=None, dist_traj=None, dist_goal=None):
    '''post process the prediction output'''
    if len(pred_traj.shape) == 4:
        batch_size, T, K, dim = pred_traj.shape
    else:
        batch_size, T, dim = pred_traj.shape
    X_global = X_global.detach().to('cpu').numpy()
    std = std.detach().to('cpu').numpy()
    mean = mean.detach().to('cpu').numpy()
    if pred_goal is not None:
        pred_goal = pred_goal.detach().to('cpu').numpy()
    pred_traj = pred_traj.detach().to('cpu').numpy()
    
    if hasattr(dist_traj, 'mus'):
        dist_traj.to('cpu')
        dist_traj.squeeze(1)
    if hasattr(dist_goal, 'mus'):
        dist_goal.to('cpu')
        dist_goal.squeeze(1)
    if dim == 2:
        #去归一化
        # print('X_global',X_global)
        # print('std',std)
        # print('pred_traj',pred_traj)
        X_global = X_global * std + mean
        pred_traj = np.transpose(pred_traj,(0,1,3,2))
        std = std[:, :, :3]  # (2, 1, 3)
        mean = mean[:, :, :3]  # (2, 1, 3)
        std = np.expand_dims(std,3)
        mean = np.expand_dims(mean,3)
        pred_traj = pred_traj * std[:,:,:3,:]+mean
        pred_traj = np.transpose(pred_traj,(0,1,3,2))

        # #方法2：
        # X_global[:, [0, 3, 5]] *= w
        # X_global[:, [1, 4, 6]] *= h
        # pred_traj[:,[0]]*=w
        # pred_traj[:,[0]]*=h

    if dim == 4:
        # BBOX: denormalize and change the mode
        _min = np.array(cfg.DATASET.MIN_BBOX)[None, None, :] # B, T, dim
        _max = np.array(cfg.DATASET.MAX_BBOX)[None, None, :]
        if cfg.DATASET.NORMALIZE == 'zero-one':
            if pred_goal is not None:
                pred_goal = pred_goal * (_max - _min) + _min
            pred_traj = pred_traj * (_max - _min) + _min
            y_global = y_global * (_max - _min) + _min
            X_global = X_global * (_max - _min) + _min
        elif cfg.DATASET.NORMALIZE == 'plus-minus-one':
            if pred_goal is not None:
                pred_goal = (pred_goal + 1) * (_max - _min)/2 + _min
            pred_traj = (pred_traj + 1) * (_max[None,...] - _min[None,...])/2 + _min[None,...]
            y_global = (y_global + 1) * (_max - _min)/2 + _min
            X_global = (X_global + 1) * (_max - _min)/2 + _min
        elif cfg.DATASET.NORMALIZE == 'none':
            pass
        else:
            raise ValueError()

        # NOTE: June 19, convert distribution from cxcywh to image resolution x1y1x2y2
        if hasattr(dist_traj, 'mus') and cfg.DATASET.NORMALIZE != 'none':
        
            _min = torch.FloatTensor(cfg.DATASET.MIN_BBOX)[None, None, :].repeat(batch_size, T, 1) # B, T, dim
            _max = torch.FloatTensor(cfg.DATASET.MAX_BBOX)[None, None, :].repeat(batch_size, T, 1)
            zeros = torch.zeros_like(_min[..., 0])
            
            if cfg.DATASET.NORMALIZE == 'zero-one':
                A = torch.stack([torch.stack([(_max-_min)[..., 0], zeros, zeros, zeros], dim=-1),
                                torch.stack([zeros, (_max-_min)[..., 1], zeros, zeros], dim=-1),
                                torch.stack([zeros, zeros, (_max-_min)[..., 2], zeros], dim=-1),
                                torch.stack([zeros, zeros, zeros, (_max-_min)[..., 3]], dim=-1),
                                ], dim=-2)
                b = torch.tensor(_min)
            elif cfg.DATASET.NORMALIZE == 'plus-minus-one':
                A = torch.stack([torch.stack([(_max-_min)[..., 0]/2, zeros, zeros, zeros], dim=-1),
                                torch.stack([zeros, (_max-_min)[..., 1]/2, zeros, zeros], dim=-1),
                                torch.stack([zeros, zeros, (_max-_min)[..., 2]/2, zeros], dim=-1),
                                torch.stack([zeros, zeros, zeros, (_max-_min)[..., 3]/2], dim=-1),
                                ], dim=-2)
                b = torch.stack([(_max+_min)[..., 0]/2, (_max+_min)[..., 1]/2, (_max+_min)[..., 2]/2, (_max+_min)[..., 3]/2],dim=-1)
            try:
                traj_mus = torch.matmul(A.unsqueeze(2), dist_traj.mus.unsqueeze(-1)).squeeze(-1) + b.unsqueeze(2)
                traj_cov = torch.matmul(A.unsqueeze(2), dist_traj.cov).matmul(A.unsqueeze(2).transpose(-1,-2))
                goal_mus = torch.matmul(A[:, 0:1, :], dist_goal.mus.unsqueeze(-1)).squeeze(-1) + b[:, 0:1, :]
                goal_cov = torch.matmul(A[:, 0:1, :], dist_goal.cov).matmul(A[:,0:1,:].transpose(-1,-2))
            except:
                raise ValueError()

    return X_global, pred_goal, pred_traj, dist_traj, dist_goal,


def plot_trajectory_comparison_3d(X_global, y_global, pred_traj, sample_idx=1, show_all_preds=False):
    """
    画出历史轨迹、真实未来轨迹和预测轨迹（均值或全部）的3D图。

    参数:
    - X_global: ndarray, shape (B, 60, 8)，前三个特征为 (x, y, z)
    - y_global: ndarray, shape (B, 40, 3)，真实未来轨迹
    - pred_traj: ndarray, shape (B, 40, 20, 3)，20条预测轨迹
    - sample_idx: int，选择画哪个样本
    - show_all_preds: bool，是否显示全部20条预测轨迹，默认只显示平均轨迹
    """

    history = X_global[sample_idx, :, :3]       # (60, 3)
    gt_future = y_global[sample_idx]            # (40, 3)
    preds = pred_traj[sample_idx]               # (40, 20, 3)
    pred_mean = np.mean(preds, axis=1)          # (40, 3)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制历史轨迹
    ax.plot(history[:, 0], history[:, 1], history[:, 2], color='blue', label='History')

    # 绘制真实未来轨迹
    ax.plot(gt_future[:, 0], gt_future[:, 1], gt_future[:, 2], color='green', label='Ground Truth')

    # 绘制预测轨迹
    if show_all_preds:
        for j in range(preds.shape[1]):
            ax.plot(preds[:, j, 0], preds[:, j, 1], preds[:, j, 2],
                    color='orange', alpha=0.3, linewidth=1)
        ax.plot(pred_mean[:, 0], pred_mean[:, 1], pred_mean[:, 2],
                color='red', linestyle='--', label='Predicted (Mean)')
    else:
        ax.plot(pred_mean[:, 0], pred_mean[:, 1], pred_mean[:, 2],
                color='red', linestyle='--', label='Predicted (Mean)')

    # 图例与标签
    ax.set_title(f'3D Trajectory Comparison (Sample {sample_idx})')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    plt.tight_layout()
    plt.savefig("trajectory_plot.png")
    plt.close()
def plot_batch_trajectories_3d(X_global, y_global, pred_traj,
                                output_dir='trajectory_images',
                                show_all_preds=False,
                                max_samples=None):
    """
    批量画出整个 batch 的3D轨迹图并保存为图片。

    参数:
    - X_global: (B, 60, 8)，历史轨迹（前3个特征是坐标）
    - y_global: (B, 40, 3)，真实未来轨迹
    - pred_traj: (B, 40, 20, 3)，预测轨迹
    - output_dir: 图片保存目录
    - show_all_preds: 是否显示所有20条预测轨迹
    - max_samples: 限制最多画多少个样本（默认为全部）
    """

    B = X_global.shape[0]
    os.makedirs(output_dir, exist_ok=True)

    if max_samples is not None:
        B = min(B, max_samples)

    for i in range(B):
        history = X_global[i, :, :3]
        gt_future = y_global[i]
        preds = pred_traj[i]
        pred_mean = np.mean(preds, axis=1)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        # 历史轨迹
        ax.plot(history[:, 0], history[:, 1], history[:, 2], color='blue', label='History')

        # 真实轨迹
        ax.plot(gt_future[:, 0], gt_future[:, 1], gt_future[:, 2], color='green', label='Ground Truth')

        # 预测轨迹
        if show_all_preds:
            for j in range(preds.shape[1]):
                ax.plot(preds[:, j, 0], preds[:, j, 1], preds[:, j, 2],
                        color='orange', alpha=0.3, linewidth=1)
        # 均值预测轨迹
        ax.plot(pred_mean[:, 0], pred_mean[:, 1], pred_mean[:, 2],
                color='red', linestyle='--', label='Predicted (Mean)')

        ax.set_title(f'Sample {i}')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()

        # 保存图像
        save_path = os.path.join(output_dir, f"trajectory_{i}.png")
        plt.savefig(save_path)
        plt.close(fig)  # 关闭图形释放内存

        print(f"Saved: {save_path}")
def plot_best_prediction_3d(X_global, y_global, pred_traj, sample_idx=0):
    """
    画出历史轨迹、真实轨迹以及与真实轨迹最接近的那条预测轨迹（误差最小）。

    参数:
    - X_global: ndarray, (B, 60, 8)
    - y_global: ndarray, (B, 40, 3)
    - pred_traj: ndarray, (B, 40, 20, 3)
    - sample_idx: int，要画的样本编号
    """

    history = X_global[sample_idx, :, :2]
    gt_future = y_global[sample_idx, :, :2]
    preds = pred_traj[sample_idx, :, :, :2]  # shape: (40, 20, 3)

    # 计算误差 (40, 20)
    errors = np.linalg.norm(preds - gt_future[:, None, :], axis=2)
    total_errors = np.sum(errors, axis=0)  # shape: (20,)
    best_idx = np.argmin(total_errors)
    best_pred = preds[:, best_idx, :]      # shape: (40, 3)

    # 画图
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection=None)

    ax.plot(history[:, 0], history[:, 1], color='blue', label='History')
    ax.plot(gt_future[:, 0], gt_future[:, 1], color='green', label='Ground Truth')
    ax.plot(best_pred[:, 0], best_pred[:, 1],  color='magenta', linestyle='--', label='Best Prediction')

    ax.set_title(f'Best Prediction vs GT (Sample {sample_idx})')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.legend()
    plt.tight_layout()
    plt.show()
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

def plot_batch_best_predictions_3d(X_global, y_global, pred_traj,epoch,
                                   output_dir='best_predictions',
                                   max_samples=None):
    """
    为整个 batch 中每个样本绘制与真实轨迹最接近的预测轨迹，并保存图像。

    参数:
    - X_global: (B, 60, 8) 历史轨迹，前三个维度为坐标
    - y_global: (B, 40, 3) 真实未来轨迹
    - pred_traj: (B, 40, 20, 3) 预测未来轨迹
    - output_dir: 图片保存目录
    - max_samples: 最多处理前多少个样本（默认处理全部）
    """
    # B = X_global.shape[0]
    # if max_samples is not None:
    #     B = min(B, max_samples)

    # os.makedirs(output_dir, exist_ok=True)
    # i=B-1
    # #for i in range(B):
    # history = X_global[i, :, :3]
    # gt_future = y_global[i]
    # preds = pred_traj[i]  # shape: (40, 20, 3)

    # # 计算 L2 误差
    # errors = np.linalg.norm(preds - gt_future[:, None, :], axis=2)  # shape: (40, 20)
    # total_errors = np.sum(errors, axis=0)  # shape: (20,)
    # best_idx = np.argmin(total_errors)
    # best_pred = preds[:, best_idx, :]      # shape: (40, 3)

    # # 画图
    # fig = plt.figure(figsize=(8, 6))
    # ax = fig.add_subplot(111, projection='3d')
    # ax.plot(history[:, 0], history[:, 1], history[:, 2], color='blue', label='History')
    # ax.plot(gt_future[:, 0], gt_future[:, 1], gt_future[:, 2], color='green', label='Ground Truth')
    # ax.plot(best_pred[:, 0], best_pred[:, 1], best_pred[:, 2], color='magenta', linestyle='--', label='Best Prediction')

    # ax.set_title(f'Sample {i} - Best Prediction')
    # ax.set_xlabel('X')
    # ax.set_ylabel('Y')
    # ax.set_zlabel('Z')
    # ax.legend()

    # save_path = os.path.join(output_dir, f'best_pred_epoch_{epoch}.png')
    # plt.savefig(save_path)
    # plt.close(fig)

    # print(f"Saved: {save_path}")




    B = X_global.shape[0]
    if max_samples is not None:
        B = min(B, max_samples)

    os.makedirs(output_dir, exist_ok=True)
    i=B-1
    #for i in range(B):
    history = X_global[i, :, :2]
    gt_future = y_global[i, :, :2]
    preds = pred_traj[i, :, :, :2]  # shape: (40, 20, 3)

    # print("history:",history)
    # print("gt_future:",gt_future)
    # print("preds:",preds)

    # 计算 L2 误差
    errors = np.linalg.norm(preds - gt_future[:, None, :], axis=2)  # shape: (40, 20)
    total_errors = np.sum(errors, axis=0)  # shape: (20,)
    best_idx = np.argmin(total_errors)
    best_pred = preds[:, best_idx, :]      # shape: (40, 3)

    # 画图
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    ax.plot(history[:, 0], history[:, 1],color='blue', label='History')
    ax.plot(gt_future[:, 0], gt_future[:, 1],  color='green', label='Ground Truth')
    ax.plot(best_pred[:, 0], best_pred[:, 1],  color='magenta', linestyle='--', label='Best Prediction')

    ax.set_title(f'Sample {i} - Best Prediction')
    ax.set_xlim(-40, 40)
    ax.set_ylim(-20, 20)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.legend()

    save_path = os.path.join(output_dir, f'best_pred_epoch_{epoch}.png')
    plt.savefig(save_path)
    plt.close(fig)

    print(f"Saved: {save_path}")

def plot_batch_best_predictions_2d(X_global, y_global, pred_traj,epoch,
                                   output_dir='best_predictions',
                                   max_samples=None):
    """
    为整个 batch 中每个样本绘制与真实轨迹最接近的预测轨迹，并保存图像。

    参数:
    - X_global: (B, 60, 8) 历史轨迹，前三个维度为坐标
    - y_global: (B, 40, 3) 真实未来轨迹
    - pred_traj: (B, 40, 20, 3) 预测未来轨迹
    - output_dir: 图片保存目录
    - max_samples: 最多处理前多少个样本（默认处理全部）
    """
    # B = X_global.shape[0]
    # if max_samples is not None:
    #     B = min(B, max_samples)

    # os.makedirs(output_dir, exist_ok=True)
    # i=B-1
    # #for i in range(B):
    # history = X_global[i, :, :3]
    # gt_future = y_global[i]
    # preds = pred_traj[i]  # shape: (40, 20, 3)

    # # 计算 L2 误差
    # errors = np.linalg.norm(preds - gt_future[:, None, :], axis=2)  # shape: (40, 20)
    # total_errors = np.sum(errors, axis=0)  # shape: (20,)
    # best_idx = np.argmin(total_errors)
    # best_pred = preds[:, best_idx, :]      # shape: (40, 3)

    # # 画图
    # fig = plt.figure(figsize=(8, 6))
    # ax = fig.add_subplot(111, projection='3d')
    # ax.plot(history[:, 0], history[:, 1], history[:, 2], color='blue', label='History')
    # ax.plot(gt_future[:, 0], gt_future[:, 1], gt_future[:, 2], color='green', label='Ground Truth')
    # ax.plot(best_pred[:, 0], best_pred[:, 1], best_pred[:, 2], color='magenta', linestyle='--', label='Best Prediction')

    # ax.set_title(f'Sample {i} - Best Prediction')
    # ax.set_xlabel('X')
    # ax.set_ylabel('Y')
    # ax.set_zlabel('Z')
    # ax.legend()

    # save_path = os.path.join(output_dir, f'best_pred_epoch_{epoch}.png')
    # plt.savefig(save_path)
    # plt.close(fig)

    # print(f"Saved: {save_path}")



    
    # B = X_global.shape[0]
    # if max_samples is not None:
    #     B = min(B, max_samples)

    # os.makedirs(output_dir, exist_ok=True)

    # for i in range(B):
    #     history = X_global[i, :, :2]
    #     gt_future = y_global[i, :, :2]
    #     preds = pred_traj[i, :, :, :2]  # shape: (40, 20, 3)

    #     # 计算 L2 误差
    #     errors = np.linalg.norm(preds - gt_future[:, None, :], axis=2)  # shape: (40, 20)
    #     total_errors = np.sum(errors, axis=0)  # shape: (20,)
    #     best_idx = np.argmin(total_errors)
    #     best_pred = preds[:, best_idx, :]      # shape: (40, 3)

    #     # 画图
    #     fig = plt.figure(figsize=(8, 6))
    #     ax = fig.add_subplot(111)
    #     ax.plot(history[:, 0], history[:, 1],color='blue', label='History')
    #     ax.plot(gt_future[:, 0], gt_future[:, 1],  color='green', label='Ground Truth')
    #     ax.plot(best_pred[:, 0], best_pred[:, 1],  color='magenta', linestyle='--', label='Best Prediction')

    #     ax.set_title(f'Sample {i} - Best Prediction')
    #     # ax.set_xlim(-6, 14)
    #     # ax.set_ylim(0, 10)
    #     # ax.set_xlim(-10, 38)
    #     # ax.set_ylim(-12, 30)
    #     ax.set_xlabel('X')
    #     ax.set_ylabel('Y')
    #     ax.legend()

    #     # #训练时用的图片保存方法
    #     # save_dir = os.path.join("/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/result/graph/test", f"epoch_{epoch}")
    #     # os.makedirs(save_dir, exist_ok=True)  # 一次性建好
    #     # # 再拼文件路径
    #     # save_path = os.path.join(save_dir, f"best_pred_{i}.png")
    #     # plt.savefig(save_path)
    #     # plt.close(fig)


    #     ##使用时用的图片保存方法
    #     save_dir = os.path.join("/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/result/graph/infer")
    #     save_dir = "/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/result/graph/infer"
    #     os.makedirs(save_dir, exist_ok=True)
    #     # 找当前最大编号
    #     existing = [
    #         int(f.split("_")[-1].split(".")[0])
    #         for f in os.listdir(save_dir)
    #         if f.startswith("best_pred_") and f.endswith(".png")
    #     ]

    #     next_id = max(existing) + 1 if len(existing) > 0 else 1

    #     save_path = os.path.join(save_dir, f"best_pred_{next_id}.png")

    #     plt.savefig(save_path)

        # plt.close(fig)
    #     # print(f"Saved: {save_path}")





    B = X_global.shape[0]
    if max_samples is not None:
        B = min(B, max_samples)

    os.makedirs(output_dir, exist_ok=True)

    for i in range(B):
        history = X_global[i, :, :2]
        gt_future = y_global[i, :, :2]
        preds = pred_traj[i, :, :, :2]  # shape: (T, num_pred, 2)
        
        num_pred = preds.shape[1]
        T = preds.shape[0]

        # ===== 1. 剔除历史轨迹前面的补零 (x=0,y=0) =====
        valid_mask = ~np.all(history == 0, axis=1)
        history_valid = history[valid_mask]

        # ===== 2. 用平均距离找代表轨迹 =====
        preds_flat = preds.transpose(1, 0, 2).reshape(num_pred, T * 2)  # (num_pred, T*2)

        dist_matrix = np.linalg.norm(
            preds_flat[:, None, :] - preds_flat[None, :, :],
            axis=2
        )  # (num_pred, num_pred)

        # ===== 计算中心性 =====
        center_score = dist_matrix.mean(axis=1)

        # ===== 历史轨迹趋势 =====
        k = min(5, len(history_valid) - 1)

        hist_vec = history_valid[-1] - history_valid[-k]
        hist_norm = np.linalg.norm(hist_vec) + 1e-6

        trend_errors = []

        for j in range(num_pred):

            pred = preds[:, j, :]

            pred_vec = pred[1] - pred[0]
            pred_norm = np.linalg.norm(pred_vec) + 1e-6

            cos_sim = np.dot(hist_vec, pred_vec) / (hist_norm * pred_norm)

            trend_error = 1 - cos_sim

            trend_errors.append(trend_error)

        trend_errors = np.array(trend_errors)

        # ===== 综合评分 =====
        lambda_trend = 1.0

        final_score = center_score + lambda_trend * trend_errors

        best_idx = np.argmin(final_score)

        # ===== 3. 绘图 =====
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111)

        # 3.1 历史轨迹（已剔除补零）
        if len(history_valid) > 0:
            ax.plot(
                history_valid[:, 0], history_valid[:, 1],
                color='blue',
                linewidth=3,
                label='History',
                marker='o',
                markersize=4
            )

        # 3.2 真实未来轨迹
        ax.plot(
            gt_future[:, 0], gt_future[:, 1],
            color='green',
            linewidth=3,
            label='Ground Truth',
            marker='s',
            markersize=4
        )

        # 3.3 所有预测轨迹
        for j in range(num_pred):
            pred = preds[:, j, :]
            if j == best_idx:
                ax.plot(
                    pred[:, 0], pred[:, 1],
                    color='red',
                    linewidth=2.5,
                    linestyle='-',
                    alpha=1.0,
                    label=f'Representative Prediction (ID:{j})'
                )
            else:
                ax.plot(
                    pred[:, 0], pred[:, 1],
                    color='orange',
                    linewidth=1,
                    linestyle='-',
                    alpha=0.3
                )

        # 3.4 标记代表轨迹起点和终点
        best_pred = preds[:, best_idx, :]
        ax.scatter(
            best_pred[0, 0], best_pred[0, 1],
            color='red',
            s=100,
            zorder=5,
            marker='*'
        )
        ax.scatter(
            best_pred[-1, 0], best_pred[-1, 1],
            color='darkred',
            s=100,
            zorder=5,
            marker='*'
        )

        ax.set_title(f'Sample {i} - All Predictions (Representative)')
        # ax.set_xlim(1.4, 2.5)   # X 范围：自己改
        # ax.set_ylim(-1.8, -0.8)   # Y 范围：自己改
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        # ===== 4. 保存 =====
        save_dir = "/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/result/graph/infer"
        os.makedirs(save_dir, exist_ok=True)

        existing = [
            int(f.split("_")[-1].split(".")[0])
            for f in os.listdir(save_dir)
            if f.startswith("all_pred_") and f.endswith(".png")
        ]
        next_id = max(existing) + 1 if len(existing) > 0 else 1

        save_path = os.path.join(save_dir, f"all_pred_{next_id}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

def plot_predictions(X_global, pred_traj,
                                   output_dir='best_predictions',
                                   max_samples=None):
    B = X_global.shape[0]
    if max_samples is not None:
        B = min(B, max_samples)

    # os.makedirs(output_dir, exist_ok=True)
    # i=B-1
    for i in range(B):
        history = X_global[i, :, :2]
        preds = pred_traj[i, :, :, :2]  # shape: (40, 20, 3)

        # print("history:",history)
        # print("gt_future:",gt_future)
        # print("preds:",preds)

        # 计算 L2 误差
        # errors = np.linalg.norm(preds - gt_future[:, None, :], axis=2)  # shape: (40, 20)
        # total_errors = np.sum(errors, axis=0)  # shape: (20,)
        # best_idx = np.argmin(total_errors)
        best_pred = preds[:,0, :]      # shape: (40, 3)

        # 画图
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111)
        ax.plot(history[:, 0], history[:, 1],color='blue', label='History')
        ax.plot(best_pred[:, 0], best_pred[:, 1],  color='magenta', linestyle='--', label='Best Prediction')

        ax.set_title(f'Sample {i} - Best Prediction')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend()


        save_path = os.path.join("/home/pc/code/STGlow-UAV/预测/graph", f'best_pred_{i}.png')
        plt.savefig(save_path)
        plt.close(fig)

        print(f"Saved: {save_path}")        

def plot_EAD_points(
        x_vals, y_vals,
        title="AED/TC",
        color='blue', alpha=0.6,
):
    """
    绘制二维点图，自动或手动控制坐标轴范围。

    参数：
        x_vals, y_vals: ndarray, shape 为 (B,) 或 (B,1)
        xtick_fmt, ytick_fmt: 坐标轴格式字符串
        tight_xlim, tight_ylim: 是否自动缩紧坐标范围
        padding_ratio: 数据边界扩展比例（默认5%）
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    x = np.squeeze(x_vals)
    y = np.squeeze(y_vals)


    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Inputs must be 1D after squeeze.")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must be same length.")
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(),y.max()
    plt.figure(figsize=(6, 6))
    plt.scatter(x, y, c=color, alpha=alpha)
    plt.xlabel("TC")
    plt.ylabel("AED")
    plt.xlim(x_min,x_max)
    plt.ylim(y_min,y_max)
    plt.title(title)


    plt.tight_layout()
    plt.show()

def plot_FDE_points(
        x_vals, y_vals,
        title="FDE/TC",
        color='blue', alpha=0.6,
):
    """
    绘制二维点图，自动或手动控制坐标轴范围。

    参数：
        x_vals, y_vals: ndarray, shape 为 (B,) 或 (B,1)
        xtick_fmt, ytick_fmt: 坐标轴格式字符串
        tight_xlim, tight_ylim: 是否自动缩紧坐标范围
        padding_ratio: 数据边界扩展比例（默认5%）
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    x = np.squeeze(x_vals)
    y = np.squeeze(y_vals)


    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Inputs must be 1D after squeeze.")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must be same length.")
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(),y.max()
    plt.figure(figsize=(6, 6))
    plt.scatter(x, y, c=color, alpha=alpha)
    plt.xlabel("TC")
    plt.ylabel("ADE")
    plt.xlim(x_min,x_max)
    plt.ylim(y_min,y_max)
    plt.title(title)


    plt.tight_layout()
    plt.show()


def plot_custom_2d_best(history, prediction, ground_truth, save_path=None):
    """
    history       : [T_hist, 2]
    prediction    : [K, T_pred, 2]  多模态预测
    ground_truth  : [T_pred, 2]     真值
    只画 ADE 最小的那一条预测轨迹
    """
    # 计算每条预测轨迹的 ADE
    def compute_ade(pred, gt):
        return np.mean(np.linalg.norm(pred - gt, axis=-1))

    ades = [compute_ade(pred, ground_truth) for pred in prediction]
    best_idx = int(np.argmin(ades))
    best_pred = prediction[best_idx]

    # 画图
    plt.figure(figsize=(6, 6))
    plt.plot(history[:, 0], history[:, 1],
             color='black', linewidth=2, label='History')
    plt.plot(best_pred[:, 0], best_pred[:, 1],
             color='red',  linewidth=2, label=f'Best Pred (ADE={ades[best_idx]:.2f})')
    plt.plot(ground_truth[:, 0], ground_truth[:, 1],
             color='blue', linewidth=2, label='Ground Truth')

    plt.title("Best Prediction vs Ground Truth")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True)
    plt.axis('equal')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()