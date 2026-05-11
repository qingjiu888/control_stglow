'''
NOTE: May 6 
Adopt the Trajectron dataset to make experiment easier

TODO: convert to our own dataset format later
'''
import os
import sys
sys.path.append(os.path.realpath('../datasets'))
import numpy as np
import torch
from torch.utils import data
import dill
import json
import pickle
from configs import cfg

class ETHUCYDataset(data.Dataset):
    def __init__(self, cfg, split,raw_data=None,mode='train'):
        self.cfg = cfg
        self.split = split
        self.mode = mode 

        conf_json = open(cfg.DATASET.ETH_CONFIG, 'r')
        hyperparams = json.load(conf_json)
        
        # May 20, updated based on discussiing with Trajectron++
        # June 4th, change hist len to 7 so that the total len is 8
        hyperparams['minimum_history_length'] = self.cfg.MODEL.INPUT_LEN-1 if self.split == 'test' else 1
        hyperparams['maximum_history_length'] = self.cfg.MODEL.INPUT_LEN-1

        hyperparams['state'] = {'PEDESTRIAN':{'position':['x','y'], 'velocity':['x','y'], 'acceleration':['x','y']}}
        hyperparams['pred_state'] = {'PEDESTRIAN':{'position':['x','y']}}
        
        if raw_data is not None:
            self.raw_data = raw_data
            print(f"Successfully loaded raw_data directly for {split} split (size: {len(self.raw_data)})")
        else:
            # 原有文件读取逻辑
            if split == 'train':
                pkl_path = os.path.join(cfg.DATASET.TRAJECTORY_PATH, cfg.DATASET.NAME+'_train.pkl')
            elif split == 'val':
                pkl_path = os.path.join(cfg.DATASET.TRAJECTORY_PATH, cfg.DATASET.NAME+'_val.pkl')
            elif split == 'test':
                pkl_path = os.path.join(cfg.DATASET.TRAJECTORY_PATH, cfg.DATASET.NAME+'_test.pkl')
            else:
                raise ValueError(f"Invalid split: {split}")
            
            with open(pkl_path, 'rb') as f:
                self.raw_data = dill.load(f, encoding='latin1')
            print(f"Loaded data from {pkl_path} (size: {len(self.raw_data)})")
            self.mode = 'train'
        
        # 设置超参数
        self.hyperparams = hyperparams
        self.input_len = self.cfg.MODEL.INPUT_LEN
        self.pred_len = self.cfg.MODEL.PRED_LEN if mode == 'train' else 0
        
        # 构建样本索引
        self.samples = self._build_samples()
        
    def _pad_history(self, history_seq, target_length, pad_value=0.0):
        """在前面填充历史序列"""
        if len(history_seq) >= target_length:
            return history_seq[-target_length:]  # 取最后target_length个
        else:
            pad_length = target_length - len(history_seq)
            if len(history_seq.shape) == 1:
                padded = np.pad(history_seq, (pad_length, 0), constant_values=pad_value)
            else:
                padded = np.pad(history_seq, ((pad_length, 0), (0, 0)), constant_values=pad_value)
            return padded
    
    def _build_samples(self):
        """构建样本索引列表 - 确保未来轨迹长度固定为pred_len"""
        samples = []
        for data_idx, data_item in enumerate(self.raw_data):
             # 检查是否包含必要的键
            if not isinstance(data_item, dict) or 'self_traj' not in data_item or 'neighbor_trajs' not in data_item:
                print(f"Warning: Invalid data format at index {data_idx}, skipping")
                continue
            traj = data_item['self_traj']  # shape: (seq_len, 6)

            # 检查 self_traj 的形状
            if not isinstance(traj, np.ndarray) or traj.shape[1] != 6:
                print(f"Warning: Invalid self_traj shape at index {data_idx}, skipping")
                continue
            seq_len = traj.shape[0]
            min_required_length = (self.input_len // 2) + self.pred_len

            
            # 根据模式选择样本构建策略
            if self.mode == 'train':
                # 训练模式：需要足够长的轨迹来包含未来点
                if len(traj) >= min_required_length:
                    samples.append({'data_idx': data_idx})
            else:
                # # 预测模式：只需要有足够的历史轨迹
                # if len(traj) >= self.input_len//2:
                #     samples.append({'data_idx': data_idx})
                
                # 预测模式：只需要有足够的历史轨迹
                if len(traj) >= 0:
                    samples.append({'data_idx': data_idx})
            
            
                
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def _standardize_data(self, data, mean=None, std=None):
        """标准化数据"""
        if mean is None:
            # 只对非零部分计算均值（排除填充的0）
            non_zero_mask = np.any(data != 0, axis=1)
            if np.sum(non_zero_mask) > 0:
                mean = data[non_zero_mask].mean(axis=0, keepdims=True)
            else:
                mean = np.zeros((1, data.shape[1]))
        if std is None:
            non_zero_mask = np.any(data != 0, axis=1)
            if np.sum(non_zero_mask) > 0:
                std = data[non_zero_mask].std(axis=0, keepdims=True)
            else:
                std = np.ones((1, data.shape[1]))
        std = np.where(std == 0, 1e-6, std)  # 避免除零
        return (data - mean) / std, mean, std
    
    def __getitem__(self, index):
        # 按需加载单个样本的数据
        sample = self.samples[index]
        data_idx = sample['data_idx']
        
        # 获取对应的原始数据
        data_item = self.raw_data[data_idx]
        traj = data_item['self_traj']  # 轨迹
        neighbor_trajs = data_item['neighbor_trajs']  # 邻居轨迹

        # # 确保轨迹有效
        # if traj is None or len(traj) == 0:
        #     raise ValueError(f"Trajectory at index {data_idx} is empty or None.=======================================")
        
        # 提取未来轨迹（固定长度：最后pred_len个点）
         # 根据模式处理轨迹
        if self.mode == 'train':
            # 训练模式：需要未来轨迹作为监督信号
            future_seq = traj[-self.pred_len:]  # (pred_len, 6)
            history_seq = traj[:-self.pred_len]  # 剩余的历史部分
        else:
            # 预测模式：只需要历史轨迹
            future_seq = None
            history_seq = traj[-self.input_len:]  
        
        # 提取历史轨迹（剩余部分，不够时在前面填充）
        history_seq = self._pad_history(history_seq, self.input_len, pad_value=0.0)  # 填充到input_len
        
        # 计算实际有效历史长度（非填充部分）
        if self.mode == 'train':
            actual_history_len = min(len(traj) - self.pred_len, self.input_len)
        else:
            actual_history_len = min(len(traj), self.input_len)
        
        # 只取位置作为预测目标
        history_pos = history_seq[:, :2]  # (input_len, 2)
        
        # 标准化 - 使用历史序列的统计量（排除填充部分）
        non_padded_history = history_seq[-actual_history_len:] if actual_history_len > 0 else history_seq
        history_mean = non_padded_history.mean(axis=0, keepdims=True) if len(non_padded_history) > 0 else np.zeros((1, 6))
        history_std = non_padded_history.std(axis=0, keepdims=True) if len(non_padded_history) > 0 else np.ones((1, 6))
        history_std = np.where(history_std == 0, 1e-6, history_std)
        
        history_st = (history_seq - history_mean) / history_std
        if self.mode == 'train':
            future_pos = future_seq[:, :2]  # (pred_len, 2)
            future_st = (future_pos - history_mean[:, :2]) / history_std[:, :2]
        
        # 处理邻居数据（同样处理：固定未来，填充历史）
        neighbors_data_list = []  # 存储 numpy arrays
        neighbors_data_st_list = []  # 存储 numpy arrays
        neighbors_data_list.append(history_seq)  # 添加自己的历史数据
        neighbors_data_st_list.append(history_st)  # 添加自己的标准化数据

        for neighbor_traj in neighbor_trajs:
            if len(neighbor_traj) >= self.pred_len:
                # 邻居的未来轨迹（固定长度）
                neighbor_future = neighbor_traj[-self.pred_len:]
                
                # 邻居的历史轨迹（填充处理）
                neighbor_history = neighbor_traj[:-self.pred_len]
                neighbor_history = self._pad_history(neighbor_history, self.input_len, pad_value=0.0)
                neighbors_data_list.append(neighbor_history)
                
                # 邻居标准化（使用目标的历史统计量，保持一致性）
                neighbor_st = (neighbor_history - history_mean) / history_std
                neighbors_data_st_list.append(neighbor_st)
        
        # 转换为torch tensor
        x_t = torch.tensor(history_seq, dtype=torch.float32)  # 历史输入
        x_st_t = torch.tensor(history_st, dtype=torch.float32)
        
        if self.mode == 'train':
            y_t = torch.tensor(future_pos, dtype=torch.float32)   # 未来目标
            y_st_t = torch.tensor(future_st, dtype=torch.float32)
        else:
            y_t = torch.zeros((0, 2), dtype=torch.float32)  # 预测模式返回空未来
            y_st_t = torch.zeros((0, 2), dtype=torch.float32)

        # 保存标准化参数用于反标准化
        mean_t = torch.tensor(history_mean, dtype=torch.float32)
        std_t = torch.tensor(history_std, dtype=torch.float32)
        
        if len(neighbors_data_list) > 0:
            # 堆叠所有邻居
            neighbors_data_np = np.stack(neighbors_data_list, axis=0)
            neighbors_data_st_np = np.stack(neighbors_data_st_list, axis=0)
            neighbors_data = torch.tensor(neighbors_data_np, dtype=torch.float32)
            neighbors_data_st = torch.tensor(neighbors_data_st_np, dtype=torch.float32)
        else:
            # 没有邻居时，创建形状正确的空张量
            neighbors_data = torch.zeros((0, self.input_len, 6), dtype=torch.float32)
            neighbors_data_st = torch.zeros((0, self.input_len, 6), dtype=torch.float32)
    
        
        neigh_num = neighbors_data.shape[0]
        
        # 计算航向角（使用历史部分的最后两个有效点）
        if actual_history_len >= 2:
            # 使用最后两个有效历史点计算航向
            target_head = x_t[self.input_len-1, :2] - x_t[self.input_len-2, :2]
            target_head_norm = torch.norm(target_head, dim=-1)
        else:
            target_head = torch.zeros(2, dtype=torch.float32)
            target_head_norm = torch.tensor(1.0, dtype=torch.float32)
        
        if neigh_num > 0 and actual_history_len >= 2:
            # 邻居的航向计算（同样使用历史部分的最后两个点）
            neighbors_head = neighbors_data[:, self.input_len-1, :2] - neighbors_data[:, self.input_len-2, :2]
            neighbors_head_norm = torch.norm(neighbors_head, dim=-1)
            cos_heading = torch.matmul(target_head.unsqueeze(0), neighbors_head.T) / (
                    target_head_norm * neighbors_head_norm + 1e-6)
            cos_heading = cos_heading.squeeze(0)
        else:
            cos_heading = torch.zeros(0, dtype=torch.float32)
        
        # 设置 first_history_index - 表示有效历史数据的起始位置
        first_history_index = self.input_len - actual_history_len

        ret = {}
        ret['input_x'] = x_t
        ret['input_x_st'] = x_st_t
        ret['target_y'] = y_t
        ret['target_y_st'] = y_st_t
        ret['neighbors_x'] = list(neighbors_data)
        ret['neighbors_x_st'] = list(neighbors_data_st)
        ret['neigh_num'] = neigh_num
        ret['heading'] = list(cos_heading)
        ret['first_history_indices'] = first_history_index
        ret['mean'] = mean_t  # 标准化均值
        ret['std'] = std_t  # 标准化标准差
        return ret


# 为了保持兼容性，保留原有的类定义（但实际不会使用）
class NodeTypeDataset(data.Dataset):
    def __init__(self, env, node_type, state, pred_state, node_freq_mult,
                 scene_freq_mult, hyperparams, augment=False, **kwargs):
        pass
    
    def __len__(self):
        return 0
    
    def __getitem__(self, i):
        return None
    
