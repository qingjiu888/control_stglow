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
    def __init__(self, cfg, split, raw_data=None, mode='train'):
        self.cfg = cfg
        self.split = split
        self.mode = mode  # 👉 已经没用了，全部强制按 train 跑

        conf_json = open(cfg.DATASET.ETH_CONFIG, 'r')
        hyperparams = json.load(conf_json)
        
        hyperparams['minimum_history_length'] = self.cfg.MODEL.INPUT_LEN-1 if self.split == 'test' else 1
        hyperparams['maximum_history_length'] = self.cfg.MODEL.INPUT_LEN-1

        hyperparams['state'] = {'PEDESTRIAN':{'position':['x','y'], 'velocity':['x','y'], 'acceleration':['x','y']}}
        hyperparams['pred_state'] = {'PEDESTRIAN':{'position':['x','y']}}
        
        if raw_data is not None:
            self.raw_data = raw_data
            print(f"Successfully loaded raw_data directly for {split} split (size: {len(self.raw_data)})")
        else:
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
        
        self.hyperparams = hyperparams
        self.input_len = self.cfg.MODEL.INPUT_LEN
        self.pred_len = self.cfg.MODEL.PRED_LEN
        
        self.samples = self._build_samples()
        
    def _pad_history(self, history_seq, target_length, pad_value=0.0):
        if len(history_seq) >= target_length:
            return history_seq[-target_length:]
        else:
            pad_length = target_length - len(history_seq)
            if len(history_seq.shape) == 1:
                padded = np.pad(history_seq, (pad_length, 0), constant_values=pad_value)
            else:
                padded = np.pad(history_seq, ((pad_length, 0), (0, 0)), constant_values=pad_value)
            return padded
    
    def _build_samples(self):
        samples = []
        for data_idx, data_item in enumerate(self.raw_data):
            if not isinstance(data_item, dict) or 'self_traj' not in data_item or 'neighbor_trajs' not in data_item:
                print(f"Warning: Invalid data format at index {data_idx}, skipping")
                continue
            traj = data_item['self_traj']
            if not isinstance(traj, np.ndarray) or traj.shape[1] != 6:
                print(f"Warning: Invalid self_traj shape at index {data_idx}, skipping")
                continue

            # ✅ 全部强制保留
            samples.append({'data_idx': data_idx})
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def _standardize_data(self, data, mean=None, std=None):
        if mean is None:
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
        std = np.where(std == 0, 1e-6, std)
        return (data - mean) / std, mean, std
    
    def __getitem__(self, index):
        sample = self.samples[index]
        data_idx = sample['data_idx']
        data_item = self.raw_data[data_idx]
        traj = data_item['self_traj']
        neighbor_trajs = data_item['neighbor_trajs']

        # ==============================================
        # ✅ 核心修改：不管什么 mode，全都用 TRAIN 逻辑
        # ==============================================
        future_seq = traj[-self.pred_len:]
        history_seq = traj[:-self.pred_len]
        actual_history_len = min(len(history_seq), self.input_len)

        history_seq = self._pad_history(history_seq, self.input_len, pad_value=0.0)
        history_pos = history_seq[:, :2]
        
        non_padded_history = history_seq[-actual_history_len:] if actual_history_len > 0 else history_seq
        history_mean = non_padded_history.mean(axis=0, keepdims=True) if len(non_padded_history) > 0 else np.zeros((1, 6))
        history_std = non_padded_history.std(axis=0, keepdims=True) if len(non_padded_history) > 0 else np.ones((1, 6))
        history_std = np.where(history_std == 0, 1e-6, history_std)
        
        history_st = (history_seq - history_mean) / history_std
        future_pos = future_seq[:, :2]
        future_st = (future_pos - history_mean[:, :2]) / history_std[:, :2]
        
        neighbors_data_list = []
        neighbors_data_st_list = []
        neighbors_data_list.append(history_seq)
        neighbors_data_st_list.append(history_st)

        for neighbor_traj in neighbor_trajs:
            if len(neighbor_traj) >= self.pred_len:
                neighbor_history = neighbor_traj[:-self.pred_len]
                neighbor_history = self._pad_history(neighbor_history, self.input_len, pad_value=0.0)
                neighbors_data_list.append(neighbor_history)
                neighbor_st = (neighbor_history - history_mean) / history_std
                neighbors_data_st_list.append(neighbor_st)
        
        x_t = torch.tensor(history_seq, dtype=torch.float32)
        x_st_t = torch.tensor(history_st, dtype=torch.float32)
        y_t = torch.tensor(future_pos, dtype=torch.float32)
        y_st_t = torch.tensor(future_st, dtype=torch.float32)

        mean_t = torch.tensor(history_mean, dtype=torch.float32)
        std_t = torch.tensor(history_std, dtype=torch.float32)
        
        neighbors_data_np = np.stack(neighbors_data_list, axis=0)
        neighbors_data_st_np = np.stack(neighbors_data_st_list, axis=0)
        neighbors_data = torch.tensor(neighbors_data_np, dtype=torch.float32)
        neighbors_data_st = torch.tensor(neighbors_data_st_np, dtype=torch.float32)
    
        neigh_num = neighbors_data.shape[0]
        
        # ==============================
        # ✅ 修复空 heading 报错
        # ==============================
        if actual_history_len >= 2:
            target_head = x_t[self.input_len-1, :2] - x_t[self.input_len-2, :2]
            target_head_norm = torch.norm(target_head, dim=-1)
        else:
            target_head = torch.zeros(2, dtype=torch.float32)
            target_head_norm = torch.tensor(1.0, dtype=torch.float32)
        
        if neigh_num > 0 and actual_history_len >= 2:
            neighbors_head = neighbors_data[:, self.input_len-1, :2] - neighbors_data[:, self.input_len-2, :2]
            neighbors_head_norm = torch.norm(neighbors_head, dim=-1)
            cos_heading = torch.matmul(target_head.unsqueeze(0), neighbors_head.T) / (
                    target_head_norm * neighbors_head_norm + 1e-6)
            cos_heading = cos_heading.squeeze(0)
        else:
            cos_heading = torch.zeros(1, dtype=torch.float32)  # 🔥 修复空

        first_history_index = self.input_len - actual_history_len

        ret = {
            'input_x': x_t,
            'input_x_st': x_st_t,
            'target_y': y_t,          # ✅ 永远有真值
            'target_y_st': y_st_t,
            'neighbors_x': list(neighbors_data),
            'neighbors_x_st': list(neighbors_data_st),
            'neigh_num': neigh_num,
            'heading': list(cos_heading),
            'first_history_indices': first_history_index,
            'mean': mean_t,
            'std': std_t
        }
        return ret


class NodeTypeDataset(data.Dataset):
    def __init__(self, env, node_type, state, pred_state, node_freq_mult,
                 scene_freq_mult, hyperparams, augment=False, **kwargs):
        pass
    
    def __len__(self):
        return 0
    
    def __getitem__(self, i):
        return None