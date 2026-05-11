import torch
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import os
from scipy.signal import savgol_filter
import math
import numpy as np


class MyTrajectoryDataset(Dataset):
    #初始化一个轨迹数据集，读取指定目录下的 CSV 文件，将经纬度坐标转换为 ECEF 坐标，并将满足长度要求的轨迹数据存储为 PyTorch 张量。
    def __init__(self, root_dir, input_len=90, pred_len=30, normalize=True, smooth=True, win=9, poly=3):
        self.root_dir = root_dir#数据根目录，存放 CSV 文件
        self.input_len = input_len#输入序列长度（默认 60），如历史轨迹长度
        self.pred_len = pred_len#预测序列长度（默认 40），如未来轨迹长度
        self.normalize = normalize#是否归一化数据（默认 True）。
        self.files = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith('.csv')]#得到csv文件的绝对路径
        self.smooth = smooth
        self.win = win
        self.poly = poly
        self.data = []
        
        raw_trajs = []
        # 读取所有轨迹
        for file in self.files:
            df = pd.read_csv(file, sep=r'\s+|,|;', header=None,engine='python')#读取每个 CSV 文件
            data = df.values#将DataFrame转换为 NumPy 数组。
            if data.shape[0] >= input_len + pred_len:   
                data = savgol_filter(data, self.win, self.poly, axis=0)  
                self.data.append(torch.tensor(data, dtype=torch.float32))#将 NumPy 数组转换为 PyTorch 张量，并指定数据类型为 32 位浮点数。将转换后的张量添加到 self.data 列表中
                #最后这个data就是每一个张量里是一个cvs

    #返回数据集中包含的轨迹样本总数
    def __len__(self):
        return len(self.data)

    #根据给定的索引获取对应的轨迹样本，可选地对数据进行归一化处理，并返回包含输入序列、目标序列（未来轨迹）和标准差的字典。
    def __getitem__(self, idx):
        traj = self.data[idx]#获取索引为 idx 的轨迹数据
        if self.normalize:

            #（1）方法1：平均值、方差法
            mean = traj.mean(dim=0, keepdim=True)#计算轨迹数据在每列上的均值,dim=0 表示按列计算，keepdim=True 保持维度不变
            std = traj.std(dim=0, keepdim=True) + 1e-6  # 防止除以0
            traj = (traj - mean)/std# 对轨迹数据进行归一化处理：(值 - 均值) / 标准差

            # #（2）方法2：
            # high=108
            # width=192
            # traj[:, [0, 3, 5]] /= width
            # traj[:, [1, 4, 6]] /= high

            # #（3）方法3:
            # x_min=traj[:, 0].min()
            # x_max=traj[:, 0].max()
            # y_min=traj[:, 1].min()
            # y_max=traj[:, 1].max()
            # traj[:, [0, 3, 5]] = (traj[:, [0, 3, 5]] - x_min) / (x_max - x_min)
            # traj[:, [1, 4, 6]] = (traj[:, [1, 4, 6]] - y_min) / (y_max - y_min)

            df = pd.DataFrame(traj)# 将归一化后的轨迹数据转换为 Pandas DataFrame
            input_seq = traj[:self.input_len]# 从轨迹数据中提取输入序列，长度为 self.input_len
            future_seq = traj[self.input_len:self.input_len + self.pred_len]# 从轨迹数据中提取未来序列，长度为 self.pred_len

        return {"input_x":input_seq, "target_y":future_seq[:,:3],"std":std}
        # return {"input_x":input_seq, "target_y":future_seq[:,:3],"high":high,"width":width}

def get_dataloaders(root_dir, input_len=90, pred_len=30, batch_size=64, normalize=True):
    dataset = MyTrajectoryDataset(root_dir, input_len, pred_len, normalize)
    # print("dataset len:",len(dataset))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    # print("dataloader len:",len(dataloader))


    return dataloader


class MyPredictDataset(Dataset):
    #初始化一个轨迹数据集，读取指定目录下的 CSV 文件，将经纬度坐标转换为 ECEF 坐标，并将满足长度要求的轨迹数据存储为 PyTorch 张量。
    def __init__(self, root_dir, input_len=90, pred_len=30, normalize=True, smooth=True, win=9, poly=3):
        self.root_dir = root_dir#数据根目录，存放 CSV 文件
        self.input_len = input_len#输入序列长度（默认 60），如历史轨迹长度
        self.pred_len = pred_len#预测序列长度（默认 40），如未来轨迹长度
        self.normalize = normalize#是否归一化数据（默认 True）。
        self.files = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith('.csv')]#得到csv文件的绝对路径
        self.smooth = smooth
        self.win = win
        self.poly = poly
        self.data = []
        
        raw_trajs = []
        # 读取所有轨迹
        for file in self.files:
            df = pd.read_csv(file, sep=r'\s+|,|;', header=None,engine='python')#读取每个 CSV 文件
            data = df.values#将DataFrame转换为 NumPy 数组。
            # print('data',data)
            if data.shape[0] >= input_len + pred_len:   
                data = savgol_filter(data, self.win, self.poly, axis=0)  
                self.data.append(torch.tensor(data, dtype=torch.float32))#将 NumPy 数组转换为 PyTorch 张量，并指定数据类型为 32 位浮点数。将转换后的张量添加到 self.data 列表中
                #最后这个data就是每一个张量里是一个cvs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        traj = self.data[idx]#获取索引为 idx 的轨迹数据
        if self.normalize:
            mean = traj.mean(dim=0, keepdim=True)
            std = traj.std(dim=0, keepdim=True) + 1e-6  # 防止除以0
            traj = (traj - mean)/std
            df = pd.DataFrame(traj)
            input_seq = traj[:self.input_len]
 
        return {"input_x":input_seq, "std":std, "mean":mean}

def obtain_dataloaders(root_dir, input_len=90, batch_size=30, normalize=True):
    dataset = MyPredictDataset(root_dir, input_len,normalize)
    # print("dataset len:",len(dataset))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    # print("dataloader len:",len(dataloader))

    return dataloader

class MyPredict(Dataset):
    #初始化一个轨迹数据集，读取指定目录下的 CSV 文件，将经纬度坐标转换为 ECEF 坐标，并将满足长度要求的轨迹数据存储为 PyTorch 张量。
    def __init__(self, data, input_len=90, pred_len=30, normalize=True, smooth=True, win=9, poly=3):
        self.input_len = input_len#输入序列长度（默认 60），如历史轨迹长度
        self.pred_len = pred_len#预测序列长度（默认 40），如未来轨迹长度
        self.normalize = normalize#是否归一化数据（默认 True）。
        self.smooth = smooth
        self.win = win
        self.poly = poly
        self.data = []
        raw_trajs = []
        # 读取所有轨迹

        # data = data_array = np.array([[d["key1"], d["key2"], ..., d["key8"]] for d in data])
        if data.shape[0] >= input_len:   
            data = savgol_filter(data, self.win, self.poly, axis=0)  
            self.data.append(torch.tensor(data, dtype=torch.float32))#将 NumPy 数组转换为 PyTorch 张量，并指定数据类型为 32 位浮点数。将转换后的张量添加到 self.data 列表中
            #最后这个data就是每一个张量里是一个cvs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        traj = self.data[idx]#获取索引为 idx 的轨迹数据
        if self.normalize:
            mean = traj.mean(dim=0, keepdim=True)
            std = traj.std(dim=0, keepdim=True) + 1e-6  # 防止除以0
            traj = (traj - mean)/std
            df = pd.DataFrame(traj)
            input_seq = traj[:self.input_len]
 
        return {"input_x":input_seq, "std":std, "mean":mean}

def learn_dataloaders(data, input_len=90, batch_size=2, normalize=True):
    # print(f"learn_dataloaders: input type: {type(data)}")
    # if isinstance(data, np.ndarray):
        # print(f"  → shape: {data.shape}")
    # elif isinstance(data, list):
        # print(f"  → list len: {len(data)}")
    # else:
        # print("  → Unknown format")

    # continue with original logic...

    dataset = MyPredict(data, input_len,normalize)
    # print("dataset len:",len(dataset))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    # print("dataloader len:",len(dataloader))

    return dataloader
