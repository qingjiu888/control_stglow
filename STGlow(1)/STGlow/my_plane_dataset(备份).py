import torch
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import os
import math

#将大地坐标（经纬度和高程）转换为地心坐标系（ECEF）下的 XYZ 坐标
def geodetic_to_ecef(lat_deg, lon_deg, h):
    """
    将大地坐标（经纬度和高程）转换为地心坐标系（ECEF）下的 XYZ 坐标。

    参数:
    lat_deg: 纬度（degrees）
    lon_deg: 经度（degrees）
    h: 高程（米）

    返回:
    x, y, z: ECEF 坐标（米）
    """
    # WGS-84 椭球参数
    a = 6378137.0  # 长半轴（米）
    f = 1 / 298.257223563  # 扁率
    e2 = f * (2 - f)  # 第一偏心率平方

    # 角度转弧度
    lat = math.radians(lat_deg)#纬度
    lon = math.radians(lon_deg)#经度

    # 计算法线长度
    N = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)

    # 计算 ECEF 坐标
    x = (N + h) * math.cos(lat) * math.cos(lon)
    y = (N + h) * math.cos(lat) * math.sin(lon)
    z = (N * (1 - e2) + h) * math.sin(lat)

    return x, y, z


class MyTrajectoryDataset(Dataset):
    #初始化一个轨迹数据集，读取指定目录下的 CSV 文件，将经纬度坐标转换为 ECEF 坐标，并将满足长度要求的轨迹数据存储为 PyTorch 张量。
    def __init__(self, root_dir, input_len=90, pred_len=30, normalize=True):
        self.root_dir = root_dir#数据根目录，存放 CSV 文件
        self.input_len = input_len#输入序列长度（默认 60），如历史轨迹长度
        self.pred_len = pred_len#预测序列长度（默认 40），如未来轨迹长度
        self.normalize = normalize#是否归一化数据（默认 True）。
        self.files = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith('.csv')]#得到csv文件的绝对路径

        self.data = []

        # 读取所有轨迹
        for file in self.files:
            df = pd.read_csv(file, sep=r'\s+|,|;', header=None,engine='python')#读取每个 CSV 文件
            # print("df content--1:")
            # print(df)
            df[0], df[1], df[2] = zip(
                *df.apply(lambda row: geodetic_to_ecef(row[1], row[0], row[2]), axis=1))#最后得到世界坐标的x，y，z
            # print("df type:", df.dtype)
            # print("df content:")
            # print(df)
            data = df.values#将DataFrame转换为 NumPy 数组。
            # print("Data type:", data.dtype)
            # print("Data content:")
            # print(data)

            if data.shape[0] >= input_len + pred_len:   
                self.data.append(torch.tensor(data, dtype=torch.float32))#将 NumPy 数组转换为 PyTorch 张量，并指定数据类型为 32 位浮点数。将转换后的张量添加到 self.data 列表中
                #最后这个data就是每一个张量里是一个cvs

    #返回数据集中包含的轨迹样本总数
    def __len__(self):
        return len(self.data)

    #根据给定的索引获取对应的轨迹样本，可选地对数据进行归一化处理，并返回包含输入序列、目标序列（未来轨迹）和标准差的字典。
    def __getitem__(self, idx):
        traj = self.data[idx]#获取索引为 idx 的轨迹数据
        if self.normalize:
            mean = traj.mean(dim=0, keepdim=True)#计算轨迹数据在每列上的均值,dim=0 表示按列计算，keepdim=True 保持维度不变
            std = traj.std(dim=0, keepdim=True) + 1e-6  # 防止除以0
            traj = (traj - mean)/std# 对轨迹数据进行归一化处理：(值 - 均值) / 标准差
            df = pd.DataFrame(traj)# 将归一化后的轨迹数据转换为 Pandas DataFrame
            input_seq = traj[:self.input_len]# 从轨迹数据中提取输入序列，长度为 self.input_len
            future_seq = traj[self.input_len:self.input_len + self.pred_len]# 从轨迹数据中提取未来序列，长度为 self.pred_len
        
        print("Type of input_seq:", type(input_seq))
        print("Data in input_seq:\n", input_seq)
        print("Type of future_seq:", type(future_seq))
        print("Data in future_seq:\n", future_seq)
 
        return {"input_x":input_seq, "target_y":future_seq[:,:3],"std":std}

def get_dataloaders(root_dir, input_len=60, pred_len=40, batch_size=128, normalize=True):
    dataset = MyTrajectoryDataset(root_dir, input_len, pred_len, normalize)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)


    return dataloader
