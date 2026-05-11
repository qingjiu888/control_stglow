from tools.predict_traj import PredictTraj
import pandas as pd

def main():
    df = pd.read_csv('/home/pc/code/STGlow-UAV/预测/001_obj31_cat4_traj0_len158.csv', sep=r'\s+|,|;', header=None,engine='python')#读取每个 CSV 文件
    data = df.values#将DataFrame转换为 NumPy 数组。
    predictor = PredictTraj(config_file="/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/configs/stglow_ETH.yml", gpu="0")
    traj=predictor.predict(data)
    print('traj:',traj)

if __name__ == '__main__':
    main() 