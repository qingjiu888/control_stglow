import os
import pandas as pd

import os
import pandas as pd

def split_and_filter_csv_files(folder_path, des_path,lines_per_file=100):
    for filename in os.listdir(folder_path):
        if filename.endswith(".csv"):
            file_path = os.path.join(folder_path, filename)

            # 读取 CSV 文件
            df = pd.read_csv(file_path)

            # 过滤：原始第一列值为 2 的行
            df = df[df.iloc[:, 0] != 2]

            # 过滤：原始第八列值为 0 的行（确保有8列）
            if df.shape[1] >= 8:
                df = df[df.iloc[:, 7] != 0]
            else:
                print(f"文件 {filename} 没有第八列，跳过处理。")
                continue

            # 拆分为每100行一份（只保留整块）
            total_parts = len(df) // lines_per_file
            base_name = os.path.splitext(filename)[0]

            for i in range(total_parts):
                start_row = i * lines_per_file
                end_row = start_row + lines_per_file
                df_part = df[start_row:end_row]

                # 再次删除当前第一列（即原始第二列）
                df_part = df_part.iloc[:, 1:]

                new_filename = f"{base_name}_part{i+1}.csv"
                new_filepath = os.path.join(des_path, new_filename)

                df_part.to_csv(new_filepath, index=False, header=False)
                print(f"保存子文件：{new_filepath}")



src_path = r"/home/pc/code/STGlow-UAV/轨迹预测验证集(1)/轨迹预测验证集/原始数据"
des_path = r"/home/pc/code/STGlow-UAV/轨迹预测验证集(1)/轨迹预测验证集/processed"
split_and_filter_csv_files(src_path,des_path)


