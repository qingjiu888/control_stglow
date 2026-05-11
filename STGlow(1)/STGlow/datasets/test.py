

import sys
import pickle
import dill

# 添加模块搜索路径
sys.path.append(".")

# 正常导入模块
# 这行代码能成功，说明你的项目结构是正确的
from datasets.environment.environment import Environment

# --- 请替换成你的 pickle 文件路径 ---
pickle_file_path = '/home/pc/code/STGlow/processed/eth_train.pkl'

try:
    with open(pickle_file_path, 'rb') as f:
        # 使用 fix_imports 来处理 Python 2 和 3 的兼容性问题
        data = dill.load(f)

    print("--- 成功加载 Pickle 文件 (Python 3.8 兼容模式) ---")
    print(f"数据的类型: {type(data)}")
    
    # 检查对象是否有长度，避免报错
    if hasattr(data, '__len__'):
        print(f"数据的长度 (如果是列表或字典): {len(data)}")
    else:
        print("该对象没有长度属性。")
        
    print("\n--- 数据结构概览 ---")

    # 如果是字典，打印它的键
    if isinstance(data, dict):
        print("这是一个字典，包含以下键:")
        for key in data.keys():
            value = data[key]
            print(f"  - '{key}': {type(value)} (长度: {len(value) if hasattr(value, '__len__') else 'N/A'})")

    # 如果是列表，打印第一个元素的类型
    elif isinstance(data, list):
        print("这是一个列表。")
        if data:
            print(f"第一个元素的类型是: {type(data[0])}")
        else:
            print("列表是空的。")
    
    # 其他类型
    else:
        print("数据是一个单独的对象。")
        # 你可以尝试打印它的属性
        # print(dir(data))

except FileNotFoundError:
    print(f"错误：文件 '{pickle_file_path}' 没有找到。")
except Exception as e:
    print(f"加载 pickle 文件时出错: {e}")
