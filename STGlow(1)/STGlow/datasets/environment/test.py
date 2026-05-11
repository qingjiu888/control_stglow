import sys
import pickle

# 添加模块搜索路径
sys.path.append(".")

# 正常导入模块
from datasets.environment.environment import Environment

# 读取 pickle 文件
with open("/home/pc/code/STGlow/processed/eth_test.pkl", "rb") as f:
    data = pickle.load(f)

print(type(data))
print(data)
