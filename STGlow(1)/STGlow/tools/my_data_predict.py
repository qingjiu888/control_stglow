"""
轨迹预测核心模块
功能：加载模型并提供预测接口
"""

import os
import sys
import torch
import logging
import argparse
from termcolor import colored

# 添加项目根目录到路径
sys.path.append(os.path.realpath('.'))

from datasets import make_dataloader
from bitrap.engine import build_engine
from bitrap.utils.logger import Logger
from configs import cfg

# =========================
# 全局预测器类
# =========================
class TrajectoryPredictor:
    def __init__(self, config_file="../configs/stglow_ETH.yml", gpu='0'):
        """
        初始化时加载配置和模型
        """
        self.cfg = None
        self.model = None
        self.logger = None
        self.inference_func = None
        
        # 加载配置
        self._load_config(config_file, gpu)
        
        # 加载模型
        self._load_model()
        
        print(colored("[Predictor] 模型加载完成，准备就绪", 'green', 'on_blue'))
    
    def _load_config(self, config_file, gpu):
        """加载配置文件"""
        parser = argparse.ArgumentParser(description="Trajectory Prediction Config")
        parser.add_argument('--gpu', default=gpu, type=str, help="GPU id to use")
        parser.add_argument(
            "--config_file",
            default=config_file,
            metavar="FILE",
            help="path to config file",
            type=str,
        )
        parser.add_argument(
            "opts",
            help="Modify config options using the command-line",
            default=None,
            nargs=argparse.REMAINDER,
        )
        # 注意：这里需要处理可能传入的参数
        args, unknown = parser.parse_known_args()
        
        # 加载配置
        self.cfg = cfg.clone()
        self.cfg.merge_from_file(args.config_file)
        self.cfg.merge_from_list(args.opts)
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
        
        # 设置设备
        self.cfg.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(colored(f"Using device: {self.cfg.DEVICE}", 'yellow'))
    
    def _load_model(self):
        """加载模型和必要的组件"""
        # 1. 加载模型
        if os.path.isfile(self.cfg.CKPT_DIR):
            checkpoint = torch.load(self.cfg.CKPT_DIR, map_location=self.cfg.DEVICE)
            if isinstance(checkpoint, dict) and 'model' in checkpoint:
                self.model = checkpoint['model']
            else:
                self.model = checkpoint
            print(colored(f'Loaded checkpoint: {self.cfg.CKPT_DIR}', 'blue', 'on_green'))
        else:
            raise FileNotFoundError(colored(f'Checkpoint not found: {self.cfg.CKPT_DIR}', 'green', 'on_red'))

        # 2. 初始化日志
        if self.cfg.USE_WANDB:
            self.logger = Logger("MPED_RNN", self.cfg, project=self.cfg.PROJECT, viz_backend="wandb")
        else:
            self.logger = logging.Logger("MPED_RNN")

        # 3. 构建引擎（获取inference函数）
        do_train, do_val, self.inference_func = build_engine(self.cfg)
    
    def predict(self, raw_data, mode='predict'):
        """
        对输入的raw_data进行预测
        :param raw_data: 原始数据格式
        :param mode: 'predict' 或 'test'
        :return: 预测结果
        """
        if self.model is None:
            raise RuntimeError("Model not loaded!")
        
        # 用raw_data创建数据加载器
        test_dataloader = make_dataloader(self.cfg, 'infer', raw_data=raw_data, mode=mode)
        print("mode", mode) 

        # 执行预测
        eval_results = self.inference_func(
            cfg=self.cfg,
            epoch=0,
            model=self.model,
            dataloader=test_dataloader,
            device=self.cfg.DEVICE,
            logger=self.logger,
            eval_kde_nll=False,
            test_mode=False
        )

        return eval_results

    def predict_batch(self, raw_data_list, mode='predict'):
        """
        批量预测多个数据
        :param raw_data_list: 多个raw_data的列表
        :return: 预测结果列表
        """
        results = []
        for raw_data in raw_data_list:
            result = self.predict(raw_data, mode)
            results.append(result)
        return results


# =========================
# 便捷函数（向后兼容）
# =========================
_predictor_instance = None

def get_predictor(config_file="../configs/stglow_ETH.yml", gpu='0'):
    """获取全局预测器实例（单例）"""
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = TrajectoryPredictor(config_file, gpu)
    return _predictor_instance

def run_prediction_with_raw_data(raw_data, mode='predict'):
    """
    兼容原接口：直接传入raw_data进行预测
    （每次调用都会重新加载模型，不推荐频繁使用）
    """
    predictor = get_predictor()  # 使用单例，避免重复加载
    return predictor.predict(raw_data, mode)