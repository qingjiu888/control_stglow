import torch
import numpy as np
import argparse
import sys, os
sys.path.append(os.path.realpath('.'))

import logging
from bitrap.utils.logger import Logger
from termcolor import colored
from configs import cfg
from bitrap.modeling import make_model
from my_plane_dataset import obtain_dataloaders,learn_dataloaders
from utils_pred_traj.evaluate import predict_trajectories

class PredictTraj:
    def __init__(self, config_file, gpu="0"):
        """
        初始化预测器
        
        参数:
            config_file: 配置文件路径
            gpu: GPU设备编号
        """
        self.config_file = config_file
        self.gpu = gpu
        # self.data = data
        self.model = None
        self.logger = None
        self._setup()
        
    def _setup(self):
        """内部方法：设置环境、加载模型和配置"""
        # 设置GPU
        os.environ['CUDA_VISIBLE_DEVICES'] = self.gpu
        
        # 加载配置
        cfg.merge_from_file(self.config_file)
        
        # 加载模型
        if os.path.isfile(cfg.CKPT_DIR):
            self.model = torch.load(cfg.CKPT_DIR, map_location=cfg.DEVICE)
            # print(colored(f'Loaded checkpoint: {cfg.CKPT_DIR}', 'blue', 'on_green'))
        else:
            raise FileNotFoundError(colored(f'Checkpoint not found: {cfg.CKPT_DIR}', 'green', 'on_red'))
        
        # 设置日志
        if cfg.USE_WANDB:
            self.logger = Logger("MPED_RNN", cfg, project=cfg.PROJECT, viz_backend="wandb")
        else:
            self.logger = logging.Logger("MPED_RNN")
    
    def predict(self, data,data_path=None):
        if os.path.isfile(cfg.CKPT_DIR):
            model = torch.load(cfg.CKPT_DIR, map_location=cfg.DEVICE)
            print(colored('Loaded checkpoint:{}'.format(cfg.CKPT_DIR), 'blue', 'on_green'))
        else:
            print(colored('The cfg.CKPT_DIR id not a file: {}'.format(cfg.CKPT_DIR), 'green', 'on_red'))

        if cfg.USE_WANDB:
            logger = Logger("MPED_RNN",
                            cfg,
                            project = cfg.PROJECT,
                            viz_backend="wandb"
                            )
        else:
            logger = logging.Logger("MPED_RNN")
        
        # get dataloaders
        predict_dataset_path = r"/home/pc/code/STGlow-UAV/预测"
        predict_dataloader = learn_dataloaders(data=data,input_len=cfg.MODEL.INPUT_LEN, batch_size=cfg.SOLVER.BATCH_SIZE)
        # predict_dataloader = learn_dataloaders(data,input_len=cfg.MODEL.INPUT_LEN, batch_size=cfg.SOLVER.BATCH_SIZE)
        if hasattr(logger, 'run_id'):
            run_id = logger.run_id
        else:
            run_id = 'no_wandb'

        predict_results = predict_trajectories(cfg, 0, model, predict_dataloader, cfg.DEVICE, logger=logger, eval_kde_nll=False, test_mode=False)
        # print('predict_results',predict_results)
        # print("predict type:",type(predict_results))
        # print("predict:",predict_results)
        return predict_results
                        