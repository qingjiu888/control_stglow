import os
import sys
from termcolor import colored
sys.path.append(os.path.realpath('.'))
import numpy as np
import torch
import math
from torch import nn, optim
from bitrap.utils.cawb import CosineAnnealingWarmbootingLR
sys.path.append('/home/pc/code/STGlow-UAV/STGlow(1)/STGlow')
from datasets import make_dataloader

from bitrap.modeling import make_model

from bitrap.engine import build_engine
from bitrap.utils.logger import Logger
import logging

import argparse
from configs import cfg

#创建并返回一个优化器
def build_optimizer(cfg, model):
    all_params = model.parameters()# 获取模型的所有参数
    optimizer = optim.Adam(all_params, lr=cfg.SOLVER.LR, weight_decay=1e-6)#创建一个 Adam 优化器
    return optimizer

def main():
    #参数解析与配置加载
    parser = argparse.ArgumentParser(description="PyTorch Object Detection Training")#创建一个命令行参数解析器
    parser.add_argument('--gpu', default='0', type=str)#添加具体的参数选项
    parser.add_argument(
        "--config_file",
        default="../configs/stglow_ETH.yml",
        metavar="FILE",
        help="path to config file",
        type=str,
    )
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,#捕获所有剩余的命令行参数
    )
    args = parser.parse_args()#解析命令行输入的参数

    cfg.merge_from_file('/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/configs/stglow_ETH.yml')#从配置文件YAMLz中加载默认配置到 cfg 对象
    cfg.merge_from_list(args.opts)#用命令行参数覆盖配置文件中的值（如果命令行中给了参数，就不用yaml中设定的那个值，用命令中的值）
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    cfg.DEVICE = "cuda:{}".format(args.gpu)#在配置对象中记录当前使用的设备
    cfg.MODEL.DEVICE = "cuda:{}".format(args.gpu)#同上，但专门用于模型相关的设备配置

    # build model, optimizer and scheduler
    model = make_model(cfg)
    model = model.to(cfg.DEVICE)
    if os.path.isfile(cfg.FT_DIR):
        model = torch.load(cfg.FT_DIR, map_location=cfg.DEVICE)
        print(colored('Loaded checkpoint:{}'.format(cfg.FT_DIR), 'blue', 'on_green'))
    optimizer = build_optimizer(cfg, model)
    print('optimizer built!')

    if cfg.USE_WANDB:
        logger = Logger("FOL",
                        cfg,
                        project = cfg.PROJECT,
                        viz_backend="wandb"
                        )
    else:
        logger = logging.Logger("FOL")
        

    # get dataloaders
    train_dataloader = make_dataloader(cfg, 'train')
    test_dataloader = make_dataloader(cfg, 'test')
    print('Dataloader built!')
    # get train_val_test engines
    do_train, do_val, inference = build_engine(cfg)# 获取训练、验证、推理函数
    print('Training engine built!')
    if hasattr(logger, 'run_id'):
        run_id = logger.run_id
    else:
        run_id = 'no_wandb'

    save_checkpoint_dir = os.path.join(cfg.OUT_DIR, run_id)
    if not os.path.exists(save_checkpoint_dir):
        os.makedirs(save_checkpoint_dir)
    if cfg.SOLVER.scheduler == 'exp':
        # exponential schedule
        lr_scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.SOLVER.GAMMA)
    elif cfg.SOLVER.scheduler == 'plateau':
        # Plateau scheduler
        lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.2, patience=5,
                                                            min_lr=1e-07, verbose=1)
    elif cfg.SOLVER.scheduler == 'cosine':
        lf = lambda x, y=cfg.SOLVER.MAX_EPOCH: (((1 + math.cos(x * math.pi / y)) / 2) ** 1.0) * 0.8 + 0.2
        cawb_steps = [5, 15, 35, 75, 155, 315]
        lr_scheduler = CosineAnnealingWarmbootingLR(optimizer, epochs=cfg.SOLVER.MAX_EPOCH, steps=cawb_steps,
                                                    step_scale=0.8,
                                                    lf=lf, batchs=len(train_dataloader))
    else:
        lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[25, 40], gamma=0.2)
                                                        
    print('Schedulers built!')
    best_score = 999
    for epoch in range(cfg.SOLVER.MAX_EPOCH):
        logger.info("Epoch:{}".format(epoch))
        # 训练一个 epoch
        do_train(cfg, epoch, model, optimizer, train_dataloader, cfg.DEVICE, logger=logger, lr_scheduler=lr_scheduler)
        if (epoch+1) % 1 == 0:
             # 每轮评估一次
            result = inference(cfg, epoch, model, test_dataloader, cfg.DEVICE, logger=logger, eval_kde_nll=False)
            score = result['ADE'] + result['FDE']
            print(f"[Epoch {epoch}] ADE: {result['ADE']:.4f}, FDE: {result['FDE']:.4f}")
            with open(os.path.join(save_checkpoint_dir, f'log_ade_fde{cfg.DATASET.NAME}.txt'), 'a+') as f:
                f.write(f"Epoch {epoch} | ADE: {result['ADE']:.4f}, FDE: {result['FDE']:.4f}\n")

            # print("epoch:",epoch)
              # 保存最佳模型
            if score < best_score:
                with open(os.path.join(save_checkpoint_dir, 'log_%s.txt' % cfg.DATASET.NAME), 'a+') as f:
                    f.write('best epoch: %d' % epoch)
                    f.write('\n')
                best_score = score
        torch.save(model, os.path.join(save_checkpoint_dir, 'Epoch_{}.pth'.format(str(epoch).zfill(3))))
        
if __name__ == '__main__':
    main()



