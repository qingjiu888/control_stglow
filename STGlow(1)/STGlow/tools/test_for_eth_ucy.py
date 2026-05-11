import os
import sys
sys.path.append(os.path.realpath('.'))
import torch
from datasets import make_dataloader
from bitrap.engine import build_engine

from bitrap.utils.logger import Logger
import logging

import argparse
from configs import cfg
from termcolor import colored
# from my_plane_dataset import get_dataloaders
# from utils_pred_traj.evaluate import inference
def main(cfg):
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
    test_dataloader = make_dataloader(cfg, 'test')
    do_train, do_val, inference = build_engine(cfg)
    # val_dataset_path = r"/home/pc/code/STGlow-UAV/轨迹预测验证集(1)/test_converted_filtered_withz_12030_0.1"
    # test_dataloader = get_dataloaders(val_dataset_path)
    if hasattr(logger, 'run_id'):
        run_id = logger.run_id
    else:
        run_id = 'no_wandb'

    eval_results = inference(cfg, 0, model, test_dataloader, cfg.DEVICE, logger=logger, eval_kde_nll=False, test_mode=False)
    # print("eval_results:",eval_results)
    # print("eval_results_type:",type(eval_results))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch Object Detection Training")
    parser.add_argument('--gpu', default='0', type=str)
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
        nargs=argparse.REMAINDER,
    )
    args = parser.parse_args()
    
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    main(cfg)



