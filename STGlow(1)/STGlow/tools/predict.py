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
from my_plane_dataset import obtain_dataloaders  
from utils_pred_traj.evaluate import predict_trajectories

def main():
    parser = argparse.ArgumentParser(description="PyTorch Object Detection Training")
    parser.add_argument('--gpu', default='0', type=str)
    parser.add_argument(
        "--config_file",
        default="/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/configs/stglow_ETH.yml",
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
    predict_dataloader = obtain_dataloaders(root_dir=predict_dataset_path,input_len=cfg.MODEL.INPUT_LEN, batch_size=cfg.SOLVER.BATCH_SIZE)
    if hasattr(logger, 'run_id'):
        run_id = logger.run_id
    else:
        run_id = 'no_wandb'

    predict_results = predict_trajectories(cfg, 0, model, predict_dataloader, cfg.DEVICE, logger=logger, eval_kde_nll=False, test_mode=False)
    print('predict_results',predict_results)
    # print("predict type:",type(predict_results))
    # print("predict:",predict_results)
    


if __name__ == '__main__':
    main()