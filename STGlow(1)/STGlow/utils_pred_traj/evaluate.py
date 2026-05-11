import os
import numpy as np
import torch
import time
from bitrap.engine.evaluate import evaluate_multimodal
from bitrap.engine.utils import plot_EAD_points,plot_FDE_points,print_info_flow, post_process,predict_process,plot_trajectory_comparison_3d,plot_batch_best_predictions_2d,plot_predictions,plot_batch_trajectories_3d,plot_best_prediction_3d,plot_batch_best_predictions_3d

from tqdm import tqdm
from utils_pred_traj.write_loss import log_loss_to_csv

def inference(cfg, epoch, model, dataloader, device, logger=None, eval_kde_nll=False, test_mode=False):
    save_checkpoint_dir = cfg.OUT_DIR
    model.eval()
    all_X_globals = []
    all_y_globals = []
    all_pred_trajs = []
    all_gt_trajs = []
    all_TC = []

    with torch.set_grad_enabled(False):
        total_time = 0.0
        total_scene = 0.0
        for iters, batch in enumerate(tqdm(dataloader), start=1):
            X_global = batch['input_x'].to(device)
            y_global = batch['target_y']
            std = batch['std']

            if cfg.DATASET.NAME in ['nuScenes']:

                input_x = batch['input_x'].to(device)
                first_history_indices = batch['first_history_index'].long()
            else:
                if cfg.DATASET.NAME in ['eth', 'hotel', 'univ', 'zara1', 'zara2']:
                    input_x = batch['input_x'].to(device)
                else:
                    input_x = batch['input_x_st'].to(device)
                adjacency, first_history_indices = None, None
            if cfg.DATASET.NAME == 'nuScenes':
                pred_traj = model.infer(history=input_x,
                                        cur_pos=X_global[:, -1, :cfg.MODEL.DEC_OUTPUT_DIM],
                                        first_history_indices=first_history_indices, K_sample=10)
            else:
                torch.cuda.synchronize()
                start = time.time()
                pred_traj = model.infer(history=input_x, neighbors=None,
                                        neighbors_st=None,
                                        neigh_num=None,
                                        heading=None,
                                        cur_pos=X_global[:, -1, :cfg.MODEL.DEC_OUTPUT_DIM],
                                        first_history_indices=first_history_indices, K_sample=20)
                torch.cuda.synchronize()
                end = time.time()
                batch_time = end - start
                num = input_x.shape[0]
                total_time += batch_time
                total_scene += num
            ret = post_process(cfg, X_global, y_global, pred_traj,std, pred_goal=None, dist_traj=None,
                               dist_goal=None)
            X_global, y_global, pred_goal, pred_traj, dist_traj, dist_goal,TC = ret

            #plot_batch_best_predictions_2d(X_global, y_global, pred_traj, epoch)
            all_X_globals.append(X_global)
            all_y_globals.append(y_global)
            all_pred_trajs.append(pred_traj)
            all_gt_trajs.append(y_global)
            all_TC.append(TC)

        # Evaluate
        inference_time = total_time / (total_scene * cfg.MODEL.PRED_LEN)
        print('inference_time:', inference_time)
        all_X_globals = np.concatenate(all_X_globals,axis=0)
        all_y_globals = np.concatenate(all_y_globals,axis=0)
        all_pred_trajs = np.concatenate(all_pred_trajs, axis=0)
        plot_batch_best_predictions_2d(all_X_globals,all_y_globals,all_pred_trajs,epoch)
        all_gt_trajs = np.concatenate(all_gt_trajs, axis=0)
        all_TC = 99 * np.concatenate(all_TC,axis=0)

        if all_gt_trajs.shape[-1] == 4:
            mode = 'bbox'
        else:
            mode = 'point'
        if len(all_pred_trajs.shape) == 3:
            all_pred_trajs = np.expand_dims(all_pred_trajs, 2)
        eval_results,all_results = evaluate_multimodal(all_pred_trajs, all_gt_trajs, mode=mode, distribution=None,
                                           bbox_type=cfg.DATASET.BBOX_TYPE)
        plot_EAD_points(all_TC,all_results['ADE'])
        plot_FDE_points(all_TC,all_results['FDE'])
        ADE = np.mean(all_results['ADE'])
        FDE = np.mean(all_results['FDE'])
        print("ADE:",ADE)
        print("FDE:",FDE)
        for key, value in eval_results.items():
            info = "Testing prediction {}:{}".format(key, str(np.around(value, decimals=3)))
            if hasattr(logger, 'log_values'):
                logger.info(info)
            else:
                print(info)
                with open(os.path.join(save_checkpoint_dir, 'log_%s.txt' % cfg.DATASET.NAME), 'a+') as f:
                    f.write(info)
                    f.write('\n')

        if hasattr(logger, 'log_values'):
            logger.log_values(eval_results)
        return eval_results
    



def predict_trajectories(cfg, epoch, model, dataloader, device, logger=None, eval_kde_nll=False, test_mode=False):
    save_checkpoint_dir = cfg.OUT_DIR
    model.eval()
    all_pred_trajs = []
    all_X_globals = []
    total_time = 0.0 
    total_scene = 0 


    with torch.set_grad_enabled(False):
        for iters, batch in enumerate(tqdm(dataloader), start=1):
            X_global = batch['input_x'].to(device)
            std = batch['std']
            mean = batch['mean']

            # h=batch['h']
            # w=batch['w']

            if cfg.DATASET.NAME in ['nuScenes']:

                input_x = batch['input_x'].to(device)
                first_history_indices = batch['first_history_index'].long()
            else:
                if cfg.DATASET.NAME in ['eth', 'hotel', 'univ', 'zara1', 'zara2']:
                    input_x = batch['input_x'].to(device)
                else:
                    input_x = batch['input_x_st'].to(device)
                adjacency, first_history_indices = None, None

            if cfg.DATASET.NAME == 'nuScenes':
                pred_traj = model.infer(history=input_x,
                                        cur_pos=X_global[:, -1, :cfg.MODEL.DEC_OUTPUT_DIM],
                                        first_history_indices=first_history_indices, K_sample=10)
            else:
                torch.cuda.synchronize()
                start = time.time()
                pred_traj = model.infer(history=input_x, neighbors=None,
                                        neighbors_st=None,
                                        neigh_num=None,
                                        heading=None,
                                        cur_pos=X_global[:, -1, :cfg.MODEL.DEC_OUTPUT_DIM],
                                        first_history_indices=first_history_indices, K_sample=20)#看情况修改K
                # print('type(pred_traj) :', type(pred_traj))
                # print('pred_traj.shape :', pred_traj.shape)
                # print('pred_traj',pred_traj)
                # if hasattr(pred_traj, 'dtype'):
                #     print('pred_traj.dtype :', pred_traj.dtype)
                # if hasattr(pred_traj, 'device'):
                #     print('pred_traj.device :', pred_traj.device)
                torch.cuda.synchronize()
                end = time.time()
                batch_time = end - start
                num = input_x.shape[0]
                total_time += batch_time
                total_scene += num
            
            # ret = predict_process(cfg, X_global, pred_traj,h,w, pred_goal=None, dist_traj=None,
            #         dist_goal=None)#反归一化处理
            ret = predict_process(cfg, X_global, pred_traj,std,mean, pred_goal=None, dist_traj=None,
                               dist_goal=None)#反归一化处理
            X_global, pred_goal, pred_traj, dist_traj, dist_goal, = ret


            #plot_batch_best_predictions_2d(X_global, y_global, pred_traj, epoch)
            all_X_globals.append(X_global)
            # print('pred_traj.shape :', pred_traj.shape)
            all_pred_trajs.append(pred_traj[:, :, 0, :])
            # print('all_pred_trajs',all_pred_trajs)

        # Evaluate
        inference_time = total_time / (total_scene * cfg.MODEL.PRED_LEN)
        # print('inference_time:', inference_time)
        all_X_globals = np.concatenate(all_X_globals,axis=0)
        all_pred_trajs = np.concatenate(all_pred_trajs, axis=0)
        # print('all_pred_trajs_2',all_pred_trajs)
        # print('all_pred_trajs_2',type(all_pred_trajs))

        #plot_predictions(all_X_globals,all_pred_trajs)

        return all_pred_trajs