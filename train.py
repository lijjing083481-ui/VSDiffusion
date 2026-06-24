import torch
import data as Data
import model as Model
import argparse
import logging
import core.logger as Logger
import core.metrics as Metrics
from core.wandb_logger import WandbLogger
from torch.utils.tensorboard import SummaryWriter
import os
import numpy as np
import wandb
import utils
import random
from model.sr3_modules import transformer
import torch.nn as nn
import PIL
from PIL import Image
if not hasattr(Image, "ANTIALIAS"):
    try:
        Image.ANTIALIAS = Image.Resampling.LANCZOS
    except AttributeError:
        pass
import cv2  

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def mask_tensor_to_img(mask_tensor, out_type=np.uint8):

    mask_tensor = mask_tensor.detach().squeeze().float().cpu()

    if mask_tensor.min() < 0 or mask_tensor.max() > 1:
        mask_tensor = torch.sigmoid(mask_tensor)

    mask_tensor = torch.clamp(mask_tensor, 0, 1)

    if mask_tensor.dim() == 4:
        mask_np = mask_tensor[0].numpy()
    elif mask_tensor.dim() == 3:
        mask_np = mask_tensor[0].numpy() if mask_tensor.size(0) == 1 else mask_tensor.numpy()
    else:
        mask_np = mask_tensor.numpy()

    min_val, max_val = mask_np.min(), mask_np.max()
    print(f"Mask value range before stretching: {min_val:.4f} to {max_val:.4f}")

    if max_val - min_val < 0.5:  
        print("Applying contrast stretching to mask")
        mask_np = (mask_np - min_val) / (max_val - min_val + 1e-8)

    mask_np = mask_np * 255
    mask_np = np.clip(mask_np, 0, 255).astype(out_type)
    
    print(f"Mask value range after processing: {mask_np.min()} to {mask_np.max()}")
    
    return mask_np

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/shadow.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['train', 'val'],
                        help='Run either train(training) or val(generation)', default='train')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-enable_wandb', action='store_true')
    parser.add_argument('-log_wandb_ckpt', action='store_true')
    parser.add_argument('-log_eval', action='store_true')

    # parse configs
    args = parser.parse_args()
    opt = Logger.parse(args)
    # Convert to NoneDict, which return None for missing key.
    opt = Logger.dict_to_nonedict(opt)

    # logging
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    Logger.setup_logger('val', opt['path']['log'], 'val', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt['path']['tb_logger'])

    # Initialize WandbLogger
    if opt['enable_wandb']:
        wandb_logger = WandbLogger(opt)
        wandb.define_metric('validation/val_step')
        wandb.define_metric('epoch')
        wandb.define_metric("validation/*", step_metric="val_step")
        val_step = 0
    else:
        wandb_logger = None

    # ######### Set Seeds ###########
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

    # dataset
    for phase, dataset_opt in opt['datasets'].items():
        print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
        print(phase)
        print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
        if phase == 'train' and args.phase != 'val':
            train_set = Data.create_dataset(dataset_opt, phase)
            train_loader = Data.create_dataloader(
                train_set, dataset_opt, phase)
        elif phase == 'val':
            val_set = Data.create_dataset(dataset_opt, phase)
            val_loader = Data.create_dataloader(
                val_set, dataset_opt, phase)
    logger.info('Initial Dataset Finished')

    # model
    diffusion = Model.create_model(opt)
    logger.info('Initial Model Finished')


    # Train
    current_step = diffusion.begin_step
    current_epoch = diffusion.begin_epoch
    n_iter = opt['train']['n_iter']

    if opt['path']['resume_state']:
        logger.info('Resuming training from epoch: {}, iter: {}.'.format(
            current_epoch, current_step))

    diffusion.set_new_noise_schedule(
        opt['model']['beta_schedule'][opt['phase']], schedule_phase=opt['phase'])

    if opt['phase'] == 'train':
        best_rmse = float('inf')
        best_ssim = 0.0
        best_psnr = 0.0  # 
        best_epoch = 0
        best_step = 0

        best_model_dir = os.path.join(opt['path']['checkpoint'], 'best_models')
        os.makedirs(best_model_dir, exist_ok=True)

        while current_step < n_iter:
            current_epoch += 1
            for _, train_data in enumerate(train_loader):
                current_step += 1
                if current_step > n_iter:
                    break
                
                diffusion.feed_data(train_data)
                diffusion.optimize_parameters()
                
                # log
                if current_step % opt['train']['print_freq'] == 0:
                    logs = diffusion.get_current_log()
                    message = '<epoch:{:3d}, iter:{:8,d}> '.format(
                        current_epoch, current_step)
                    for k, v in logs.items():
                        message += '{:s}: {:.4e} '.format(k, v)
                        tb_logger.add_scalar(k, v, current_step)
                    logger.info(message)

                    if wandb_logger:
                        wandb_logger.log_metrics(logs)

                # validation 
                if current_step % opt['train']['val_freq'] == 0:
                    avg_psnr = 0.0
                    avg_ssim = 0.0
                    avg_rmse = 0.0
                    idx = 0
                    result_path = '{}/{}'.format(opt['path']['results'], current_epoch)
                    os.makedirs(result_path, exist_ok=True)

                    diffusion.set_new_noise_schedule(
                        opt['model']['beta_schedule']['val'], schedule_phase='val')
                    
                    for _, val_data in enumerate(val_loader):
                        idx += 1
                        diffusion.feed_data(val_data)
                        diffusion.test(continous=False)
                        visuals = diffusion.get_current_visuals()

                        sr_img = Metrics.tensor2img(visuals['SR'])
                        hr_img = Metrics.tensor2img(visuals['HR'])
                        lr_img = Metrics.tensor2img(visuals['LR'])
                        fake_img = Metrics.tensor2img(visuals['INF'], min_max=(0, 1))

                        # save images
                        Metrics.save_img(hr_img, '{}/{}_{}_hr.png'.format(result_path, current_step, idx))
                        Metrics.save_img(sr_img, '{}/{}_{}_sr.png'.format(result_path, current_step, idx))
                        Metrics.save_img(lr_img, '{}/{}_{}_lr.png'.format(result_path, current_step, idx))
                        Metrics.save_img(fake_img, '{}/{}_{}_inf.png'.format(result_path, current_step, idx))
                        
                        tb_logger.add_image(
                            'Iter_{}'.format(current_step),
                            np.transpose(np.concatenate((sr_img, hr_img), axis=1), [2, 0, 1]),
                            idx
                        )
                        
                        avg_psnr += Metrics.calculate_psnr(sr_img, hr_img)
                        avg_ssim += Metrics.calculate_ssim(sr_img, hr_img)
                        avg_rmse += Metrics.calculate_rmse(sr_img, hr_img)

                        if wandb_logger:
                            wandb_logger.log_image(
                                f'validation_{idx}',
                                np.concatenate((sr_img, hr_img), axis=1)
                            )

                    avg_psnr = avg_psnr / idx
                    avg_ssim = avg_ssim / idx
                    avg_rmse = avg_rmse / idx

                    diffusion.set_new_noise_schedule(
                        opt['model']['beta_schedule']['train'], schedule_phase='train')
                    
                    # record
                    logger.info('# Validation # PSNR: {:.4e}'.format(avg_psnr))
                    logger.info('# Validation # SSIM: {:.4e}'.format(avg_ssim))
                    logger.info('# Validation # RMSE: {:.4e}'.format(avg_rmse))
                    
                    logger_val = logging.getLogger('val')
                    logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e} ssim: {:.4e} rmse: {:.4e}'.format(
                        current_epoch, current_step, avg_psnr, avg_ssim, avg_rmse))
                    
                    # tensorboard logger
                    tb_logger.add_scalar('psnr', avg_psnr, current_step)
                    tb_logger.add_scalar('ssim', avg_ssim, current_step)
                    tb_logger.add_scalar('rmse', avg_rmse, current_step)
                    
                    if wandb_logger:
                        wandb_logger.log_metrics({
                            'validation/val_psnr': avg_psnr,
                            'validation/val_ssim': avg_ssim,
                            'validation/val_rmse': avg_rmse,
                            'validation/val_step': val_step
                        })
                        val_step += 1

                    # ========== Added: save the best model based on RMSE and SSIM ==========
                    # Strategy 1: primarily use RMSE, with SSIM as an auxiliary criterion
                    should_save_best = False
                    
                    # Save directly if RMSE improves significantly
                    if avg_rmse < best_rmse - 0.001:  # RMSE improvement greater than 0.001
                        should_save_best = True
                        improvement_reason = "RMSE显著改善"
                    
                    # Also save if RMSE is similar but SSIM is better
                    elif abs(avg_rmse - best_rmse) <= 0.001 and avg_ssim > best_ssim:
                        should_save_best = True
                        improvement_reason = "RMSE相近但SSIM更好"


                    if should_save_best:
                        best_rmse = avg_rmse
                        best_ssim = avg_ssim
                        best_psnr = avg_psnr
                        best_epoch = current_epoch
                        best_step = current_step

                        best_gen_path = os.path.join(best_model_dir, 'best_gen.pth')
                        best_opt_path = os.path.join(best_model_dir, 'best_opt.pth')

                        network = diffusion.netG
                        if isinstance(diffusion.netG, nn.DataParallel):
                            network = network.module
                        state_dict = network.state_dict()
                        for key, param in state_dict.items():
                            state_dict[key] = param.cpu()
                        torch.save(state_dict, best_gen_path)

                        opt_state = {
                            'epoch': current_epoch,
                            'iter': current_step,
                            'scheduler': None,
                            'optimizer': diffusion.optG.state_dict(),
                            'ema_helper': diffusion.ema_helper.state_dict(),
                            'best_psnr': best_psnr,
                            'best_ssim': best_ssim,
                            'best_rmse': best_rmse
                        }
                        torch.save(opt_state, best_opt_path)
                        
                        logger.info('🎉 New best model saved! {}'.format(improvement_reason))
                        logger.info('📊 RMSE: {:.4f} (改善), SSIM: {:.4f}, PSNR: {:.4f}'.format(
                            best_rmse, best_ssim, best_psnr))
                        logger.info('💾 Best model saved to: {}'.format(best_gen_path))

                if current_step % opt['train']['save_checkpoint_freq'] == 0:
                    logger.info('Saving models and training states.')
                    diffusion.save_network(current_epoch, current_step)

                    if wandb_logger and opt['log_wandb_ckpt']:
                        wandb_logger.log_checkpoint(current_epoch, current_step)

            if wandb_logger:
                wandb_logger.log_metrics({'epoch': current_epoch-1})

        logger.info('🎯 Training completed! Best model (基于RMSE和SSIM):')
        logger.info('   - Epoch: {}, Step: {}'.format(best_epoch, best_step))
        logger.info('   - RMSE: {:.4f}, SSIM: {:.4f}, PSNR: {:.4f}'.format(
            best_rmse, best_ssim, best_psnr))

        summary_path = os.path.join(opt['path']['checkpoint'], 'training_summary.txt')
        with open(summary_path, 'w') as f:
            f.write('Training Summary (基于RMSE和SSIM)\n')
            f.write('==================================\n')
            f.write('Best Epoch: {}\n'.format(best_epoch))
            f.write('Best Step: {}\n'.format(best_step))
            f.write('Best RMSE: {:.4f}\n'.format(best_rmse))
            f.write('Best SSIM: {:.4f}\n'.format(best_ssim))
            f.write('Best PSNR: {:.4f}\n'.format(best_psnr))
    
    else:
        logger.info('Begin Model Evaluation.')
        avg_psnr = 0.0
        avg_ssim = 0.0
        idx = 0
        result_path = '{}'.format(opt['path']['results'])
        os.makedirs(result_path, exist_ok=True)
        for _, val_data in enumerate(val_loader):
            idx += 1
            diffusion.feed_data(val_data)
            diffusion.test(continous=True)
            visuals = diffusion.get_current_visuals()

            print("Visuals keys:", list(visuals.keys()))

            if 'MASK' in visuals:
                print("Mask shape:", visuals['MASK'].shape)
                print("Mask min/max:", visuals['MASK'].min().item(), visuals['MASK'].max().item())
            else:
                print("No 'MASK' key in visuals")
                visuals['MASK'] = torch.zeros_like(visuals['SR'][:, :1, :, :])
            
            hr_img = Metrics.tensor2img(visuals['HR'])  
            lr_img = Metrics.tensor2img(visuals['LR'])  
            fake_img = Metrics.tensor2img(visuals['INF'])  

            if 'MASK' in visuals:
                mask_tensor = visuals['MASK']
                if mask_tensor.dim() == 4 and mask_tensor.size(1) > 1:
                    mask_tensor = mask_tensor[:, 0:1, :, :]

                mask_tensor = torch.sigmoid(mask_tensor)

                mask_pred = mask_tensor_to_img(mask_tensor)
            else:
                mask_pred = np.zeros((hr_img.shape[0], hr_img.shape[1], 1), dtype=np.uint8)
                print("Warning: No mask prediction found")

            sr_img_mode = 'grid'
            if sr_img_mode == 'single':
                # single img series
                sr_img = visuals['SR']  
                sample_num = sr_img.shape[0]
                for iter in range(0, sample_num):
                    Metrics.save_img(
                        Metrics.tensor2img(sr_img[iter]), '{}/{}_{}_sr_{}.png'.format(result_path, current_step, idx, iter))
            else:
                # grid img
                sr_img = Metrics.tensor2img(visuals['SR'])  
                Metrics.save_img(
                    sr_img, '{}/{}_{}_sr_process.png'.format(result_path, current_step, idx))
                Metrics.save_img(
                    Metrics.tensor2img(visuals['SR'][-1]), '{}/{}_{}_sr.png'.format(result_path, current_step, idx))

            # save mask prediction
            mask_filename = '{}/{}_{}_mask.png'.format(result_path, current_step, idx)
            cv2.imwrite(mask_filename, mask_pred)
            print("Saved mask to:", mask_filename)
            
            # save other images
            Metrics.save_img(
                hr_img, '{}/{}_{}_hr.png'.format(result_path, current_step, idx))
            Metrics.save_img(
                lr_img, '{}/{}_{}_lr.png'.format(result_path, current_step, idx))
            Metrics.save_img(
                fake_img, '{}/{}_{}_inf.png'.format(result_path, current_step, idx))

            # generation
            res = Metrics.tensor2img(visuals['SR'][-1])
            avg_channel = np.mean(res, axis=(0, 1))
            avg_channel_gt = np.mean(hr_img, axis=(0, 1))
            # res = res * avg_channel_gt / avg_channel
            eval_psnr = Metrics.calculate_psnr(res, hr_img)
            eval_ssim = Metrics.calculate_ssim(res, hr_img)

            avg_psnr += eval_psnr
            avg_ssim += eval_ssim
            print(f"ID: {idx}; PSNR: {eval_psnr}; SSIM: {eval_ssim}")

            if wandb_logger and opt['log_eval']:
                wandb_logger.log_eval_data(fake_img, Metrics.tensor2img(visuals['SR'][-1]), hr_img, eval_psnr, eval_ssim)
