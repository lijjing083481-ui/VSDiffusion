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
import PIL
from PIL import Image
if not hasattr(Image, "ANTIALIAS"):
    try:
        Image.ANTIALIAS = Image.Resampling.LANCZOS
    except AttributeError:
        pass
import cv2  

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
    # -print(f"Mask value range before stretching: {min_val:.4f} to {max_val:.4f}")

    if max_val - min_val < 0.5:  
        mask_np = (mask_np - min_val) / (max_val - min_val + 1e-8)
    
    # [0,255]
    mask_np = mask_np * 255
    mask_np = np.clip(mask_np, 0, 255).astype(out_type)
    
    #- print(f"Mask value range after processing: {mask_np.min()} to {mask_np.max()}")
    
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
        while current_step < n_iter:
            current_epoch += 1
            for _, train_data in enumerate(train_loader):
                current_step += 1
                if current_step > n_iter:
                    break
                # if current_epoch > 5:
                #     target, input_, mask = utils.MixUp_AUG().aug(train_data['HR'].cuda(), train_data['SR'].cuda(), train_data['mask'].cuda())
                #     train_data['HR'] = target
                #     train_data['SR'] = input_
                #     train_data['mask'] = mask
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
                    idx = 0
                    result_path = '{}/{}'.format(opt['path']
                                                 ['results'], current_epoch)
                    os.makedirs(result_path, exist_ok=True)

                    diffusion.set_new_noise_schedule(
                        opt['model']['beta_schedule']['val'], schedule_phase='val')
                    
                    for _,  val_data in enumerate(val_loader):
                        idx += 1
                        diffusion.feed_data(val_data)
                        diffusion.test(continous=False)
                        visuals = diffusion.get_current_visuals()

                        sr_img = Metrics.tensor2img(visuals['SR'])  
                        hr_img = Metrics.tensor2img(visuals['HR'])  
                        lr_img = Metrics.tensor2img(visuals['LR'])  
                        fake_img = Metrics.tensor2img(visuals['INF'], min_max=(0, 1))  

                        # generation
                        Metrics.save_img(
                            hr_img, '{}/{}_{}_hr.png'.format(result_path, current_step, idx))  # GT
                        Metrics.save_img(
                            sr_img, '{}/{}_{}_sr.png'.format(result_path, current_step, idx))  # Diffusion prediction
                        Metrics.save_img(   
                            lr_img, '{}/{}_{}_lr.png'.format(result_path, current_step, idx))  # input
                        Metrics.save_img(
                            fake_img, '{}/{}_{}_inf.png'.format(result_path, current_step, idx))
                        tb_logger.add_image(
                            'Iter_{}'.format(current_step),
                            np.transpose(np.concatenate(
                                (sr_img, hr_img), axis=1), [2, 0, 1]),
                            idx)
                        avg_psnr += Metrics.calculate_psnr(
                            sr_img, hr_img)
                        avg_ssim += Metrics.calculate_ssim(sr_img, hr_img)

                        if wandb_logger:
                            wandb_logger.log_image(
                                f'validation_{idx}',
                                np.concatenate((sr_img, hr_img), axis=1)
                            )

                    avg_psnr = avg_psnr / idx
                    avg_ssim = avg_ssim / idx
                    diffusion.set_new_noise_schedule(
                        opt['model']['beta_schedule']['train'], schedule_phase='train')
                    # log
                    logger.info('# Validation # PSNR: {:.4e}'.format(avg_psnr))
                    logger.info('# Validation # SSIM: {:.4e}'.format(avg_ssim))
                    logger_val = logging.getLogger('val')  # validation logger
                    logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e} ssim: {:.4e}'.format(
                        current_epoch, current_step, avg_psnr, avg_ssim))
                    # tensorboard logger
                    tb_logger.add_scalar('psnr', avg_psnr, current_step)
                    tb_logger.add_scalar('ssim', avg_ssim, current_step)
                    if wandb_logger:
                        wandb_logger.log_metrics({
                            'validation/val_psnr': avg_psnr,
                            'validation/val_ssim': avg_ssim,
                            'validation/val_step': val_step
                        })
                        val_step += 1

                if current_step % opt['train']['save_checkpoint_freq'] == 0:
                    logger.info('Saving models and training states.')
                    diffusion.save_network(current_epoch, current_step)

                    if wandb_logger and opt['log_wandb_ckpt']:
                        wandb_logger.log_checkpoint(current_epoch, current_step)

            if wandb_logger:
                wandb_logger.log_metrics({'epoch': current_epoch-1})

        # save model
        logger.info('End of training.')
    
    else:
        logger.info('Begin Model Evaluation.')
        avg_psnr = 0.0
        avg_ssim = 0.0
        idx = 0
        result_path = '{}'.format(opt['path']['results'])
        os.makedirs(result_path, exist_ok=True)

        # Create subdirectories (only the ones you wanted)
        subdirs = {
            'gen_result': os.path.join(result_path, 'gen_result'),
            'gen_mask': os.path.join(result_path, 'gen_mask'),
            'gt_shadow_img': os.path.join(result_path, 'gt_shadow_img'),
            'gt_shadowfree_img': os.path.join(result_path, 'gt_shadowfree_img'),  # will store LR (input)
        }
        for d in subdirs.values():
            os.makedirs(d, exist_ok=True)

        N = 5  

        for _, val_data in enumerate(val_loader):
            idx += 1

            if 'img_name' not in val_data:
                raise RuntimeError("Dataset must return 'img_name' in __getitem__(). Current keys: {}".format(list(val_data.keys())))

            raw_imgname = val_data['img_name']
            if isinstance(raw_imgname, (list, tuple)):
                imgname0 = raw_imgname[0]
            else:
                imgname0 = raw_imgname
            if isinstance(imgname0, bytes):
                try:
                    imgname0 = imgname0.decode()
                except:
                    imgname0 = imgname0.decode(errors='ignore')
            if isinstance(imgname0, torch.Tensor):
                try:
                    imgname0 = imgname0.item() if imgname0.numel() == 1 else str(imgname0.cpu().numpy())
                except:
                    imgname0 = str(imgname0)
            imgname0 = str(imgname0)
            img_basename = os.path.basename(imgname0)
            pic_name, extension = os.path.splitext(img_basename)
            if extension == '':
                extension = '.png'

            val_data_rep = {}
            meta = {}
            for k, v in val_data.items():
                if isinstance(v, torch.Tensor):
                    val_data_rep[k] = v.repeat(N, *[1] * (v.dim() - 1))
                elif isinstance(v, (list, tuple)):
                    meta[k] = list(v) * N
                else:
                    try:
                        meta[k] = [v] * N
                    except Exception:
                        meta[k] = v

            # prepare data_for_model = only tensors (feed_data will move to device)
            data_for_model = {k: val_data_rep[k] for k in val_data_rep.keys()}

            # feed and run model
            diffusion.feed_data(data_for_model)
            diffusion.test(continous=True)
            visuals = diffusion.get_current_visuals()

            # SR predictions and optional mask
            SR_tensor = visuals['SR']  # may be list-of-tensors or tensor [N,C,H,W]
            pred_mask = visuals.get('MASK', None)

            # Save each of the N samples
            for i in range(N):
                # get SR i
                if isinstance(SR_tensor, list):
                    sr_i_tensor = SR_tensor[i]
                else:
                    sr_i_tensor = SR_tensor[i]

                sr_img = Metrics.tensor2img(sr_i_tensor)  # uint8 HWC

                # Determine filename base from meta['img_name'][i] (fall back to original val_data if needed)
                if 'img_name' in meta:
                    raw_i_name = meta['img_name'][i]
                else:
                    raw_i_name = val_data.get('img_name')
                    if isinstance(raw_i_name, (list, tuple)):
                        raw_i_name = raw_i_name[0]

                # normalize raw_i_name to str
                if isinstance(raw_i_name, bytes):
                    try:
                        raw_i_name = raw_i_name.decode()
                    except:
                        raw_i_name = raw_i_name.decode(errors='ignore')
                if isinstance(raw_i_name, torch.Tensor):
                    try:
                        raw_i_name = raw_i_name.item() if raw_i_name.numel() == 1 else str(raw_i_name.cpu().numpy())
                    except:
                        raw_i_name = str(raw_i_name)
                raw_i_name = str(raw_i_name)
                file_base = os.path.splitext(os.path.basename(raw_i_name))[0]
                file_ext = os.path.splitext(raw_i_name)[1] if os.path.splitext(raw_i_name)[1] != '' else extension

                # 1) save generated SR result -> gen_result/
                out_sr_name = f"{file_base}_{i}{file_ext}"
                Metrics.save_img(sr_img, os.path.join(subdirs['gen_result'], out_sr_name))

                # 2) save predicted mask (if exists) -> gen_mask/
                if pred_mask is not None:
                    if isinstance(pred_mask, list):
                        mask_i = pred_mask[i]
                    else:
                        mask_i = pred_mask[i]
                    try:
                        mask_np = mask_tensor_to_img(mask_i)
                        mask_fname = f"{file_base}_{i}{file_ext}"
                        cv2.imwrite(os.path.join(subdirs['gen_mask'], mask_fname), mask_np)
                    except Exception as e:
                        print(f"Failed to save predicted mask for {file_base}_{i}: {e}")

                # 3) save GT HR (gt_shadow_img/) - use visuals['HR'] if available
                if 'HR' in visuals:
                    hr_obj = visuals['HR']
                    hr_t = hr_obj[0] if (isinstance(hr_obj, torch.Tensor) and hr_obj.dim() == 4) else hr_obj
                    try:
                        Metrics.save_img(Metrics.tensor2img(hr_t), os.path.join(subdirs['gt_shadow_img'], f"{file_base}_{i}{file_ext}"))
                    except Exception as e:
                        print(f"Failed to save HR for {file_base}_{i}: {e}")

                # 4) save LR (input) into gt_shadowfree_img/ as requested (try visuals['LR'], then val_data tensors)
                lr_saved = False
                if 'LR' in visuals:
                    try:
                        lr_obj = visuals['LR']
                        lr_t = lr_obj[0] if (isinstance(lr_obj, torch.Tensor) and lr_obj.dim() == 4) else lr_obj
                        Metrics.save_img(Metrics.tensor2img(lr_t), os.path.join(subdirs['gt_shadowfree_img'], f"{file_base}_{i}{file_ext}"))
                        lr_saved = True
                    except Exception:
                        lr_saved = False

                if not lr_saved:
                    # try val_data_rep first (tensors we replicated)
                    try:
                        if 'LR' in val_data_rep:
                            raw_lr = val_data_rep['LR'][i]
                            Metrics.save_img(Metrics.tensor2img(raw_lr), os.path.join(subdirs['gt_shadowfree_img'], f"{file_base}_{i}{file_ext}"))
                            lr_saved = True
                        elif 'SR' in val_data_rep:
                            raw_lr = val_data_rep['SR'][i]
                            Metrics.save_img(Metrics.tensor2img(raw_lr), os.path.join(subdirs['gt_shadowfree_img'], f"{file_base}_{i}{file_ext}"))
                            lr_saved = True
                        else:
                            # fallback to non-replicated val_data
                            if 'LR' in val_data:
                                raw_lr = val_data['LR']
                                if isinstance(raw_lr, (list, tuple)):
                                    raw_lr = raw_lr[0]
                                Metrics.save_img(Metrics.tensor2img(raw_lr), os.path.join(subdirs['gt_shadowfree_img'], f"{file_base}_{i}{file_ext}"))
                                lr_saved = True
                            elif 'SR' in val_data:
                                raw_lr = val_data['SR']
                                if isinstance(raw_lr, (list, tuple)):
                                    raw_lr = raw_lr[0]
                                Metrics.save_img(Metrics.tensor2img(raw_lr), os.path.join(subdirs['gt_shadowfree_img'], f"{file_base}_{i}{file_ext}"))
                                lr_saved = True
                    except Exception as e:
                        print(f"Failed to save LR for {file_base}_{i}: {e}")

            # ---------- evaluation: use last sample like original ----------
            res = Metrics.tensor2img(SR_tensor[-1]) if not isinstance(SR_tensor, list) else Metrics.tensor2img(SR_tensor[-1])
            hr_for_eval = visuals.get('HR', None)
            if isinstance(hr_for_eval, torch.Tensor) and hr_for_eval.dim() == 4:
                hr_eval_t = hr_for_eval[0]
            else:
                hr_eval_t = hr_for_eval
            if hr_eval_t is None:
                raise RuntimeError("visuals has no 'HR' to evaluate against")
            hr_img = Metrics.tensor2img(hr_eval_t)

            eval_psnr = Metrics.calculate_psnr(res, hr_img)
            eval_ssim = Metrics.calculate_ssim(res, hr_img)

            avg_psnr += eval_psnr
            avg_ssim += eval_ssim
            print(f"ID: {idx}; PSNR: {eval_psnr}; SSIM: {eval_ssim}")

            if wandb_logger and opt.get('log_eval', False):
                wandb_logger.log_eval_data(Metrics.tensor2img(visuals.get('INF', hr_eval_t)), res, hr_img, eval_psnr, eval_ssim)

        # finalize average metrics
        avg_psnr = avg_psnr / idx if idx > 0 else 0.0
        avg_ssim = avg_ssim / idx if idx > 0 else 0.0
        diffusion.set_new_noise_schedule(opt['model']['beta_schedule']['train'], schedule_phase='train')

        logger.info('# Validation # PSNR: {:.4e}'.format(avg_psnr))
        logger.info('# Validation # SSIM: {:.4e}'.format(avg_ssim))
        logger_val = logging.getLogger('val')
        logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e} ssim: {:.4e}'.format(current_epoch, current_step, avg_psnr, avg_ssim))
        tb_logger.add_scalar('psnr', avg_psnr, current_step)
        tb_logger.add_scalar('ssim', avg_ssim, current_step)


