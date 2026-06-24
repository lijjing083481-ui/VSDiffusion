import logging
from collections import OrderedDict

import torch
import torch.nn as nn
import os
import model.networks as networks
from .base_model import BaseModel
logger = logging.getLogger('base')

from torch.optim.lr_scheduler import LambdaLR
import math

class EMAHelper(object):
    def __init__(self, mu=0.9999):
        self.mu = mu
        self.shadow = {}

    def register(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (1. - self.mu) * param.data + self.mu * self.shadow[name].data

    def ema(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module):
        if isinstance(module, nn.DataParallel):
            inner_module = module.module
            module_copy = type(inner_module)(inner_module.config).to(inner_module.config.device)
            module_copy.load_state_dict(inner_module.state_dict())
            module_copy = nn.DataParallel(module_copy)
        else:
            module_copy = type(module)(module.config).to(module.config.device)
            module_copy.load_state_dict(module.state_dict())
        self.ema(module_copy)
        return module_copy

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        self.shadow = state_dict

class DDPM(BaseModel):
    def __init__(self, opt):
        super(DDPM, self).__init__(opt)
        # define network and load pretrained models
        self.netG = self.set_device(networks.define_G(opt))
        self.schedule_phase = None
        self.ema_helper = EMAHelper()
        self.ema_helper.register(self.netG)
        # set loss and load resume state
        self.set_loss()
        self.set_new_noise_schedule(
            opt['model']['beta_schedule']['train'], schedule_phase='train')
        if self.opt['phase'] == 'train':
            self.netG.train()
            # find the parameters to optimize
            if opt['model']['finetune_norm']:
                optim_params = []
                for k, v in self.netG.named_parameters():
                    v.requires_grad = False    ######## Freeze all parameters
                    if k.find('transformer') >= 0:
                        v.requires_grad = True
                        v.data.zero_()
                        optim_params.append(v)
                        logger.info(
                            'Params [{:s}] initialized to 0 and will optimize.'.format(k))
            else:
                optim_params = list(self.netG.parameters())

            self.optG = torch.optim.Adam(
                optim_params, lr=opt['train']["optimizer"]["lr"])  
            self.log_dict = OrderedDict()
        self.load_network()
        self.print_network()

    def feed_data(self, data):
        # Ensure data contains:
        #   'SR'         : [B, C, H, W]  low-res + mask + noisy
        #   'mask'       : [B, 1, H, W]
        #   'HR'         : [B, C, H, W]  ground-truth high-res
        #   'cond_map'   : [B, 9, H, W]  light/depth/normal map collage
        self.data = self.set_device(data)
    
    #123456
    def optimize_parameters(self):
        self.optG.zero_grad()  
        l_pix = self.netG(self.data)  

        b, c, h, w = self.data['HR'].shape
        l_pix = l_pix.sum() / int(b * c * h * w)
        if torch.isnan(l_pix).any() or torch.isinf(l_pix).any():
            print(f"Warning: Invalid loss value: {l_pix.item()}")
            return
        
        l_pix.backward()  

        torch.nn.utils.clip_grad_norm_(self.netG.parameters(), max_norm=1.0)
        
        if hasattr(self, 'step_count'):
            self.step_count += 1
        else:
            self.step_count = 0

        self.optG.step()  
        self.ema_helper.update(self.netG)  
        
        self.log_dict['l_pix'] = l_pix.item()
    '''
    # 7
    def optimize_parameters(self):
        self.optG.zero_grad()

        # ---------- step_count & pass step into data ----------
        if not hasattr(self, 'step_count'):
            self.step_count = 0

        # Used by p_losses (DataParallel will automatically scatter this scalar)
        self.data['global_step'] = int(self.step_count)

        # ---------- set vis params on diffusion(netG) ----------
        # Your netG is GaussianDiffusion (possibly wrapped in DataParallel)
        #-net = self.netG.module if isinstance(self.netG, nn.DataParallel) else self.netG
        net = self.netG.module if hasattr(self.netG, "module") else self.netG

        # Directory: results/base_extra_vis_hard50
        try:
            vis_root = os.path.join(self.opt['path']['results'], "base_extra_vis_hard50_new")
        except Exception:
            vis_root = "./base_extra_vis_hard50_new"
        if not hasattr(net, "_vis_inited"):       #+
            os.makedirs(vis_root, exist_ok=True)  #+
            net.vis_dir  = vis_root
            net.vis_freq = 1000   # Try saving once every 200 steps (you can tune this)
            net.vis_max  = 50    # Save at most 50 images
            net._vis_inited = True  #+

        # ---------- forward (returns scalar loss SUM) ----------
        l_pix = self.netG(self.data)

        # ---------- normalize by RGB pixels (keep your original style) ----------
        b, c, h, w = self.data['HR'].shape   # c=3
        l_pix = l_pix.sum() / int(b * c * h * w)

        if torch.isnan(l_pix).any() or torch.isinf(l_pix).any():
            print(f"Warning: Invalid loss value: {l_pix.item()}")
            return

        # backward
        l_pix.backward()

        # grad clip
        torch.nn.utils.clip_grad_norm_(self.netG.parameters(), max_norm=1.0)

        # optimizer step + EMA
        self.optG.step()
        self.ema_helper.update(self.netG)

        # log
        self.log_dict['l_pix'] = l_pix.item()

        # step++
        self.step_count += 1
    '''
    '''
    ## can run ##
    # Without/with cond_map inputs
    # Baseline, without cond_map inputs
    def test(self, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                sr_out, mask_out = self.netG.module.super_resolution(
                    self.data['SR'], self.data['mask'], continous)
            else:
                sr_out, mask_out = self.netG.super_resolution(
                    self.data['SR'], self.data['mask'], continous)
        # Save them
        self.SR        = sr_out        # [B, C, H, W]
        self.MASK_pred = mask_out      # [B,1,h,w]
        #self.SR_list   = sr_list       # List of [B, C, H, W] or List of [C,H,W]
        self.netG.train()
    '''
    # cond_map
    def test(self, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                sr_out, mask_out = self.netG.module.super_resolution(
                    self.data['SR'], self.data['mask'], self.data['cond_map'], continous)  #self.data['cond_map']
            else:
                sr_out, mask_out = self.netG.super_resolution(
                    self.data['SR'], self.data['mask'], self.data['cond_map'], continous)  #self.data['cond_map']
        self.SR        = sr_out        # [B, C, H, W]
        self.MASK_pred = mask_out      # [B,1,h,w]
        #self.SR_list   = sr_list       # List of [B, C, H, W] or List of [C,H,W]
        self.netG.train()
    

    def sample(self, batch_size=1, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                self.SR = self.netG.module.sample(batch_size, continous)
            else:
                self.SR = self.netG.sample(batch_size, continous)
        self.netG.train()

    def set_loss(self):
        if isinstance(self.netG, nn.DataParallel):
            self.netG.module.set_loss(self.device)
        else:
            self.netG.set_loss(self.device)

    def set_new_noise_schedule(self, schedule_opt, schedule_phase='train'):
        if self.schedule_phase is None or self.schedule_phase != schedule_phase:
            self.schedule_phase = schedule_phase
            if isinstance(self.netG, nn.DataParallel):
                self.netG.module.set_new_noise_schedule(
                    schedule_opt, self.device)
            else:
                self.netG.set_new_noise_schedule(schedule_opt, self.device)

    def get_current_log(self):
        return self.log_dict
    
    def get_current_visuals(self, need_LR=False, sample=False):
        out_dict = OrderedDict()
        if sample:
            out_dict['SAM'] = self.SR.detach().float().cpu()
        else:
            out_dict['SR']   = self.SR.detach().float().cpu()    # SR is now already a single image, no need to index [0]
            out_dict['INF']  = self.data['SR'].detach().float().cpu()   # Directly the model input
            out_dict['HR']   = self.data['HR'].detach().float().cpu()   # Output
            # —— add —— 
            #out_dict['MASK'] = torch.sigmoid(self.MASK_pred).detach().float().cpu()
            ###-out_dict['MASK'] = self.MASK_pred.detach().float().cpu()
            # ---- handle mask for visualization: convert logits->prob and upsample to HR size
            mask_pred = self.MASK_pred.detach()  # [B,1,h',w'] logits
            # to probability
            mask_prob = torch.sigmoid(mask_pred)
            # upsample if needed
            if mask_prob.shape[-2:] != self.data['HR'].shape[-2:]:
                mask_prob = F.interpolate(mask_prob, size=self.data['HR'].shape[-2:], mode='bilinear', align_corners=False)
            out_dict['MASK'] = mask_prob.float().cpu()
            # add:list
            #out_dict['SR_list'] = [x.detach().float().cpu() for x in self.SR_list]
            if need_LR and 'LR' in self.data:
                out_dict['LR'] = self.data['LR'].detach().float().cpu()
            else:
                out_dict['LR'] = out_dict['INF']
        return out_dict

    def print_network(self):
        s, n = self.get_network_description(self.netG)
        if isinstance(self.netG, nn.DataParallel):
            net_struc_str = '{} - {}'.format(self.netG.__class__.__name__,
                                             self.netG.module.__class__.__name__)
        else:
            net_struc_str = '{}'.format(self.netG.__class__.__name__)

        logger.info(
            'Network G structure: {}, with parameters: {:,d}'.format(net_struc_str, n))
        logger.info(s)

    def save_network(self, epoch, iter_step):
        gen_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_gen.pth'.format(iter_step, epoch))
        opt_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_opt.pth'.format(iter_step, epoch))
        # gen
        network = self.netG
        if isinstance(self.netG, nn.DataParallel):
            network = network.module
        state_dict = network.state_dict()
        for key, param in state_dict.items():
            state_dict[key] = param.cpu()
        torch.save(state_dict, gen_path)
        # opt
        opt_state = {'epoch': epoch, 'iter': iter_step,
                     'scheduler': None, 'optimizer': None}
        opt_state['optimizer'] = self.optG.state_dict()
        opt_state['ema_helper'] = self.ema_helper.state_dict()
        torch.save(opt_state, opt_path)

        logger.info(
            'Saved model in [{:s}] ...'.format(gen_path))

    def load_network(self):
        load_path = self.opt['path']['resume_state']
        if load_path is not None:
            logger.info(
                'Loading pretrained model for G [{:s}] ...'.format(load_path))
            gen_path = '{}_gen.pth'.format(load_path)
            opt_path = '{}_opt.pth'.format(load_path)
            # gen
            network = self.netG
            if isinstance(self.netG, nn.DataParallel):
                network = network.module
            # network.load_state_dict(torch.load(
            #     gen_path), strict=(not self.opt['model']['finetune_norm']))
            network.load_state_dict(torch.load(
                gen_path), strict=False)
            if self.opt['phase'] == 'train':
                # optimizer
                opt = torch.load(opt_path)
                # self.optG.load_state_dict(opt['optimizer'])
                self.begin_step = opt['iter']
                self.begin_epoch = opt['epoch']
                # self.ema_helper.load_state_dict(['ema_helper'])
