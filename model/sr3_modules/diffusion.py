import math
import torch
from torch import device, nn, einsum
import torch.nn.functional as F
from inspect import isfunction
from functools import partial
import numpy as np
from tqdm import tqdm
import os
import utils

class DiceLoss(nn.Module):
    def __init__(self, smooth=1):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = preds.contiguous()
        targets = targets.contiguous()

        intersection = (preds * targets).sum(dim=(2, 3))  # [B, C]
        denominator = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))  # [B, C]
        
        dice = (2. * intersection + self.smooth) / (denominator + self.smooth)
        loss = 1 - dice
        
        return loss.sum()  # Sum over batch and channels instead of averaging

def differentiable_contour_loss(pred_mask_logits, gt_mask):
    """
    完全可微分的轮廓损失,使用sum reduction的轮廓损失
    pred_mask_logits: [N, 1, H, W] 模型原始输出
    gt_mask: [N, 1, H, W] 二值ground truth
    """
    pred_mask_prob = torch.sigmoid(pred_mask_logits)

    # Gradient along the x direction
    pred_grad_x = torch.abs(pred_mask_prob[:, :, :, 1:] - pred_mask_prob[:, :, :, :-1])
    gt_grad_x = torch.abs(gt_mask[:, :, :, 1:] - gt_mask[:, :, :, :-1])
    
    # Gradient along the y direction  
    pred_grad_y = torch.abs(pred_mask_prob[:, :, 1:, :] - pred_mask_prob[:, :, :-1, :])
    gt_grad_y = torch.abs(gt_mask[:, :, 1:, :] - gt_mask[:, :, :-1, :])
    
    # Align gradient map sizes
    pred_grad_x = pred_grad_x[:, :, :-1, :]  # [N,1,H-1,W-1]
    gt_grad_x = gt_grad_x[:, :, :-1, :]
    pred_grad_y = pred_grad_y[:, :, :, :-1]  # [N,1,H-1,W-1] 
    gt_grad_y = gt_grad_y[:, :, :, :-1]
    
    # Combine gradients (approximate edge strength)
    pred_edges = (pred_grad_x + pred_grad_y) / 2
    gt_edges = (gt_grad_x + gt_grad_y) / 2
    
    # Compute the edge matching loss - use sum instead of mean
    #- edge_loss = F.mse_loss(pred_edges, gt_edges)
    edge_loss = F.mse_loss(pred_edges, gt_edges, reduction='sum')
    
    return edge_loss
    

def _warmup_beta(linear_start, linear_end, n_timestep, warmup_frac):
    betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    warmup_time = int(n_timestep * warmup_frac)
    betas[:warmup_time] = np.linspace(
        linear_start, linear_end, warmup_time, dtype=np.float64)
    return betas

# 7 noise selection strategies
def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == 'quad':
        betas = np.linspace(linear_start ** 0.5, linear_end ** 0.5,
                            n_timestep, dtype=np.float64) ** 2
    elif schedule == 'linear':
        betas = np.linspace(linear_start, linear_end,
                            n_timestep, dtype=np.float64)
    elif schedule == 'warmup10':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.1)
    elif schedule == 'warmup50':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.5)
    elif schedule == 'const':
        betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    elif schedule == 'jsd':  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1. / np.linspace(n_timestep,
                                 1, n_timestep, dtype=np.float64)
    elif schedule == "cosine":
        timesteps = (
            torch.arange(n_timestep + 1, dtype=torch.float64) /
            n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)
    else:
        raise NotImplementedError(schedule)
    return betas


# gaussian diffusion trainer class

def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        denoise_fn,   #unet
        image_size,
        channels=3,
        loss_type='l1',
        conditional=True,
        schedule_opt=None
    ):
        super().__init__()
        self.channels = channels
        self.image_size = image_size
        self.denoise_fn = denoise_fn
        self.loss_type = loss_type
        self.conditional = conditional

        if schedule_opt is not None:
            pass
            # self.set_new_noise_schedule(schedule_opt)

    def set_loss(self, device):
        if self.loss_type == 'l1':
            self.loss_func = nn.L1Loss(reduction='sum').to(device)
        elif self.loss_type == 'l2':
            self.loss_func = nn.MSELoss(reduction='sum').to(device)
        else:
            raise NotImplementedError()
        # Set the mask loss function (fixed to MSE)
        self.loss_func_mask = nn.MSELoss(reduction='sum').to(device)
        # Use pixel-wise 'none' for the mask branch
        #-self.loss_func_mask = nn.MSELoss(reduction='none').to(device)

    def _to01(self, x):
        return (x + 1.0) * 0.5

    def set_new_noise_schedule(self, schedule_opt, device):
        to_torch = partial(torch.tensor, dtype=torch.float32, device=device)

        betas = make_beta_schedule(
            schedule=schedule_opt['schedule'],
            n_timestep=schedule_opt['n_timestep'],
            linear_start=schedule_opt['linear_start'],
            linear_end=schedule_opt['linear_end'])
        betas = betas.detach().cpu().numpy() if isinstance(
            betas, torch.Tensor) else betas
        # self.betas = betas
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod_prev = np.sqrt(
            np.append(1., alphas_cumprod))

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev',
                             to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod',
                             to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                             to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod',
                             to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod',
                             to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod',
                             to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * \
            (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)
        self.register_buffer('posterior_variance',
                             to_torch(posterior_variance))
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped', to_torch(
            np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

    def compute_alpha(self, beta, t):
        beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
        a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
        return a

    def predict_start_from_noise(self, x_t, t, noise):
        return self.sqrt_recip_alphas_cumprod[t] * x_t - \
            self.sqrt_recipm1_alphas_cumprod[t] * noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = self.posterior_mean_coef1[t] * \
            x_start + self.posterior_mean_coef2[t] * x_t
        posterior_log_variance_clipped = self.posterior_log_variance_clipped[t]
        return posterior_mean, posterior_log_variance_clipped

    def p_mean_variance(self, x, m, t, clip_denoised: bool, condition_x=None):##
        batch_size = x.shape[0]
        noise_level = torch.FloatTensor(
            [self.sqrt_alphas_cumprod_prev[t+1]]).repeat(batch_size, 1).to(x.device)
       # denoise_fn returns (pred_img, pred_mask, recon_map); during sampling only pred_img matters
        ## Modified: denoise_fn returns (pred_img, pred_mask) with conditioning
        if condition_x is not None:
            #pred_img, pre_mask = self.denoise_fn(
            #    torch.cat([condition_x, m, x], dim=1),
            #    noise_level,
            #    cond_map=condition_x)
        #else:
            #pred_img, pre_mask = self.denoise_fn(
            #    x,
            #    noise_level)
            inp = torch.cat([condition_x, m, x], dim=1)
            # Use keyword arguments to avoid positional ambiguity
            pred_img, pred_mask = self.denoise_fn(inp, noise_level, cond_map=condition_x)
        else:
            pred_img, pred_mask = self.denoise_fn(x, noise_level)

        x_recon = self.predict_start_from_noise(x, t=t, noise=pred_img)
        ###
        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, m, t, clip_denoised=True, condition_x=None):
        model_mean, model_log_variance = self.p_mean_variance(
            x=x, m=m, t=t, clip_denoised=clip_denoised, condition_x=condition_x)
        noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        return model_mean + noise * (0.5 * model_log_variance).exp()

    @torch.no_grad()
    def p_sample_loop(self, x_lr, mask_0, h_hat, continous=False):  # Iterative denoising loop
        device = self.betas.device
        n = x_lr.size(0)
        noise = torch.randn_like(x_lr)  # Construct the global noise tensor
        skip = self.num_timesteps // 5
        # skip = self.num_timesteps // 25
        seq = range(0, self.num_timesteps, skip)
        x0_preds = []
        xs = [noise]
        mask_preds = []
        b = self.betas
        eta = 0.
        gamma_ori = 0.1
        idx = 0
        # sample_inter = (1 | (self.num_timesteps//10))
        seq_next = [-1] + list(seq[:-1])
        mask = mask_0

        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(device)
            next_t = (torch.ones(n) * j).to(device)
            at = self.compute_alpha(b, t.long())
            at_next = self.compute_alpha(b, next_t.long())
            xt = xs[-1].to('cuda')
            
            # Modified: add the conditional input h_hat
            #et, mask_pred = self.denoise_fn(
            #    torch.cat([x_lr, mask, xt], dim=1), 
            #    t_val, 
            #    cond_map=h_hat)
            # Pass arguments by keyword to ensure the first positional argument is not misused
            inp = torch.cat([x_lr, mask, xt], dim=1)
            et, mask_pred = self.denoise_fn(inp, t, cond_map=h_hat)

            # Compute and update x0_t and xt_next
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            x0_preds.append(x0_t.to('cpu'))
            mask_preds.append(mask_pred.to('cpu'))
            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()

            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x_lr) + c2 * et
            xs.append(xt_next.to('cpu'))
            
            # Update the mask
            if i >= len(b) * 0.2:
                mask = mask_0
            else:
                mask = mask_pred.detach()  # Use the predicted mask         
        ret_img = xs

        return ret_img[-1], mask_preds[-1], x0_preds
        #return ret_img[-1], mask_preds[-1]  ### Return the final-frame image and the final predicted mask


    @torch.no_grad()
    def sample(self, batch_size=1, continous=False):
        image_size = self.image_size
        channels = self.channels
        return self.p_sample_loop((batch_size, channels, image_size, image_size), continous)

    def super_resolution(self, x_lr, mask, h_hat, continous=False, return_list=False):
        final_img, final_mask, x0_preds = self.p_sample_loop(x_lr, mask, h_hat, continous)
        if return_list:
            return final_img, final_mask, x0_preds
        else:
            return final_img, final_mask

    def q_sample(self, x_start, continuous_sqrt_alpha_cumprod, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))

        # random gama
        return (
            continuous_sqrt_alpha_cumprod * x_start +
            (1 - continuous_sqrt_alpha_cumprod**2).sqrt() * noise
        )
    '''
    # 4
    def p_losses(self, x_in, noise=None):
        x_start = x_in['HR']
        [n, c, h, w] = x_start.shape

        # sample symmetric t's
        t = torch.randint(low=0, high=self.num_timesteps, size=(n // 2 + 1,)).to(x_start.device)
        t = torch.cat([t, self.num_timesteps - t - 1], dim=0)[:n]

        b = self.betas
        a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)

        e = torch.randn_like(x_start)
        x_noisy = x_start * a.sqrt() + e * (1.0 - a).sqrt()

        # Prepare t types
        t_float = t.float().to(x_start.device)
        t_long = t.long().to(x_start.device)

        # Denoise -> returns (pred_noise, mask_logits)
        x_recon, updated_mask = self.denoise_fn(
            torch.cat([x_in['SR'], x_in['mask'], x_noisy], dim=1), t_float, cond_map=x_in['cond_map'])

        loss = self.loss_func(e, x_recon)

        #- res = (x_in['HR']+1)/2 - (x_in['SR']+1)/2
        #- res = torch.mean(res, dim=1, keepdim=True)
        #- res_map = torch.where(res < 0.05, torch.zeros_like(res), torch.ones_like(res))

        # Directly use the real gt_mask as the supervision signal
        gt_mask = x_in['gt_mask']
        sprior  = x_in['sprior']      # [-1,1]  Remember to return it from the dataset as well
        # Ensure shapes match
        if updated_mask.shape[-2:] != gt_mask.shape[-2:]:
            updated_mask = F.interpolate(updated_mask, size=gt_mask.shape[-2:], mode='bilinear')
        if sprior.shape[-2:] != gt_mask.shape[-2:]:
            sprior = F.interpolate(sprior, size=gt_mask.shape[-2:], mode='bilinear')
        # Map to [0,1]
        pred01   = self._to01(updated_mask)
        gt01     = self._to01(gt_mask)
        sprior01 = self._to01(sprior)

        # Smooth the weights a bit
        sprior_smooth = torch.sqrt(torch.clamp(sprior01, 0.0, 1.0))

        # Weight w = 1 + lambda * Sprior
        lambda_phys = 0.1   # Start with a smaller value
        weight = 1.0 + lambda_phys * sprior_smooth   # [B,1,H,W]

        # per-pixel MSE，shape: [B,1,H,W]
        per_pixel_mse = self.loss_func_mask(pred01, gt01)

        # Sum after weighting, consistent with the original style
        loss_mask_sum = (weight * per_pixel_mse).sum()
        #- loss_mask = self.loss_func(updated_mask, gt_mask)

        return loss + loss_mask_sum * 0.2
# reduction='none' is only used to obtain the intermediate per-pixel map; the final return value can still be a scalar.
    '''
    # 1
    def p_losses(self, x_in, noise=None):
        x_start = x_in['HR']
        [n, c, h, w] = x_start.shape

        # sample symmetric t's
        t = torch.randint(low=0, high=self.num_timesteps, size=(n // 2 + 1,)).to(x_start.device)
        t = torch.cat([t, self.num_timesteps - t - 1], dim=0)[:n]

        b = self.betas
        a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)

        e = torch.randn_like(x_start)
        x_noisy = x_start * a.sqrt() + e * (1.0 - a).sqrt()

        # Prepare t types
        t_float = t.float().to(x_start.device)
        t_long = t.long().to(x_start.device)

        # Denoise -> returns (pred_noise, mask_logits)
        x_recon, updated_mask = self.denoise_fn(
            torch.cat([x_in['SR'], x_in['mask'], x_noisy], dim=1), t_float, cond_map=x_in['cond_map'])

        loss = self.loss_func(e, x_recon)

        #- res = (x_in['HR']+1)/2 - (x_in['SR']+1)/2
        #- res = torch.mean(res, dim=1, keepdim=True)
        #- res_map = torch.where(res < 0.05, torch.zeros_like(res), torch.ones_like(res))

        # Directly use the real gt_mask as the supervision signal
        gt_mask = x_in['gt_mask']
        # Ensure shapes match
        if updated_mask.shape[-2:] != gt_mask.shape[-2:]:
            updated_mask = F.interpolate(updated_mask, size=gt_mask.shape[-2:], mode='bilinear')
        # Compute the mask loss with the preset loss function to avoid redefining it
        loss_mask = self.loss_func_mask(updated_mask, gt_mask)
        #- loss_mask = self.loss_func(updated_mask, gt_mask)
        return loss + loss_mask * 0.2
    
    def forward(self, x, *args, **kwargs):
        return self.p_losses(x, *args, **kwargs)

    
