import os
import math
import numpy as np
import cv2
from torchvision.utils import make_grid


def tensor2img(tensor, out_type=np.uint8, min_max=(-1, 1)):
    '''
    Converts a torch Tensor into an image Numpy array
    Input: 4D(B,(3/1),H,W), 3D(C,H,W), or 2D(H,W), any range, RGB channel order
    Output: 3D(H,W,C) or 2D(H,W), [0,255], np.uint8 (default)
    '''
    tensor = tensor.squeeze().float().cpu().clamp_(*min_max)  # clamp
    tensor = (tensor - min_max[0]) / \
        (min_max[1] - min_max[0])  # to range [0,1]
    n_dim = tensor.dim()
    if n_dim == 4:
        n_img = len(tensor)
        img_np = make_grid(tensor, nrow=int(
            math.sqrt(n_img)), normalize=False).numpy()
        img_np = np.transpose(img_np, (1, 2, 0))  # HWC, RGB
    elif n_dim == 3:
        img_np = tensor.numpy()
        img_np = np.transpose(img_np, (1, 2, 0))  # HWC, RGB
    elif n_dim == 2:
        img_np = tensor.numpy()
    else:
        raise TypeError(
            'Only support 4D, 3D and 2D tensor. But received with dimension: {:d}'.format(n_dim))
    if out_type == np.uint8:
        img_np = (img_np * 255.0).round()
        # Important. Unlike matlab, numpy.unit8() WILL NOT round by default.
    return img_np.astype(out_type)

def mask_tensor_to_img(mask_tensor, out_type=np.uint8):
    '''
    专门用于将mask张量转换为图像的函数
    输入: 4D(B,1,H,W)或3D(1,H,W)或2D(H,W)张量，值范围[0,1]
    输出: 2D(H,W)或3D(H,W,1) numpy数组，值范围[0,255]
    '''
    # Ensure it is a CPU tensor
    mask_tensor = mask_tensor.squeeze().float().cpu()
    
    # Ensure the value range is within [0,1]
    mask_tensor = torch.clamp(mask_tensor, 0, 1)
    
    # Convert to a NumPy array
    if mask_tensor.dim() == 4:
        # If it is a 4D tensor, take the first sample
        mask_np = mask_tensor[0].numpy()
    elif mask_tensor.dim() == 3:
        # If it is a 3D tensor, take the first channel
        mask_np = mask_tensor[0].numpy() if mask_tensor.size(0) == 1 else mask_tensor.numpy()
    else:
        # If it is a 2D tensor
        mask_np = mask_tensor.numpy()
    
    # Scale to [0,255]
    mask_np = (mask_np * 255).astype(out_type)
    
    return mask_np

def save_img(img, img_path, mode='RGB'):
    cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    # cv2.imwrite(img_path, img)


def calculate_psnr(img1, img2):
    # img1 and img2 have range [0, 255]
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2)**2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(255.0 / math.sqrt(mse))


def ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def calculate_ssim(img1, img2):
    '''calculate SSIM
    the same outputs as MATLAB's
    img1, img2: [0, 255]
    '''
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1, img2))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

def calculate_rmse(img1, img2, data_range=255.0, per_image=False, clamp_nan=True):
    """
    计算 RMSE。默认 img1, img2 为单张图像 numpy array（H,W[,C]) 或 (H,W,C) uint8。
    - data_range: 像素最大值，若图像在 [0,255]，保持 255；若在 [0,1]，传 1.0
    - per_image: 若输入为批量 (N,H,W,C) 或 list/array of images，返回每张图像的 RMSE 数组
    - clamp_nan: 若结果为 nan/inf，返回 np.nan（可选）
    返回 float（或 np.ndarray 当 per_image=True）
    """
    a = np.asarray(img1).astype(np.float64)
    b = np.asarray(img2).astype(np.float64)

    if a.shape != b.shape:
        raise ValueError(f"Input shapes must match, got {a.shape} vs {b.shape}")

    # Support both N,H,W,C and H,W,C cases
    if per_image and a.ndim == 4:
        # Compute RMSE for each image
        # Shape: (N, H, W, C)
        diff = (a - b).reshape(a.shape[0], -1)
        mse_per_image = np.mean(diff ** 2, axis=1)
        rmse_per_image = np.sqrt(mse_per_image)
        if clamp_nan:
            rmse_per_image = np.where(np.isfinite(rmse_per_image), rmse_per_image, np.nan)
        return rmse_per_image.astype(float)

    # Single-image or overall computation
    mse = np.mean((a - b) ** 2)
    if not np.isfinite(mse) and clamp_nan:
        return float('nan')
    rmse = float(math.sqrt(mse))
    return rmse
