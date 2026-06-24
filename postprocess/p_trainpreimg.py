#!/usr/bin/env python3
# pp_realpost.py
# Post-processing U-Net: train with "real predicted images" + generic inference

import os
import io
import glob
import argparse
from datetime import datetime

import numpy as np
from PIL import Image

# ---------- Pillow compatibility ----------
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS
if not hasattr(Image, "BILINEAR"):
    Image.BILINEAR = Image.Resampling.BILINEAR
if not hasattr(Image, "BICUBIC"):
    Image.BICUBIC = Image.Resampling.BICUBIC
if not hasattr(Image, "NEAREST"):
    Image.NEAREST = Image.Resampling.NEAREST

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau


# =========================================================
# Basic I/O functions
# =========================================================

def imread_rgb(path, size=None):
    img = Image.open(path).convert('RGB')
    if size is not None:
        img = img.resize(size, Image.BILINEAR)
    return np.asarray(img, np.uint8)


def imread_gray(path, size=None):
    img = Image.open(path).convert('L')
    if size is not None:
        img = img.resize(size, Image.NEAREST)
    return np.asarray(img, np.uint8)


def imsave(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)


# =========================================================
# Step-A: non-shadow-only linear alignment + brightness-protected color correction
# =========================================================

def linear_align_nonshadow(pred_255, ic_255, mask_255):
    """
    pred_255, ic_255: HxWx3 float32 [0,255]
    mask_255: HxW or HxWx1/HxWx3 uint8, 255=shadow, 0=non-shadow
    用真实阴影 mask 在非阴影区域拟合 per-channel 线性变换。
    """
    if pred_255 is None or ic_255 is None or mask_255 is None:
        return pred_255

    if mask_255.ndim == 3:
        mask_255 = mask_255[..., 0]

    pred = pred_255.astype(np.float32)
    ic = ic_255.astype(np.float32)

    # Non-shadow indicator: 1 = non-shadow
    ns = 1.0 - (mask_255.astype(np.float32) / 255.0)  # HxW
    if ns.sum() < 1:
        return pred

    X = (pred / 255.0)[ns > 0.5]  # Nx3
    Y = (ic   / 255.0)[ns > 0.5]  # Nx3
    if X.size == 0 or Y.size == 0:
        return pred

    mx, my = X.mean(axis=0), Y.mean(axis=0)
    varx = ((X - mx) ** 2).mean(axis=0) + 1e-8
    cov  = ((X - mx) * (Y - my)).mean(axis=0)
    s = cov / varx
    b = my - s * mx

    Q = np.clip((pred / 255.0) * s + b, 0, 1) * 255.0
    ns3 = ns[..., None]
    pred_aligned = Q * ns3 + pred * (1.0 - ns3)
    return pred_aligned.astype(np.float32)


def color_fix_without_brightening(pred_aligned, pred_raw):
    """
    防止过亮：保证亮度不超过原图。
    pred_aligned, pred_raw: HxWx3 float32 [0,255]
    """
    Yp = 0.2126 * pred_aligned[..., 0] + 0.7152 * pred_aligned[..., 1] + 0.0722 * pred_aligned[..., 2]
    Yr = 0.2126 * pred_raw    [..., 0] + 0.7152 * pred_raw    [..., 1] + 0.0722 * pred_raw    [..., 2]
    scale = (Yr / (Yp + 1e-6))[..., None]
    return np.clip(pred_aligned * scale, 0, 255).astype(np.float32)


# =========================================================
# Read the Train / Test lists (only affects the train/val split)
# =========================================================

def read_names(dataroot, split):
    txt = 'TrainLabel.txt' if split == 'train' else 'TestLabel.txt'
    with open(os.path.join(dataroot, txt), 'r') as f:
        names = [ln.strip() for ln in f if ln.strip()]
    names = [n if n.lower().endswith('.jpg') else n + '.png' for n in names]
    return names


# =========================================================
# Dataset: use real predicted images as input
# =========================================================

class PPDatasetTrainRealPred(Dataset):
    """
    dataroot: 原始数据根目录（desobav2），包含：
        shadow_imgs / shadowfree_imgs / shadow_masks / object_masks
    result_root: 主模型在 TrainLabel.txt 上离线预测 & 挑 best 后的目录，例如：
        results_trainpost_668_best/
            gen_result/ base.jpg
            gen_mask/   base.jpg   (可选，对训练暂时不用)
    """
    def __init__(self, dataroot, result_root,
                 size=256, split='train', split_ratio=0.9):
        self.root = dataroot
        self.result_root = result_root
        self.size = (size, size)

        all_names = read_names(dataroot, 'train')  # Only use TrainLabel.txt
        gen_dir = os.path.join(result_root, 'gen_result')

        # Keep only samples that actually have predictions in gen_result
        names_exist = []
        for nm in all_names:
            if os.path.exists(os.path.join(gen_dir, nm)):
                names_exist.append(nm)
        if len(names_exist) != len(all_names):
            missing = set(all_names) - set(names_exist)
            print(f"[WARN] {len(missing)} 个 TrainLabel 样本在 {gen_dir} 中没有预测，将被忽略。")

        k = int(len(names_exist) * split_ratio)
        if split == 'train':
            self.names = names_exist[:k]
        else:
            self.names = names_exist[k:]

        self.dir_Ig  = 'shadow_imgs'
        self.dir_Ic  = 'shadowfree_imgs'
        self.dir_Mfs = 'shadow_masks'
        self.dir_Mfo = 'object_masks'
        self.dir_pred = os.path.join(result_root, 'gen_result')

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        nm = self.names[idx]

        Ig  = imread_rgb(os.path.join(self.root, self.dir_Ig,  nm), self.size)  # Real shadow-added image
        Ic  = imread_rgb(os.path.join(self.root, self.dir_Ic,  nm), self.size)  # Real shadow-free image
        Mfs = imread_gray(os.path.join(self.root, self.dir_Mfs, nm), self.size)  # Real shadow mask
        mfo_path = os.path.join(self.root, self.dir_Mfo, nm)
        if os.path.exists(mfo_path):
            Mfo = imread_gray(mfo_path, self.size)
        else:
            Mfo = np.zeros(self.size, np.uint8)

        # Real prediction from the main model (already best-of-N)
        pred_raw = imread_rgb(os.path.join(self.dir_pred, nm), self.size).astype(np.float32)

        # Step-A: first use the real mask for non-shadow linear alignment, then apply brightness-protected correction
        predA = linear_align_nonshadow(pred_raw, Ic, Mfs)
        predA = color_fix_without_brightening(predA, pred_raw)

        # Normalize to [-1,1]
        pred_scaled = (predA.astype(np.float32) / 127.5) - 1.0
        ic_scaled   = (Ic.astype(np.float32)   / 127.5) - 1.0
        gt_img      = (Ig.astype(np.float32)   / 127.5) - 1.0

        mfo01     = (Mfo.astype(np.float32) / 255.0)[..., None]
        gt_mask01 = (Mfs.astype(np.float32) / 255.0)[..., None]

        return {
            'pred_scaled': torch.from_numpy(pred_scaled).float(),  # H W 3
            'ic_scaled':   torch.from_numpy(ic_scaled  ).float(),  # H W 3
            'mfo':         torch.from_numpy(mfo01      ).float(),  # H W 1
            'gt_img':      torch.from_numpy(gt_img     ).float(),  # H W 3
            'gt_mask':     torch.from_numpy(gt_mask01  ).float(),  # H W 1
            'name':        nm
        }


# =========================================================
# Small U-Net architecture
# =========================================================

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.block(x)


class UNetSmall(nn.Module):
    """
    输入通道：7 = 3(pred) + 3(Ic) + 1(Mfo)
    输出通道：4 = 3(调整后的图) + 1(预测阴影 mask logit)
    """
    def __init__(self, in_ch=7, base=64):
        super().__init__()
        self.d1 = DoubleConv(in_ch, base)
        self.p  = nn.MaxPool2d(2)
        self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4)

        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.c2 = DoubleConv(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.c1 = DoubleConv(base * 2, base)

        self.out = nn.Conv2d(base, 4, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(self.p(x1))
        x3 = self.d3(self.p(x2))

        u2 = self.u2(x3)
        u2 = torch.cat([u2, x2], dim=1)
        u2 = self.c2(u2)

        u1 = self.u1(u2)
        u1 = torch.cat([u1, x1], dim=1)
        u1 = self.c1(u1)

        return self.out(u1)


# =========================================================
# Loss definitions
# =========================================================

def compute_losses(out, Ic255, Ig255, Mfs01):
    """
    out:    [B,4,H,W]  0:3 调整图， 3: logit
    Ic255:  [B,H,W,3]
    Ig255:  [B,H,W,3]
    Mfs01:  [B,H,W,1]  (0/1 阴影 mask)
    """
    # [B,H,W,1] & [B,H,W,3]
    logit = out[:, 3:4].permute(0, 2, 3, 1)
    adj   = torch.tanh(out[:, :3]).permute(0, 2, 3, 1)

    alpha = torch.sigmoid(logit)            # [0,1]
    adj255 = (adj + 1.0) * 127.5            # Adjusted image [0,255]

    bce = nn.BCEWithLogitsLoss()
    L_mask = bce(logit, Mfs01)              # Shadow prediction loss

    # Boundary smoothing regularization
    dx = torch.abs(logit[:, :, 1:, :] - logit[:, :, :-1, :]).mean()
    dy = torch.abs(logit[:, 1:, :, :] - logit[:, :-1, :, :]).mean()
    L_edge = dx + dy

    L1 = nn.L1Loss(reduction='none')
    L_shadow    = (L1(adj255, Ig255) * Mfs01).mean()         # Shadow regions approach the real shadow-added image
    L_nonshadow = (L1(adj255, Ic255) * (1.0 - Mfs01)).mean() # Non-shadow regions approach the shadow-free image

    # re-composite consistency
    Ipp = adj255 * alpha + Ic255 * (1.0 - alpha)
    L_comp = torch.abs(Ipp - Ig255).mean()

    def luma(x):
        return 0.2126 * x[..., 0:1] + 0.7152 * x[..., 1:2] + 0.0722 * x[..., 2:3]
    L_luma = (torch.abs(luma(adj255) - luma(Ig255)) * Mfs01).mean()

    loss = (
        1.0 * L_mask
        + 0.2 * L_edge
        + 1.0 * L_shadow
        + 0.5 * L_nonshadow
        + 0.5 * L_comp
        + 0.2 * L_luma
    )

    logs = {
        'L_mask': L_mask,
        'L_edge': L_edge,
        'L_shadow': L_shadow,
        'L_nonshadow': L_nonshadow,
        'L_comp': L_comp,
        'L_luma': L_luma,
    }
    aux = {'alpha': alpha, 'adj255': adj255, 'Ipp': Ipp}
    return loss, logs, aux


# =========================================================
# Training function
# =========================================================

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] device = {device}")

    net = UNetSmall(7, 64).to(device)

    ds_tr = PPDatasetTrainRealPred(args.dataroot, args.train_result_root,
                                   size=args.size, split='train',
                                   split_ratio=args.split_ratio)
    ds_va = PPDatasetTrainRealPred(args.dataroot, args.train_result_root,
                                   size=args.size, split='val',
                                   split_ratio=args.split_ratio)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                       num_workers=4, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False,
                       num_workers=2)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(
        opt, mode='min',
        factor=args.plateau_factor,
        patience=args.plateau_patience,
        threshold=1e-4,
        cooldown=0,
        min_lr=args.min_lr,
        verbose=True
    )

    os.makedirs(args.ckpt_dir, exist_ok=True)
    logdir = args.logdir
    if args.log_with_date:
        logdir = os.path.join(args.logdir, datetime.now().strftime('%Y%m%d-%H%M%S'))
    writer = SummaryWriter(logdir)
    print(f"[TensorBoard] logdir = {logdir}")

    best = 1e9
    gs = 0

    def to_tb(x255_bhwc):
        return torch.clamp(x255_bhwc / 255.0, 0, 1).permute(0, 3, 1, 2)

    for ep in range(args.epochs):
        net.train()
        for it, b in enumerate(dl_tr):
            pred = b['pred_scaled'].to(device)  # B H W 3
            Ic   = b['ic_scaled'].to(device)    # B H W 3
            Mfo  = b['mfo'].to(device)          # B H W 1

            xin = torch.cat([pred, Ic, Mfo * 2 - 1], dim=-1).permute(0, 3, 1, 2)
            out = net(xin)

            Ic255 = (Ic + 1.0) * 127.5
            Ig255 = (b['gt_img'].to(device) + 1.0) * 127.5
            Mfs01 = b['gt_mask'].to(device)

            loss, logs, aux = compute_losses(out, Ic255, Ig255, Mfs01)

            opt.zero_grad()
            loss.backward()
            opt.step()

            writer.add_scalar('train/loss', loss.item(), gs)
            for k, v in logs.items():
                writer.add_scalar(f'train/{k}', v.item(), gs)

            if gs % args.log_img_every == 0:
                pred255 = ((pred + 1.0) * 127.5).detach().cpu()
                writer.add_images('train/Ic',   to_tb(Ic255.detach().cpu())[:args.vis_n], gs)
                writer.add_images('train/Pred', to_tb(pred255)[:args.vis_n], gs)
                writer.add_images('train/Adj',  to_tb(aux['adj255'].detach().cpu())[:args.vis_n], gs)
                writer.add_images('train/Comp', to_tb(aux['Ipp'].detach().cpu())[:args.vis_n], gs)
                writer.add_images('train/Alpha', aux['alpha'].permute(0, 3, 1, 2)[:args.vis_n], gs)

            gs += 1

        # ---------- Validation ----------
        net.eval()
        vloss = 0.0
        n = 0
        with torch.no_grad():
            for vi, b in enumerate(dl_va):
                pred = b['pred_scaled'].to(device)
                Ic   = b['ic_scaled'].to(device)
                Mfo  = b['mfo'].to(device)

                xin = torch.cat([pred, Ic, Mfo * 2 - 1], dim=-1).permute(0, 3, 1, 2)
                out = net(xin)

                Ic255 = (Ic + 1.0) * 127.5
                Ig255 = (b['gt_img'].to(device) + 1.0) * 127.5
                Mfs01 = b['gt_mask'].to(device)

                loss, logs, aux = compute_losses(out, Ic255, Ig255, Mfs01)
                vloss += loss.item()
                n += 1

                if vi == 0:
                    pred255 = ((pred + 1.0) * 127.5).detach().cpu()
                    writer.add_images('val/Ic',   to_tb(Ic255.detach().cpu())[:args.vis_n], ep)
                    writer.add_images('val/Pred', to_tb(pred255)[:args.vis_n], ep)
                    writer.add_images('val/Adj',  to_tb(aux['adj255'].detach().cpu())[:args.vis_n], ep)
                    writer.add_images('val/Comp', to_tb(aux['Ipp'].detach().cpu())[:args.vis_n], ep)
                    writer.add_images('val/Alpha', aux['alpha'].permute(0, 3, 1, 2)[:args.vis_n], ep)

        vloss /= max(n, 1)
        writer.add_scalar('val/loss', vloss, ep)

        scheduler.step(vloss)
        writer.add_scalar('train/lr', opt.param_groups[0]['lr'], ep)

        print(f"[E{ep+1}] val_loss={vloss:.4f} | best={best:.4f}")

        if vloss < best:
            best = vloss
            ck = os.path.join(args.ckpt_dir, 'shadow_pp_best.pth')
            torch.save({'net': net.state_dict(), 'args': vars(args)}, ck)
            print(f"  ↳ saved best checkpoint: {ck}")

        if args.save_every > 0 and (ep + 1) % args.save_every == 0:
            snap = os.path.join(args.ckpt_dir, f"shadow_pp_e{ep+1:03d}.pth")
            torch.save({'net': net.state_dict(), 'args': vars(args)}, snap)
            print(f"  ↳ snapshot saved: {snap}")

    writer.close()
    print("Training finished.")


# =========================================================
# Inference: post-process any result_root/gen_result & gen_mask
# =========================================================

def infer(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Infer] device = {device}")

    ck = torch.load(args.checkpoint, map_location='cpu')
    net = UNetSmall(7, 64).to(device)
    net.load_state_dict(ck['net'])
    net.eval()

    gendir  = os.path.join(args.result_root, 'gen_result')
    maskdir = os.path.join(args.result_root, 'gen_mask')
    assert os.path.isdir(gendir) and os.path.isdir(maskdir), \
        "缺少 gen_result 或 gen_mask 目录"

    # Try to find Ic / Mfo in result_root first; fall back to dataroot if missing
    ic_dir_rd  = os.path.join(args.result_root, 'gt_shadowfree_img')
    mfo_dir_rd = os.path.join(args.result_root, 'gt_object_mask')
    ic_dir_dr  = os.path.join(args.dataroot, 'shadowfree_imgs') if args.dataroot else None
    mfo_dir_dr = os.path.join(args.dataroot, 'object_masks')    if args.dataroot else None

    out_img = os.path.join(args.result_root, 'pp_result_pt1')
    out_msk = os.path.join(args.result_root, 'pp_mask_pt1')
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_msk, exist_ok=True)

    gen_names  = sorted([n for n in os.listdir(gendir)
                         if n.lower().endswith(('.jpg', '.jpeg', '.png'))])
    mask_names = set([n for n in os.listdir(maskdir)
                      if n.lower().endswith(('.jpg', '.jpeg', '.png'))])
    names = [n for n in gen_names if n in mask_names]
    if not names:
        raise RuntimeError("gen_result 与 gen_mask 没有同名文件，无法推理。")

    for nm in names:
        pred = imread_rgb(os.path.join(gendir, nm), (args.size, args.size)).astype(np.float32)
        pmk  = imread_gray(os.path.join(maskdir, nm), (args.size, args.size)).astype(np.uint8)

        # Prefer Ic / Mfo from result_root, then fall back to dataroot
        ic_path  = os.path.join(ic_dir_rd, nm) if os.path.isdir(ic_dir_rd)  else None
        mfo_path = os.path.join(mfo_dir_rd, nm) if os.path.isdir(mfo_dir_rd) else None
        if (not ic_path or not os.path.exists(ic_path)) and ic_dir_dr:
            ic_path = os.path.join(ic_dir_dr, nm)
        if (not mfo_path or not os.path.exists(mfo_path)) and mfo_dir_dr:
            mfo_path = os.path.join(mfo_dir_dr, nm)

        if not (ic_path and os.path.exists(ic_path)):
            print(f"[WARN] 找不到 Ic（shadowfree）: {nm}，跳过")
            continue
        if not (mfo_path and os.path.exists(mfo_path)):
            print(f"[WARN] 找不到 Mfo（object mask）: {nm}，用全 0")
            Mfo = np.zeros((args.size, args.size), np.uint8)
        else:
            Mfo = imread_gray(mfo_path, (args.size, args.size))

        Ic = imread_rgb(ic_path, (args.size, args.size)).astype(np.float32)

        # Step-A: use the predicted mask for color alignment (slightly different from training)
        predA = linear_align_nonshadow(pred, Ic, pmk)
        if args.shadow_color_fix:
            predA = color_fix_without_brightening(predA, pred)

        pred_scaled = (predA / 127.5) - 1.0
        ic_scaled   = (Ic   / 127.5) - 1.0
        mfo01       = (Mfo.astype(np.float32) / 255.0)[..., None]

        xin = np.concatenate([pred_scaled, ic_scaled, mfo01 * 2 - 1], axis=-1)
        xin = torch.from_numpy(xin).permute(2, 0, 1).unsqueeze(0).float().to(device)

        with torch.no_grad():
            out   = net(xin)
            alpha = torch.sigmoid(out[:, 3:4]).squeeze(0).squeeze(0).cpu().numpy()
            adj   = torch.tanh(out[:, :3]).squeeze(0).permute(1, 2, 0).cpu().numpy()
            adj255 = (adj + 1.0) * 127.5
            comp   = adj255 * alpha[..., None] + Ic * (1.0 - alpha[..., None])

        imsave(os.path.join(out_img, nm), np.clip(comp, 0, 255))
        imsave(os.path.join(out_msk, nm), (alpha > 0.5).astype(np.uint8) * 255)

    print(f"Done. Saved to:\n  {out_img}\n  {out_msk}")


# =========================================================
# CLI
# =========================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train', 'infer'], required=True)
    ap.add_argument('--size', type=int, default=256)

    # Training-related
    ap.add_argument('--dataroot', type=str, default='desobav2',                            ##
                    help='包含 TrainLabel.txt, shadow_imgs 等的根目录')
    ap.add_argument('--train_result_root', type=str, default='results_trainpost_668_best',  ##
                    help='主模型在 TrainLabel 上预测并挑 best 后的目录')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=18)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--split_ratio', type=float, default=0.9,
                    help='train/val 划分比例（在 TrainLabel 内部划分）')
    ap.add_argument('--ckpt_dir', type=str, default='ckpts_ppt')
    ap.add_argument('--logdir', type=str, default='runs/ppt')
    ap.add_argument('--log_img_every', type=int, default=200)
    ap.add_argument('--vis_n', type=int, default=4)
    ap.add_argument('--save_every', type=int, default=5,
                    help='每隔多少个 epoch 额外保存一次权重；0 表示只保存最优')
    ap.add_argument('--log_with_date', action='store_true',
                    help='TensorBoard 日志目录追加日期时间')
    ap.add_argument('--plateau_patience', type=int, default=3,
                    help='ReduceLROnPlateau 忍耐 epoch 数')
    ap.add_argument('--plateau_factor', type=float, default=0.5,
                    help='学习率衰减倍数')
    ap.add_argument('--min_lr', type=float, default=1e-6,
                    help='学习率下限')

    # Inference-related
    ap.add_argument('--result_root', type=str, default='results_vcbinner_autodl675',             ##
                    help='需要做后处理的结果目录（里面有 gen_result & gen_mask）')
    ap.add_argument('--checkpoint', type=str, default='ckpts_ppt/shadow_pp_best.pth')  ##
    ap.add_argument('--shadow_color_fix', action='store_true',
                    help='推理时是否启用额外亮度修正')

    args = ap.parse_args()

    if args.mode == 'train':
        if not args.dataroot or not args.train_result_root:
            raise SystemExit("训练模式必须指定 --dataroot 和 --train_result_root")
        train(args)
    else:
        if not args.result_root:
            raise SystemExit("推理模式必须指定 --result_root")
        infer(args)


if __name__ == '__main__':
    main()

# train
# CUDA_VISIBLE_DEVICES=2 python p_trainpreimg.py --mode train --log_with_date
# test
# CUDA_VISIBLE_DEVICES=3 python p_trainpreimg.py --mode infer --shadow_color_fix   pt
# CUDA_VISIBLE_DEVICES=3 python p_trainpreimg.py --mode infer    pt1
# epoch=60,best 57
