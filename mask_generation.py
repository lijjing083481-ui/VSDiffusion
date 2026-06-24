"""
mask_generation.py

PyTorch Lightning version for shadow mask generation training.
- Uses CSCA (Channel-Spatial Cross-Attention) at low scales (s4, s3).
- Dataset layout (data_root):
    shadowfree_imgs/, object_masks/, background_shadow_masks/, shadow_masks/, shadow_imgs/ (optional)
- Usage:
  # Use a specific GPU
  python mask_generation.py --data_root /path/to/data --phase train --gpus 0,1 --strategy ddp
  # Or use an environment variable
  CUDA_VISIBLE_DEVICES=0,1 python mask_generation.py --data_root /path/to/data --phase train --gpus 2 --strategy ddp
"""

import os
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger

import matplotlib.pyplot as plt
from torchvision.utils import save_image
from PIL import Image

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

# -------------------------
# Dataset
# -------------------------
class ShadowDataset(Dataset):
    def __init__(self, data_root, split="train", img_size=256, augment=False, use_shadow_img=False):
        self.data_root = data_root
        self.split = split
        self.img_size = img_size
        self.augment = augment
        self.use_shadow_img = use_shadow_img
        
        # Select the correct label filename based on the split argument
        if split == "train":
            list_file = "TrainLabelnew.txt"
        elif split == "val":
            list_file = "ValLabel.txt"
        elif split == "test":
            list_file = "TestLabel.txt"
        else:
            list_file = f"{split}.txt"
            
        list_path = os.path.join(self.data_root, list_file)

        if os.path.exists(list_path):
            with open(list_path, "r") as f:
                self.items = []
                for line in f:
                    line = line.strip()
                    if line:
                        filename = os.path.splitext(line)[0]
                        #filename = os.path.splitext(os.path.basename(line))[0]
                        self.items.append(filename)
            print(f"Loaded {len(self.items)} items from {list_path}")

    def __len__(self):
        return len(self.items)

    def _load(self, path, size, gray=False):
        if not os.path.exists(path):
            return np.zeros((size, size), dtype=np.uint8) if gray else np.zeros((size, size, 3), dtype=np.uint8)
        im = cv2.imread(path, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
        if im is None:
            return np.zeros((size, size), dtype=np.uint8) if gray else np.zeros((size, size, 3), dtype=np.uint8)
        if not gray:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_NEAREST if gray else cv2.INTER_LINEAR)
        return im

    def __getitem__(self, idx):
        name = self.items[idx]
        def fpath(sub):
            base = os.path.join(self.data_root, sub)
            for ext in ('.jpg','.png','.jpeg'):
                p = os.path.join(base, name + ext)
                if os.path.exists(p): return p
            return os.path.join(base, name + '.jpg')
        sf = fpath("shadowfree_imgs")
        obj = fpath("object_masks")
        bsh = fpath("background_shadow_masks")
        sm  = fpath("shadow_masks")
        sim = fpath("shadow_imgs")

        Ic = self._load(sf, self.img_size, gray=False)
        Mfo = self._load(obj, self.img_size, gray=True)
        Mbs = self._load(bsh, self.img_size, gray=True)
        shadow_mask = self._load(sm, self.img_size, gray=True)
        shadow_img = self._load(sim, self.img_size, gray=False)

        if self.augment and np.random.rand() < 0.5:
            Ic = np.fliplr(Ic).copy()
            Mfo = np.fliplr(Mfo).copy()
            Mbs = np.fliplr(Mbs).copy()
            shadow_mask = np.fliplr(shadow_mask).copy()
            shadow_img = np.fliplr(shadow_img).copy()

        # to tensors
        Ic_t = torch.from_numpy(Ic.astype(np.float32) / 255.0).permute(2,0,1).contiguous()
        Mfo_t = torch.from_numpy((Mfo.astype(np.float32) / 255.0)).unsqueeze(0).contiguous()
        Mbs_t = torch.from_numpy((Mbs.astype(np.float32) / 255.0)).unsqueeze(0).contiguous()
        mask_t = torch.from_numpy((shadow_mask.astype(np.float32) / 255.0)).unsqueeze(0).contiguous()

        sample = {"Ic": Ic_t, "Mfo": Mfo_t, "Mbs": Mbs_t, "shadow_mask": mask_t, "name": name}
        if self.use_shadow_img:
            sim_t = torch.from_numpy((shadow_img.astype(np.float32)/127.5 - 1.0)).permute(2,0,1).contiguous()
            sample["shadow_img"] = sim_t
        return sample

# -------------------------
# Simple building blocks
# -------------------------
def conv3x3(in_c, out_c):
    return nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=True)

class BasicConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(conv3x3(in_c, out_c), nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)

# -------------------------
# CSCA (channel+spatial attention), used only at low scales s4 (512) and s3 (256)
# -------------------------
class CSCA(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        inter = max(1, channels // reduction) # Intermediate channel count = input channel count / reduction    # Recommended range: 8-16
        self.inter = inter
        self.proj_f = nn.Conv2d(channels, inter, 1, bias=False)
        self.proj_b = nn.Conv2d(channels, inter, 1, bias=False)
        self.restore = nn.Conv2d(inter, channels, 1, bias=False)
        self.gamma1 = nn.Parameter(torch.zeros(1))
        self.gamma2 = nn.Parameter(torch.zeros(1))

    def forward(self, xf, xb):
        # xf, xb: (B,C,H,W) -> project to inter
        B, C, H, W = xf.shape
        N = H * W
        Ff = self.proj_f(xf)   # (B,inter,H,W)
        Fb = self.proj_b(xb)
        Ff_r = Ff.view(B, self.inter, N).permute(0,2,1)  # (B,N,inter)
        Fb_r = Fb.view(B, self.inter, N).permute(0,2,1)

        # channel cross-attention A: (B,inter,inter)
        A = torch.bmm(Ff_r.permute(0,2,1), Fb_r) / (self.inter ** 0.5)
        A = F.softmax(A, dim=-1)
        XrbA = torch.bmm(Fb_r, A).permute(0,2,1).contiguous().view(B, self.inter, H, W)
        XrbA = self.restore(XrbA)
        X_b2 = xf + self.gamma1 * XrbA

        # spatial cross-attention B: (B,N,N)
        Fb2 = self.proj_b(X_b2)
        Fb2_r = Fb2.view(B, self.inter, N).permute(0,2,1)
        Bmat = torch.bmm(Ff_r, Fb2_r.permute(0,2,1)) / (self.inter ** 0.5)
        Bmat = F.softmax(Bmat, dim=-1)
        BX = torch.bmm(Bmat, Fb2_r).permute(0,2,1).contiguous().view(B, self.inter, H, W)
        BX = self.restore(BX)
        out = X_b2 + self.gamma2 * BX
        return out

# -------------------------
# U-Net encoder/decoder consistent with your table
# -------------------------
class UNetEncoder(nn.Module):
    def __init__(self, in_ch=4):
        super().__init__()
        self.init = BasicConv(in_ch, 64)
        self.d1_1 = BasicConv(64,64); self.d1_2 = BasicConv(64,64); self.p1 = nn.MaxPool2d(2)
        self.d2_1 = BasicConv(64,128); self.d2_2 = BasicConv(128,128); self.p2 = nn.MaxPool2d(2)
        self.d3_1 = BasicConv(128,256); self.d3_2 = BasicConv(256,256); self.p3 = nn.MaxPool2d(2)
        self.d4_1 = BasicConv(256,512); self.d4_2 = BasicConv(512,512); self.p4 = nn.MaxPool2d(2)
        self.m1 = BasicConv(512,1024); self.m2 = BasicConv(1024,1024)

    def forward(self, x):
        x = self.init(x)
        x = self.d1_1(x); x = self.d1_2(x); s1 = x; x = self.p1(x)
        x = self.d2_1(x); x = self.d2_2(x); s2 = x; x = self.p2(x)
        x = self.d3_1(x); x = self.d3_2(x); s3 = x; x = self.p3(x)
        x = self.d4_1(x); x = self.d4_2(x); s4 = x; x = self.p4(x)
        x = self.m1(x); x = self.m2(x)
        return x, [s4, s3, s2, s1]

class UNetDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up4 = nn.ConvTranspose2d(1024,512,2,2); self.u4_1 = BasicConv(512+512,1024); self.u4_2 = BasicConv(1024,512)
        self.up3 = nn.ConvTranspose2d(512,256,2,2); self.u3_1 = BasicConv(256+256,512); self.u3_2 = BasicConv(512,512)
        self.up2 = nn.ConvTranspose2d(512,128,2,2); self.u2_1 = BasicConv(128+128,256); self.u2_2 = BasicConv(256,256)
        self.up1 = nn.ConvTranspose2d(256,64,2,2);  self.u1_1 = BasicConv(64+64,128);  self.u1_2 = BasicConv(128,128)
        self.u0_1 = BasicConv(128,64); self.u0_2 = BasicConv(64,64)
        self.out = nn.Conv2d(64,1,1)

    def forward(self, bott, skips):
        s4,s3,s2,s1 = skips
        x = self.up4(bott); x = torch.cat([x,s4], dim=1); x = self.u4_1(x); x = self.u4_2(x)
        x = self.up3(x); x = torch.cat([x,s3], dim=1); x = self.u3_1(x); x = self.u3_2(x)
        x = self.up2(x); x = torch.cat([x,s2], dim=1); x = self.u2_1(x); x = self.u2_2(x)
        x = self.up1(x); x = torch.cat([x,s1], dim=1); x = self.u1_1(x); x = self.u1_2(x)
        x = self.u0_1(x); x = self.u0_2(x); out = self.out(x)
        return out

# -------------------------
# UNet with CSCA at s4/s3
# -------------------------
class UNetWithFusion(nn.Module):
    def __init__(self, in_ch=4, cs_reduction=8):
        super().__init__()
        self.encoder_f = UNetEncoder(in_ch=in_ch)
        self.encoder_b = UNetEncoder(in_ch=in_ch)
        self.decoder = UNetDecoder()
        # CSCA at s4 (512) and s3 (256)
        self.cs4 = CSCA(512, reduction=cs_reduction)
        self.cs3 = CSCA(256, reduction=cs_reduction)
        # bottleneck projection
        self.bott_proj = nn.Conv2d(1024*2, 1024, 1, bias=False)

    def forward(self, xf_in, xb_in):
        # xf_in, xb_in: (B,4,H,W)
        bf, skips_f = self.encoder_f(xf_in)
        bb, skips_b = self.encoder_b(xb_in)
        # fuse s4, s3 via CSCA
        fs4 = self.cs4(skips_f[0], skips_b[0])
        fs3 = self.cs3(skips_f[1], skips_b[1])
        # light fusion on s2,s1
        fs2 = skips_f[2] + 0.5 * skips_b[2]
        fs1 = skips_f[3] + 0.5 * skips_b[3]
        fused_skips = [fs4, fs3, fs2, fs1]
        bott = torch.cat([bf, bb], dim=1)
        bott = self.bott_proj(bott)
        logits = self.decoder(bott, fused_skips)
        return logits

# -------------------------
# Losses & metrics
# -------------------------
def dice_loss(pred, target, eps=1e-6):
    num = 2 * (pred * target).sum(dim=(1,2,3))
    den = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + eps
    return (1.0 - num/den).mean()

def iou_metric(pred, target, thr=0.5, eps=1e-6):
    p = (pred > thr).float()
    t = (target > 0.5).float()
    inter = (p*t).sum(dim=(1,2,3))
    union = (p + t - p*t).sum(dim=(1,2,3))
    return ((inter+eps)/(union+eps)).mean().item()

def f1_metric(pred, target, thr=0.5, eps=1e-6):
    p = (pred>thr).float(); t=(target>0.5).float()
    tp = (p*t).sum(dim=(1,2,3))
    prec = (tp+eps)/(p.sum(dim=(1,2,3))+eps)
    rec = (tp+eps)/(t.sum(dim=(1,2,3))+eps)
    f1 = 2*prec*rec/(prec+rec+eps)
    return f1.mean().item()

def tv_loss(x):
    dh = torch.mean(torch.abs(x[:,:,1:,:] - x[:,:,:-1,:]))
    dw = torch.mean(torch.abs(x[:,:,:,1:] - x[:,:,:,:-1]))
    return dh + dw


### test directory output
class ShadowModel(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.save_hyperparameters(args)
        self.model = UNetWithFusion(in_ch=4, cs_reduction=args.cs_reduction)
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.test_output_dir = "test_results_mg4_4"  # Test output directory
        os.makedirs(self.test_output_dir, exist_ok=True)  

    def forward(self, xf, xb):
        return self.model(xf, xb)
    
    def training_step(self, batch, batch_idx):
        Ic = batch["Ic"]
        Mfo = batch["Mfo"]
        Mbs = batch["Mbs"]
        gt = batch["shadow_mask"]
        
        xf = torch.cat([Ic, Mfo], dim=1)
        xb = torch.cat([Ic, Mbs], dim=1)
        
        logits = self(xf, xb)
        pred = torch.sigmoid(logits)
        
        loss_bce = self.bce_loss(logits, gt)
        loss_dice = dice_loss(pred, gt)
        loss_tv = tv_loss(pred)
        loss = self.hparams.w_bce * loss_bce + self.hparams.w_dice * loss_dice + self.hparams.w_tv * loss_tv ## Total loss
        
        # composition optional (if shadow_img present)
        if self.hparams.use_comp and "shadow_img" in batch:
            sim = batch["shadow_img"]
            Ic_norm = Ic * 2.0 - 1.0
            comp_img = Ic_norm * (1.0 - self.hparams.comp_k * pred)
            loss_comp = F.l1_loss(comp_img, sim)
            loss += self.hparams.w_comp * loss_comp  
            
        self.log("train_loss", loss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        self.log("train_bce", loss_bce, logger=True, on_step=False, on_epoch=True)
        self.log("train_dice", loss_dice, logger=True, on_step=False, on_epoch=True)
        self.log("train_tv", loss_tv, logger=True, on_step=False, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):  #phase=test
        Ic = batch["Ic"]
        Mfo = batch["Mfo"]
        Mbs = batch["Mbs"]
        gt = batch["shadow_mask"]
        
        xf = torch.cat([Ic, Mfo], dim=1)
        xb = torch.cat([Ic, Mbs], dim=1)
        
        logits = self(xf, xb)
        pred = torch.sigmoid(logits)
        
        loss_bce = self.bce_loss(logits, gt)
        loss_dice = dice_loss(pred, gt)
        loss_tv = tv_loss(pred)
        loss = self.hparams.w_bce * loss_bce + self.hparams.w_dice * loss_dice + self.hparams.w_tv * loss_tv
        
        iou = iou_metric(pred, gt)
        f1 = f1_metric(pred, gt)
        
        self.log("val_loss", loss, prog_bar=True, logger=True, on_step=False, on_epoch=True)
        self.log("val_bce", loss_bce, logger=True, on_step=False, on_epoch=True)
        self.log("val_dice", loss_dice, logger=True, on_step=False, on_epoch=True)
        self.log("val_tv", loss_tv, logger=True, on_step=False, on_epoch=True)
        self.log("val_iou", iou, prog_bar=True, logger=True, on_step=False, on_epoch=True)
        self.log("val_f1", f1, logger=True, on_step=False, on_epoch=True)
        
        return {"val_loss": loss, "val_iou": iou, "val_f1": f1}
    

    def test_step(self, batch, batch_idx):
        Ic = batch["Ic"]
        Mfo = batch["Mfo"]
        Mbs = batch["Mbs"]
        gt = batch["shadow_mask"]
        names = batch["name"]  
        
        xf = torch.cat([Ic, Mfo], dim=1)
        xb = torch.cat([Ic, Mbs], dim=1)
        
        logits = self(xf, xb)
        pred = torch.sigmoid(logits)

        loss_bce = self.bce_loss(logits, gt)
        loss_dice = dice_loss(pred, gt)
        loss_tv = tv_loss(pred)
        loss = self.hparams.w_bce * loss_bce + self.hparams.w_dice * loss_dice + self.hparams.w_tv * loss_tv
        
        iou = iou_metric(pred, gt)
        f1 = f1_metric(pred, gt)

        self.log("test_loss", loss, prog_bar=True, logger=True, on_step=False, on_epoch=True)
        self.log("test_iou", iou, prog_bar=True, logger=True, on_step=False, on_epoch=True)
        self.log("test_f1", f1, logger=True, on_step=False, on_epoch=True)

        self.save_test_images(batch, batch_idx, pred, names)
        
        return {"test_loss": loss, "test_iou": iou, "test_f1": f1}
   

    def save_test_images(self, batch, batch_idx, pred, names):
        """Save test result images."""
        os.makedirs(self.test_output_dir, exist_ok=True)

        for i in range(len(names)):
            ic_image = batch["Ic"][i].cpu()
            gt_mask = batch["shadow_mask"][i].cpu()
            pred_mask = pred[i].cpu()

            binary_pred = (pred_mask > 0.5).float()

            images_to_save = [
                ic_image,        # Input image
                gt_mask,         # Ground-truth mask
                pred_mask,       # Predicted probability map
                binary_pred      # Binary predicted mask
            ]

            titles = ["Input", "Ground Truth", "Prediction", "Binary Prediction"]

            fig, axes = plt.subplots(2, 2, figsize=(10, 10))
            axes = axes.ravel()

            for j, (img, title) in enumerate(zip(images_to_save, titles)):
                if img.shape[0] == 1:
                    img_disp = img.squeeze(0).numpy()
                    axes[j].imshow(img_disp, cmap="gray", vmin=0, vmax=1)
                else:
                    img_disp = img.permute(1, 2, 0).numpy()
                    axes[j].imshow(img_disp)
                axes[j].set_title(title)
                axes[j].axis("off")

            image_name = f"{names[i]}_result.png"
            save_path = os.path.join(self.test_output_dir, image_name)
            plt.tight_layout()
            plt.savefig(save_path, bbox_inches="tight", dpi=150, transparent=False)
            plt.close(fig)

            mask_save_path = os.path.join(self.test_output_dir, f"{names[i]}.jpg")
            # binary_pred: tensor (1,H,W) or (H,W)
            mask_arr = binary_pred.squeeze().numpy()  # H,W, values 0 or 1
            mask_uint8 = (mask_arr * 255).astype(np.uint8)  # Convert to 0-255 uint8
            mask_rgb = np.stack([mask_uint8, mask_uint8, mask_uint8], axis=2)  # H,W,3
            Image.fromarray(mask_rgb, mode="RGB").save(mask_save_path)

            print(f"Saved results for {names[i]} to {save_path}")

        #- return self.validation_step(batch, batch_idx)
        return


    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-4)
        return optimizer


class ShadowDataModule(pl.LightningDataModule):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None  

    def setup(self, stage=None):
        # Use the correct split names
        self.train_dataset = ShadowDataset(
            self.args.data_root, 
            split="train", 
            img_size=self.args.img_size, 
            augment=True, 
            use_shadow_img=self.args.use_comp
        )
        self.val_dataset = ShadowDataset(
            self.args.data_root, 
            split="val",  # Use val instead of test
            img_size=self.args.img_size, 
            augment=False, 
            use_shadow_img=self.args.use_comp
        )
        ### Modify here
        # Add the test set
        self.test_dataset = ShadowDataset(
            self.args.data_root, 
            split="test",  # Use test as the test set
            img_size=self.args.img_size, 
            augment=False, 
            use_shadow_img=self.args.use_comp
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, 
            batch_size=self.args.batch_size, 
            shuffle=True,
            num_workers=self.args.num_workers, 
            pin_memory=torch.cuda.is_available()
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, 
            batch_size=self.args.batch_size, 
            shuffle=False,
            num_workers=self.args.num_workers, 
            pin_memory=torch.cuda.is_available()
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset, 
            batch_size=self.args.batch_size, 
            shuffle=False,
            num_workers=self.args.num_workers, 
            pin_memory=torch.cuda.is_available()
        )

# -------------------------
# Argument parser
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="/xx/xx/xx/desobav2")
    p.add_argument("--save_dir", type=str, default="./checkpoints_mg4_4/desobav2")  #
    p.add_argument("--phase", type=str, choices=["train","test"], default="train")
    p.add_argument("--epochs", type=int, default=50)  ###
    p.add_argument("--batch_size", type=int, default=4, help="per-GPU batch size") ###16
    p.add_argument("--img_size", type=int, default=256) ###
    p.add_argument("--lr", type=float, default=1e-4) ###
    p.add_argument("--num_workers", type=int, default=2) ###8
    p.add_argument("--cs_reduction", type=int, default=8)
    p.add_argument("--use_amp", action="store_true") # fp32  fp16
    p.add_argument("--use_comp", action="store_true")
    p.add_argument("--comp_k", type=float, default=0.7)
    p.add_argument("--w_comp", type=float, default=1.0)
    p.add_argument("--w_bce", type=float, default=1.0)
    p.add_argument("--w_dice", type=float, default=1.0)
    p.add_argument("--w_tv", type=float, default=0.1)
    p.add_argument("--resume", type=str, default="checkpoints_mg4_4/desobav2/best-epoch=35-val_iou=0.451.ckpt")           ##test
    p.add_argument("--print_freq", type=int, default=50)
    p.add_argument("--gpus", type=str, default="1", help="GPU devices to use (e.g., '0,1' or '0')")
    p.add_argument("--accelerator", type=str, default="gpu", help="Accelerator type")
    p.add_argument("--strategy", type=str, default="ddp", help="Distributed strategy")
    p.add_argument("--precision", type=int, default=32, help="16 or 32 for mixed precision")
    return p.parse_args()

# -------------------------
# Main
# -------------------------
def main():
    args = parse_args()
    
    # Create data module
    data_module = ShadowDataModule(args)
    
    # Create model
    if args.resume:
        model = ShadowModel.load_from_checkpoint(args.resume, args=args)
        print(f"Resumed from checkpoint: {args.resume}")
    else:
        model = ShadowModel(args)
    
    # Create callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.save_dir,
        filename="best-{epoch:02d}-{val_iou:.3f}",
        save_top_k=3,
        monitor="val_iou",
        mode="max"
    )
    
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    
    # Create logger
    logger = TensorBoardLogger(save_dir=args.save_dir, name="logs")
    
    # Determine if we need to use DDP strategy
    use_ddp = len(args.gpus.split(',')) > 1 if args.strategy == "ddp" else False
    
    # Create trainer
    trainer = Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.gpus,  
        strategy=args.strategy if use_ddp else None,
        precision=args.precision if args.use_amp else 32,
        callbacks=[checkpoint_callback, lr_monitor],
        logger=logger,
        log_every_n_steps=args.print_freq,
        check_val_every_n_epoch=1,
    )
    
    # Train or test
    if args.phase == "train":
        trainer.fit(model, data_module, ckpt_path=args.resume if args.resume else None)
    elif args.phase == "test":
        #trainer.test(model, data_module, ckpt_path=args.resume)
        test_results = trainer.test(model, data_module, ckpt_path=args.resume)
        # save test results to a text file
        results_file = os.path.join(args.save_dir, "test_results.txt")
        with open(results_file, "w") as f:
            f.write(f"Test results for {args.resume}\n")
            f.write("=" * 50 + "\n")
            for key, value in test_results[0].items():
                f.write(f"{key}: {value}\n")
        print(f"Test results saved to {results_file}")
    
    print("Training/Testing completed!")

if __name__ == "__main__":
    main()

# train
#python mask_generation.py --phase train --gpus 1

# test
#python mask_generation.py --phase test --resume checkpoints_mg3/desobav2/xx.ckpt --gpus 1
