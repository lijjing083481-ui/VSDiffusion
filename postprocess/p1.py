# pp_label_tb.py
# Training: still use TrainLabel.txt / (Val = later part of Train); inference: do not read labels, directly traverse result_dir/gen_result & gen_mask
import os, io, glob, random, argparse
from datetime import datetime
import numpy as np
from PIL import Image
# Pillow 10+ compatibility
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
from torch.optim.lr_scheduler import ReduceLROnPlateau   # <<< Added

# ---------- Basic I/O ----------
def imread_rgb(path, size=None):
    img = Image.open(path).convert('RGB')
    if size is not None: img = img.resize(size, Image.BILINEAR)
    return np.asarray(img, np.uint8)

def imread_gray(path, size=None):
    img = Image.open(path).convert('L')
    if size is not None: img = img.resize(size, Image.NEAREST)
    return np.asarray(img, np.uint8)

def imsave(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)

def _jpeg(arr, q):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='JPEG', quality=q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert('RGB'), np.uint8)

def color_perturb(arr):
    x = arr.astype(np.float32) / 255.0
    s = np.random.uniform(0.85, 1.15, (1,1,3))
    b = np.random.uniform(-0.04, 0.04, (1,1,3))
    x = np.clip(x*s + b, 0, 1)
    gamma = np.random.uniform(0.9, 1.1)
    x = np.clip(x**gamma, 0, 1)
    x = (x*255).astype(np.uint8)
    if random.random() < 0.7:
        x = _jpeg(x, random.randint(60,95))
    if random.random() < 0.3:
        noise = np.random.normal(0, 2.0, x.shape).astype(np.float32)
        x = np.clip(x.astype(np.float32)+noise, 0, 255).astype(np.uint8)
    return x

# ---------- Step-A: linear alignment on "non-shadow" regions only ----------
def linear_align_nonshadow(pred_255, ic_255, mask_255):
    if mask_255.ndim == 3: mask_255 = mask_255[...,0]
    pred = pred_255.astype(np.float32)
    ic   = ic_255.astype(np.float32)
    ns = 1.0 - (mask_255.astype(np.float32)/255.0)
    if ns.sum() < 1: return pred
    X = (pred/255.0)[ns>0.5]
    Y = (ic  /255.0)[ns>0.5]
    if X.size==0 or Y.size==0: return pred
    mx, my = X.mean(0), Y.mean(0)
    varx = ((X-mx)**2).mean(0) + 1e-8
    cov  = ((X-mx)*(Y-my)).mean(0)
    s = cov/varx
    b = my - s*mx
    Q = np.clip((pred/255.0)*s + b, 0, 1) * 255.0
    ns3 = ns[...,None]
    return (Q*ns3 + pred*(1.0-ns3)).astype(np.float32)

def color_fix_without_brightening(pred_aligned, pred_raw):
    Yp = 0.2126*pred_aligned[...,0] + 0.7152*pred_aligned[...,1] + 0.0722*pred_aligned[...,2]
    Yr = 0.2126*pred_raw    [...,0] + 0.7152*pred_raw    [...,1] + 0.0722*pred_raw    [...,2]
    scale = (Yr / (Yp + 1e-6))[...,None]
    return np.clip(pred_aligned * scale, 0, 255).astype(np.float32)

# ---------- Label loading (training only) ----------
def read_names(dataroot, split):
    txt = 'TrainLabel.txt' if split=='train' else 'TestLabel.txt'
    with open(os.path.join(dataroot, txt), 'r') as f:
        names = [ln.strip() for ln in f if ln.strip()]
    names = [n if n.lower().endswith('.jpg') else n+'.png' for n in names]
    return names

# ---------- Training dataset ----------
class PPDatasetTrain(Dataset):
    def __init__(self, dataroot, size=256, split='train', split_ratio=0.9):
        self.root = dataroot
        self.size = (size, size)
        all_names = read_names(dataroot, 'train')
        k = int(len(all_names)*split_ratio)
        self.names = all_names[:k] if split=='train' else all_names[k:]
        self.dir_Ig  = 'shadow_imgs'
        self.dir_Ic  = 'shadowfree_imgs'
        self.dir_Mfs = 'shadow_masks'
        self.dir_Mfo = 'object_masks'
    def __len__(self): return len(self.names)
    def __getitem__(self, idx):
        nm = self.names[idx]
        Ig  = imread_rgb(os.path.join(self.root,self.dir_Ig ,nm), self.size)
        Ic  = imread_rgb(os.path.join(self.root,self.dir_Ic ,nm), self.size)
        Mfs = imread_gray(os.path.join(self.root,self.dir_Mfs,nm), self.size)
        mfo_path = os.path.join(self.root,'object_masks',nm)
        Mfo = imread_gray(mfo_path, self.size) if os.path.exists(mfo_path) else np.zeros(self.size, np.uint8)
        Ip  = color_perturb(Ig)
        IpA = linear_align_nonshadow(Ip, Ic, Mfs)
        pred_scaled = (IpA.astype(np.float32)/127.5) - 1.0
        ic_scaled   = (Ic.astype(np.float32)/127.5)  - 1.0
        mfo01       = (Mfo.astype(np.float32)/255.0)[...,None]
        gt_img      = (Ig.astype(np.float32)/127.5)  - 1.0
        gt_mask01   = (Mfs.astype(np.float32)/255.0)[...,None]
        return {
            'pred_scaled': torch.from_numpy(pred_scaled).float(),
            'ic_scaled'  : torch.from_numpy(ic_scaled  ).float(),
            'mfo'        : torch.from_numpy(mfo01      ).float(),
            'gt_img'     : torch.from_numpy(gt_img     ).float(),
            'gt_mask'    : torch.from_numpy(gt_mask01  ).float(),
            'name'       : nm
        }

# ---------- Small U-Net ----------
class DoubleConv(nn.Module):
    def __init__(self,in_c,out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c,out_c,3,padding=1), nn.BatchNorm2d(out_c), nn.ReLU(True),
            nn.Conv2d(out_c,out_c,3,padding=1), nn.BatchNorm2d(out_c), nn.ReLU(True),
        )
    def forward(self,x): return self.block(x)

class UNetSmall(nn.Module):
    def __init__(self,in_ch=7,base=64):
        super().__init__()
        self.d1=DoubleConv(in_ch,base)
        self.p = nn.MaxPool2d(2)
        self.d2=DoubleConv(base,base*2)
        self.d3=DoubleConv(base*2,base*4)
        self.u2=nn.ConvTranspose2d(base*4,base*2,2,2)
        self.c2=DoubleConv(base*4,base*2)
        self.u1=nn.ConvTranspose2d(base*2,base,2,2)
        self.c1=DoubleConv(base*2,base)
        self.out=nn.Conv2d(base,4,1)
    def forward(self,x):
        x1=self.d1(x)
        x2=self.d2(self.p(x1))
        x3=self.d3(self.p(x2))
        u2=self.u2(x3); u2=torch.cat([u2,x2],1); u2=self.c2(u2)
        u1=self.u1(u2); u1=torch.cat([u1,x1],1); u1=self.c1(u1)
        return self.out(u1)

# ---------- Losses ----------
def compute_losses(out, Ic255, Ig255, Mfs01):
    logit = out[:,3:4].permute(0,2,3,1)
    adj   = torch.tanh(out[:,:3]).permute(0,2,3,1)
    alpha = torch.sigmoid(logit)
    adj255= (adj+1)*127.5
    bce = nn.BCEWithLogitsLoss()
    L_mask = bce(logit, Mfs01)
    dx = torch.abs(logit[:,:,1:,:]-logit[:,:,:-1,:]).mean()
    dy = torch.abs(logit[:,1:,:,:]-logit[:,:-1,:,:]).mean()
    L_edge = dx+dy
    L1 = nn.L1Loss(reduction='none')
    L_shadow = (L1(adj255, Ig255)*Mfs01).mean()
    L_nonshadow = (L1(adj255, Ic255)*(1.0-Mfs01)).mean()
    Ipp = adj255*alpha + Ic255*(1.0-alpha)
    L_comp = torch.abs(Ipp - Ig255).mean()
    def luma(x): return 0.2126*x[...,0:1]+0.7152*x[...,1:2]+0.0722*x[...,2:3]
    L_luma = (torch.abs(luma(adj255)-luma(Ig255))*Mfs01).mean()
    loss = 1.0*L_mask + 0.2*L_edge + 1.0*L_shadow + 0.5*L_nonshadow + 0.5*L_comp + 0.2*L_luma
    logs = {'L_mask':L_mask,'L_edge':L_edge,'L_shadow':L_shadow,'L_nonshadow':L_nonshadow,'L_comp':L_comp,'L_luma':L_luma}
    aux  = {'alpha':alpha,'adj255':adj255,'Ipp':Ipp}
    return loss, logs, aux

# ---------- Training (with TensorBoard + Plateau LR) ----------
def train(args):
    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
    net = UNetSmall(7,64).to(device)
    ds_tr = PPDatasetTrain(args.dataroot, args.size, 'train')
    ds_va = PPDatasetTrain(args.dataroot, args.size, 'val')
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=2)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    # <<< Added: ReduceLROnPlateau scheduler
    scheduler = ReduceLROnPlateau(
        opt, mode='min',
        factor=args.plateau_factor,     # Decay factor when there is no improvement
        patience=args.plateau_patience, # Number of patience epochs
        threshold=1e-4,
        cooldown=0,
        min_lr=args.min_lr,
        verbose=True
    )
    # >>>

    os.makedirs(args.ckpt_dir, exist_ok=True)
    logdir = args.logdir
    if args.log_with_date:
        logdir = os.path.join(args.logdir, datetime.now().strftime('%Y%m%d-%H%M%S'))
    writer = SummaryWriter(logdir)
    print(f"[TensorBoard] logdir = {logdir}")

    best = 1e9; gs = 0
    def to_tb(x255_bhwc): return torch.clamp(x255_bhwc/255.0,0,1).permute(0,3,1,2)

    for ep in range(args.epochs):
        net.train()
        for it,b in enumerate(dl_tr):
            pred=b['pred_scaled'].to(device); Ic=b['ic_scaled'].to(device); Mfo=b['mfo'].to(device)
            x=torch.cat([pred, Ic, Mfo*2-1], dim=-1).permute(0,3,1,2)
            out=net(x)
            Ic255=((Ic+1)*127.5); Ig255=((b['gt_img'].to(device)+1)*127.5); Mfs01=b['gt_mask'].to(device)
            loss, logs, aux = compute_losses(out, Ic255, Ig255, Mfs01)
            opt.zero_grad(); loss.backward(); opt.step()

            writer.add_scalar('train/loss', loss.item(), gs)
            for k,v in logs.items(): writer.add_scalar(f'train/{k}', v.item(), gs)
            if gs % args.log_img_every == 0:
                pred255=((pred+1)*127.5).detach().cpu()
                writer.add_images('train/Ic',   to_tb(Ic255.detach().cpu())[:args.vis_n], gs)
                writer.add_images('train/Pred', to_tb(pred255)[:args.vis_n], gs)
                writer.add_images('train/Adj',  to_tb(aux['adj255'].detach().cpu())[:args.vis_n], gs)
                writer.add_images('train/Comp', to_tb(aux['Ipp'].detach().cpu())[:args.vis_n], gs)
                writer.add_images('train/Alpha', aux['alpha'].permute(0,3,1,2)[:args.vis_n], gs)
            gs += 1

        # Validation
        net.eval(); vloss=0.0; n=0
        with torch.no_grad():
            for vi,b in enumerate(dl_va):
                pred=b['pred_scaled'].to(device); Ic=b['ic_scaled'].to(device); Mfo=b['mfo'].to(device)
                x=torch.cat([pred, Ic, Mfo*2-1], dim=-1).permute(0,3,1,2)
                out=net(x)
                Ic255=((Ic+1)*127.5); Ig255=((b['gt_img'].to(device)+1)*127.5); Mfs01=b['gt_mask'].to(device)
                loss, logs, aux = compute_losses(out, Ic255, Ig255, Mfs01)
                vloss += loss.item(); n+=1
                if vi==0:
                    pred255=((pred+1)*127.5).detach().cpu()
                    writer.add_images('val/Ic',   to_tb(Ic255.detach().cpu())[:args.vis_n], ep)
                    writer.add_images('val/Pred', to_tb(pred255)[:args.vis_n], ep)
                    writer.add_images('val/Adj',  to_tb(aux['adj255'].detach().cpu())[:args.vis_n], ep)
                    writer.add_images('val/Comp', to_tb(aux['Ipp'].detach().cpu())[:args.vis_n], ep)
                    writer.add_images('val/Alpha', aux['alpha'].permute(0,3,1,2)[:args.vis_n], ep)
        vloss/=max(n,1)
        writer.add_scalar('val/loss', vloss, ep)

        # <<< Added: adjust the learning rate using validation loss and log it to TB
        scheduler.step(vloss)
        writer.add_scalar('train/lr', opt.param_groups[0]['lr'], ep)
        # >>>

        print(f"[E{ep+1}] val_loss={vloss:.4f} | best={best:.4f}")
        if vloss<best:
            best=vloss
            ck=os.path.join(args.ckpt_dir,'shadow_pp_best.pth')
            torch.save({'net':net.state_dict(),'args':vars(args)}, ck)
            print(f"  ↳ saved: {ck}")

        if args.save_every > 0 and (ep + 1) % args.save_every == 0:
            snap_path = os.path.join(args.ckpt_dir, f"shadow_pp_e{ep+1:03d}.pth")
            torch.save({'net': net.state_dict(), 'args': vars(args)}, snap_path)
            print(f"  ↳ snapshot saved: {snap_path}")

    writer.close()

# ---------- Inference: directly traverse result_dir/gen_result & gen_mask ----------
def infer(args):
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(args.checkpoint, map_location='cpu')
    net = UNetSmall(7,64).to(device); net.load_state_dict(ck['net']); net.eval()

    gendir  = os.path.join(args.result_dir, 'gen_result')
    maskdir = os.path.join(args.result_dir, 'gen_mask')
    assert os.path.isdir(gendir) and os.path.isdir(maskdir), "缺少 gen_result 或 gen_mask 目录"

    ic_dir_rd  = os.path.join(args.result_dir, 'gt_shadowfree_img')
    mfo_dir_rd = os.path.join(args.result_dir, 'gt_object_mask')
    ic_dir_dr  = os.path.join(args.dataroot, 'shadowfree_imgs') if args.dataroot else None
    mfo_dir_dr = os.path.join(args.dataroot, 'object_masks')    if args.dataroot else None

    out_img = os.path.join(args.result_dir, 'pp_result_p1')
    out_msk = os.path.join(args.result_dir, 'pp_mask_p1')
    os.makedirs(out_img, exist_ok=True); os.makedirs(out_msk, exist_ok=True)

    gen_names = sorted([n for n in os.listdir(gendir) if n.lower().endswith(('.jpg','.jpeg','.png'))])
    mask_names= set([n for n in os.listdir(maskdir) if n.lower().endswith(('.jpg','.jpeg','.png'))])
    names = [n for n in gen_names if n in mask_names]
    if not names:
        raise RuntimeError("gen_result 与 gen_mask 没有同名文件，无法推理。")

    for nm in names:
        pred = imread_rgb(os.path.join(gendir, nm), (args.size,args.size)).astype(np.float32)
        pmk  = imread_gray(os.path.join(maskdir, nm), (args.size,args.size)).astype(np.uint8)

        ic_path  = os.path.join(ic_dir_rd,  nm) if os.path.isdir(ic_dir_rd)  else None
        mfo_path = os.path.join(mfo_dir_rd, nm) if os.path.isdir(mfo_dir_rd) else None
        if not (ic_path and os.path.exists(ic_path)) and ic_dir_dr:
            ic_path = os.path.join(ic_dir_dr, nm)
        if not (mfo_path and os.path.exists(mfo_path)) and mfo_dir_dr:
            mfo_path = os.path.join(mfo_dir_dr, nm)

        if not (ic_path and os.path.exists(ic_path)):
            print(f"[WARN] 找不到 Ic（shadowfree）: {nm}，跳过"); continue
        if not (mfo_path and os.path.exists(mfo_path)):
            print(f"[WARN] 找不到 Mfo（object mask）: {nm}，用全 0")
            Mfo = np.zeros((args.size,args.size), np.uint8)
        else:
            Mfo = imread_gray(mfo_path, (args.size,args.size))

        Ic = imread_rgb(ic_path, (args.size,args.size)).astype(np.float32)

        predA = linear_align_nonshadow(pred, Ic, pmk)
        if args.shadow_color_fix:
            predA = color_fix_without_brightening(predA, pred)

        pred_scaled = (predA/127.5 - 1.0)
        ic_scaled   = (Ic/127.5   - 1.0)
        mfo01       = (Mfo.astype(np.float32)/255.0)[...,None]
        xin = np.concatenate([pred_scaled, ic_scaled, mfo01*2-1], axis=-1)
        xin = torch.from_numpy(xin).permute(2,0,1).unsqueeze(0).float().to(device)

        with torch.no_grad():
            out = net(xin)
            alpha = torch.sigmoid(out[:,3:4]).squeeze(0).squeeze(0).cpu().numpy()
            adj   = torch.tanh(out[:,:3]).squeeze(0).permute(1,2,0).cpu().numpy()
            adj255= (adj+1.0)*127.5
            comp  = adj255*alpha[...,None] + Ic*(1.0-alpha[...,None])

        imsave(os.path.join(out_img, nm), np.clip(comp,0,255))
        imsave(os.path.join(out_msk, nm), (alpha>0.5).astype(np.uint8)*255)

    print(f"Done. Saved to:\n  {out_img}\n  {out_msk}")

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train','infer'], required=True)
    ap.add_argument('--size', type=int, default=256)

    # Training
    ap.add_argument('--dataroot', type=str, default='desobav2')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=18)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--ckpt_dir', type=str, default='ckpts_pp1')
    ap.add_argument('--logdir', type=str, default='runs/pp1')
    ap.add_argument('--log_img_every', type=int, default=200)
    ap.add_argument('--vis_n', type=int, default=4)
    ap.add_argument('--save_every', type=int, default=5, help='每隔多少个 epoch 额外保存一次权重；0 表示只保存最优')
    ap.add_argument('--log_with_date', action='store_true', help='TensorBoard 日志目录追加日期时间')

    # <<< Added: Plateau LR hyperparameters (simple and controllable)
    ap.add_argument('--plateau_patience', type=int, default=3, help='ReduceLROnPlateau 忍耐 epoch 数')
    ap.add_argument('--plateau_factor', type=float, default=0.5, help='学习率衰减倍数')
    ap.add_argument('--min_lr', type=float, default=1e-6, help='学习率下限')
    # >>>

    # Inference
    ap.add_argument('--result_dir', type=str, default='results_vcbinner_autodl675')
    ap.add_argument('--checkpoint', type=str, default='ckpts_pp1/shadow_pp_best.pth')
    ap.add_argument('--shadow_color_fix', action='store_true')
    args = ap.parse_args()

    if args.mode=='train':
        if not args.dataroot:
            raise SystemExit("训练模式必须指定 --dataroot（包含 TrainLabel.txt / 数据子目录）")
        train(args)
    else:
        infer(args)

if __name__ == '__main__':
    main()

# python p1.py --mode train --log_with_date
# python p1.py --mode infer
    
# tmux attach -t tt    best 58
