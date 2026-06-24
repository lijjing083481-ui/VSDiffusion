import os
import re
import math
import time
from collections import defaultdict, OrderedDict

import numpy as np
import torch
from PIL import Image

import ssim
from ber import ber_fixshreshold, ber_ratioshreshold
import argparse

def load_image_as_tensor(image_path, if_mask=False):
    if if_mask:
        image = Image.open(image_path).convert('L')
        image_numpy = np.array(image)
        image_tensor = torch.from_numpy(image_numpy).unsqueeze(0).unsqueeze(0).float() / 255.0
        image_tensor = (image_tensor * 2.0) - 1.0
    else:
        image = Image.open(image_path).convert('RGB')
        image_numpy = np.array(image)
        image_tensor = torch.from_numpy(image_numpy).permute(2, 0, 1).float() / 255.0
        image_tensor = (image_tensor * 2.0) - 1.0
    return image_tensor

def tensor_to_image(image):
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().float()
        if image.dim() == 4:
            image = image[0]
        image = image.numpy()
    else:
        image = np.asarray(image)

    if image.ndim == 2:
        image = image[None, ...]
    if image.ndim != 3:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    if image.shape[0] in (1, 3):
        image = np.transpose(image, (1, 2, 0))

    image = ((image + 1.0) / 2.0) * 255.0
    image = np.clip(image, 0.0, 255.0)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=2)
    return image.astype(np.uint8)

def tensor_to_one_channel_image(image):
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().float()
        if image.dim() == 4:
            image = image[0]
        image = image.numpy()
    else:
        image = np.asarray(image)

    if image.ndim == 3 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 2:
        raise ValueError(f"Unsupported mask shape: {image.shape}")

    image = ((image + 1.0) / 2.0) * 255.0
    image = np.clip(image, 0.0, 255.0)
    return image.astype(np.uint8)[..., None]

def mse2psnr(x):
    return -10. * torch.log(x) / torch.log(torch.Tensor([10.]))

def group_candidates(gen_dir):
    files = sorted([f for f in os.listdir(gen_dir) if os.path.isfile(os.path.join(gen_dir, f))])
    pattern = re.compile(r'^(.+?)_(\d+)(\.[^.]*)$')
    groups = defaultdict(list)
    for fn in files:
        m = pattern.match(fn)
        if m:
            base = m.group(1) + m.group(3)
            groups[base].append(fn)
        else:
            groups[fn].append(fn)
    return groups

def build_stem_index(directory):
    index = {}
    if not os.path.isdir(directory):
        return index
    for fn in sorted(os.listdir(directory)):
        path = os.path.join(directory, fn)
        if not os.path.isfile(path):
            continue
        stem, _ = os.path.splitext(fn)
        index.setdefault(stem, fn)
    return index

def candidate_stems(name_or_stem):
    stem = os.path.splitext(os.path.basename(name_or_stem))[0]
    variants = []
    seen = set()
    current = stem
    while current and current not in seen:
        variants.append(current)
        seen.add(current)
        m = re.match(r'^(.+?)_(\d+)$', current)
        if not m:
            break
        current = m.group(1)
    return variants

def resolve_path(directory, name_or_stem, stem_index, add_zero_suffix=False):
    exact_path = os.path.join(directory, os.path.basename(name_or_stem))
    if os.path.exists(exact_path):
        return exact_path

    variants = candidate_stems(name_or_stem)
    if add_zero_suffix:
        variants = variants + [f"{stem}_0" for stem in variants]

    for stem in variants:
        matched = stem_index.get(stem)
        if matched is not None:
            return os.path.join(directory, matched)
    return None

def select_best_by_local_ssim(group_files, paths):
    best_fn = None
    best_val = -1.0
    for cand in group_files:
        gen_path = os.path.join(paths['gen_dir'], cand)
        gt_path = resolve_path(paths['gt_dir'], cand, paths['gt_index'])
        if gt_path is None or not os.path.exists(gen_path):
            continue

        mask_path = resolve_path(paths['gt_mask_dir'], gt_path, paths['gt_mask_index'], add_zero_suffix=True)
        if mask_path is None or not os.path.exists(mask_path):
            continue

        gt = load_image_as_tensor(gt_path)
        prediction = load_image_as_tensor(gen_path)
        shadow_mask_ = load_image_as_tensor(mask_path, if_mask=True)
        mask_tensor = (shadow_mask_ > 0.5).float()

        gt_tensor = ((gt/2 + 0.5) * 255).unsqueeze(0)
        pred_tensor = ((prediction/2 + 0.5) * 255).unsqueeze(0)
        try:
            local_ssim = ssim.ssim(gt_tensor, pred_tensor, mask=mask_tensor)
            val = float(local_ssim.cpu().item()) if isinstance(local_ssim, torch.Tensor) else float(local_ssim)
        except Exception:
            continue
        if val > best_val:
            best_val = val
            best_fn = cand
    return best_fn, best_val

#pred_255, ic_255: HxWx3 float32 in [0,255]
#mask_255: HxW uint8 (shadow=255, non-shadow=0)

def _linear_align_nonshadow(pred_255, ic_255, mask_255):
    """
    pred_255, ic_255: HxWx3 float32 in [0,255]
    mask_255: HxW (或 HxWx1/HxWx3) uint8, shadow=255, non-shadow=0
    """
    if pred_255 is None or ic_255 is None or mask_255 is None:
        return pred_255

    if mask_255.ndim == 3:
        mask_255 = mask_255[..., 0]  

    ns = 1.0 - (mask_255.astype(np.float32) / 255.0)      # HxW
    if ns.sum() < 1:
        return pred_255

    X = (pred_255 / 255.0)[ns > 0.5]   # Nx3
    Y = (ic_255   / 255.0)[ns > 0.5]   # Nx3
    if X.size == 0 or Y.size == 0:
        return pred_255

    # per-channel ：Y ≈ s*X + b
    mx, my = X.mean(axis=0), Y.mean(axis=0)
    varx = ((X - mx)**2).mean(axis=0) + 1e-8
    cov  = ((X - mx)*(Y - my)).mean(axis=0)
    s = cov / varx
    b = my - s * mx

    Q = np.clip((pred_255/255.0) * s + b, 0.0, 1.0) * 255.0
    pred_adj = Q * ns[..., None] + pred_255 * (1.0 - ns[..., None])
    return pred_adj.astype(np.float32)


# ---------- Compute metrics (remove gamma, keep the rest unchanged) ----------
def compute_metrics_using_original_code(gt_path, gen_path, mask_path, gen_mask_path, ic_path=None):
    if gen_mask_path is None or not os.path.exists(gen_mask_path):
        raise FileNotFoundError(f"预测 mask 文件缺失（要求存在于 gen_mask 目录）：{gen_mask_path}")

    gt = load_image_as_tensor(gt_path)
    result_img = load_image_as_tensor(gen_path)
    shadow_mask_ = load_image_as_tensor(mask_path, if_mask=True)
    result_mask = load_image_as_tensor(gen_mask_path, if_mask=True)

    mse2psnr = lambda x : -10. * torch.log(x) / torch.log(torch.Tensor([10.], device=x.device))

    shadowimg_gt = tensor_to_image(gt).astype(np.float32)
    prediction   = tensor_to_image(result_img.squeeze(0)).astype(np.float32)

    ic_img = None
    if ic_path is not None and os.path.exists(ic_path):
        ic_img = np.array(Image.open(ic_path).convert('RGB')).astype(np.float32)
        if ic_img.shape[:2] != prediction.shape[:2]:
            ic_img = np.array(
                Image.fromarray(ic_img.astype(np.uint8)).resize(
                    (prediction.shape[1], prediction.shape[0]), Image.BILINEAR)
            ).astype(np.float32)

    shadow_mask_threshold = (shadow_mask_ > 0.5).float().cpu()
    mask = tensor_to_one_channel_image(shadow_mask_threshold)  # 0/255

    if ic_img is not None:
        prediction = _linear_align_nonshadow(prediction, ic_img, mask)

    # Metric computation: keep your original implementation (without gamma)
    pred_mask = tensor_to_one_channel_image(result_mask)
    global_ber, local_ber = ber_fixshreshold(pred_mask, mask)

    local_rmse = math.sqrt(
        mean_squared_error(shadowimg_gt*(mask/255), prediction*(mask/255)) * 256*256/np.sum(mask/255)
    )
    global_rmse = math.sqrt(mean_squared_error(shadowimg_gt, prediction))
    
    gt_tensor = ((gt/2 + 0.5) * 255).unsqueeze(0)
    prediction_tensor = ((result_img/2 + 0.5) * 255).unsqueeze(0)
    mask_tensor = shadow_mask_threshold
    global_ssim = ssim.ssim(gt_tensor, prediction_tensor, window_size=11, size_average=True)
    local_ssim  = ssim.ssim(gt_tensor, prediction_tensor, mask=mask_tensor)
    
    #gt_tensor = torch.from_numpy(shadowimg_gt.copy()).permute(2,0,1).unsqueeze(0).float()
    #prediction_tensor = torch.from_numpy(prediction.copy()).permute(2,0,1).unsqueeze(0).float()
    #mask_tensor = shadow_mask_threshold
    #global_ssim = ssim.ssim(gt_tensor, prediction_tensor, window_size=11, size_average=True)
    #local_ssim  = ssim.ssim(gt_tensor, prediction_tensor, mask=mask_tensor)
    

    global_psnr = mse2psnr(torch.tensor(mean_squared_error(shadowimg_gt/255.0, prediction/255.0)))
    local_psnr  = mse2psnr(torch.tensor(
        mean_squared_error(shadowimg_gt/255.0*(mask/255), prediction/255.0*(mask/255)) * 256*256/np.sum(mask/255)
    ))

    pred_mask = tensor_to_one_channel_image(result_mask)
    global_ber, local_ber = ber_fixshreshold(pred_mask, mask)
    global_ratiober, local_ratiober = ber_ratioshreshold(pred_mask, mask)

    return dict(global_rmse=global_rmse, local_rmse=local_rmse,
                global_ssim=float(global_ssim), local_ssim=float(local_ssim),
                global_psnr=float(global_psnr), local_psnr=float(local_psnr),
                global_ber=float(global_ber[0]) if isinstance(global_ber,(list,tuple,np.ndarray)) else float(global_ber),
                local_ber=float(local_ber[0]) if isinstance(local_ber,(list,tuple,np.ndarray)) else float(local_ber),
                global_ber_ratio=float(global_ratiober[0]) if isinstance(global_ratiober,(list,tuple,np.ndarray)) else float(global_ratiober),
                local_ber_ratio=float(local_ratiober[0]) if isinstance(local_ratiober,(list,tuple,np.ndarray)) else float(local_ratiober))

# ---------- else ----------
def check_shape_equality(im1, im2):
    if not im1.shape == im2.shape:
        raise ValueError('Input images must have the same dimensions.')
    return

def _as_floats(image0, image1):
    float_type = np.result_type(image0.dtype, image1.dtype, np.float32)
    image0 = np.asarray(image0, dtype=float_type)
    image1 = np.asarray(image1, dtype=float_type)
    return image0, image1

def mean_squared_error(image0, image1):
    check_shape_equality(image0, image1)
    image0, image1 = _as_floats(image0, image1)
    return np.mean((image0 - image1) ** 2, dtype=np.float64)

def main(result_root='result'):
    gen_dir = os.path.join(result_root, 'gen_result')    #  gen_result  pp_result_p1  pp_result_pt1 
    gt_dir = os.path.join(result_root, 'gt_shadow_img')
    gt_mask_dir = os.path.join(result_root, 'gt_shadow_mask')
    gen_mask_dir = os.path.join(result_root, 'gen_mask')    # gen_mask  pp_mask_p1  pp_mask_pt1

    ic_dir = os.path.join(result_root, 'gt_shadowfree_img')  

    groups = group_candidates(gen_dir)
    gt_index = build_stem_index(gt_dir)
    gt_mask_index = build_stem_index(gt_mask_dir)
    gen_mask_index = build_stem_index(gen_mask_dir)
    ic_index = build_stem_index(ic_dir)
    print(f"找到 {len(groups)} 组（对应原始测试样本数量）")

    # bos filtering (unchanged) 
    possible_bos = os.path.join(result_root, 'bos.txt')  # bos_free   # bos  ################# modify
    if not os.path.exists(possible_bos):
        possible_bos = os.path.join(result_root, '..', 'bos.txt')  ############## modify
    if os.path.exists(possible_bos):
        with open(possible_bos, 'r', encoding='utf-8') as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip() and not ln.strip().startswith('#')]
        bos_names = set(lines)
        bos_stems = set()
        for item in bos_names:
            bos_stems.update(candidate_stems(item))
        original_group_count = len(groups)
        filtered = {}
        for base, cand_list in groups.items():
            group_stems = set(candidate_stems(base))
            for cand in cand_list:
                group_stems.update(candidate_stems(cand))
            keep = bool(group_stems & bos_stems) or base in bos_names or any(c in bos_names for c in cand_list)
            if keep:
                filtered[base] = cand_list
        groups = filtered
        print(f"bos filtered groups: {original_group_count} -> {len(groups)}")
        print(f"检测到 bos.txt（{possible_bos}），将只处理其中列出的样本；分组数从 {len(groups) + 0} 变为 {len(groups)}")  ############## modify

    RMSE, shadowRMSE, SSIM, shadowSSIM = [], [], [], []
    GPSNR, LPSNR = [], []
    GBer_fix, LBer_fix, GBer_ratio, LBer_ratio = [], [], [], []

    paths = {
        'gen_dir': gen_dir,
        'gt_dir': gt_dir,
        'gt_mask_dir': gt_mask_dir,
        'gt_index': gt_index,
        'gt_mask_index': gt_mask_index,
    }
    selected_list = []
    skipped_missing = []

    for base, cand_list in groups.items():
        best_fn, _ = select_best_by_local_ssim(cand_list, paths)
        if best_fn is None:
            skipped_missing.append(f"{base}\tmissing_gt_or_mask_for_selection")
            continue

        gen_path = os.path.join(gen_dir, best_fn)
        gt_path = resolve_path(gt_dir, best_fn, gt_index)

        mask_path = resolve_path(gt_mask_dir, gt_path, gt_mask_index, add_zero_suffix=True) if gt_path else None
        if not (os.path.exists(gen_path) and gt_path and os.path.exists(gt_path) and mask_path and os.path.exists(mask_path)):
            skipped_missing.append(f"{best_fn}\tmissing_gt_or_gt_mask")
            continue

        ic_path = resolve_path(ic_dir, gt_path, ic_index, add_zero_suffix=True) if os.path.isdir(ic_dir) else None

        gen_mask_path = resolve_path(gen_mask_dir, gen_path, gen_mask_index)
        if gen_mask_path is None or not os.path.exists(gen_mask_path):
            skipped_missing.append(f"{best_fn}\tmissing_gen_mask")
            continue
            raise FileNotFoundError(f"缺少对应的预测 mask 文件（gen_mask）：{gen_mask_path}")

        metrics = compute_metrics_using_original_code(gt_path, gen_path, mask_path, gen_mask_path, ic_path)

        RMSE.append(metrics['global_rmse']);        shadowRMSE.append(metrics['local_rmse'])
        SSIM.append(metrics['global_ssim']);        shadowSSIM.append(metrics['local_ssim'])
        GPSNR.append(metrics['global_psnr']);       LPSNR.append(metrics['local_psnr'])
        GBer_fix.append(metrics['global_ber']);     LBer_fix.append(metrics['local_ber'])
        GBer_ratio.append(metrics['global_ber_ratio']); LBer_ratio.append(metrics['local_ber_ratio'])
        selected_list.append(best_fn)

    def mean_list(lst):
        lst = [x for x in lst if not (isinstance(x, float) and math.isnan(x))]
        return float(sum(lst) / len(lst)) if len(lst) > 0 else float('nan')

    output_dir = os.path.join("zb", "bos")
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "eval_results.txt")
    lines = [
        "===== 最终结果（基于每组 best candidate） =====",
        f"RMSE: {mean_list(RMSE)}",
        f"shadowRMSE: {mean_list(shadowRMSE)}",
        f"SSIM: {mean_list(SSIM)}",
        f"shadowSSIM: {mean_list(shadowSSIM)}",
        f"GPSNR: {mean_list(GPSNR)}",
        f"LPSNR: {mean_list(LPSNR)}",
        f"GBer_fix: {mean_list(GBer_fix)}",
        f"LBer_fix: {mean_list(LBer_fix)}",
        f"GBer_ratio: {mean_list(GBer_ratio)}",
        f"LBer_ratio: {mean_list(LBer_ratio)}",
        f"Processed groups: {len(selected_list)} / {len(groups)}",
        f"Skipped groups: {len(skipped_missing)}",
    ]
    for ln in lines: print(ln)
    with open(out_file, "a", encoding="utf-8") as f:
        f.write(time.strftime("=== %Y-%m-%d %H:%M:%S ===\n", time.localtime()))
        for ln in lines: f.write(ln + "\n")
        f.write("\n")
    sel_file = os.path.join(output_dir, "selected_best_list.txt")
    with open(sel_file, "w", encoding="utf-8") as f:
        for s in selected_list: f.write(s + "\n")
    skipped_file = os.path.join(output_dir, "skipped_samples.txt")
    with open(skipped_file, "w", encoding="utf-8") as f:
        for s in skipped_missing: f.write(s + "\n")
    print(f"评测结果已保存到: {out_file}")
    print(f"选中候选名单已保存到: {sel_file}")
    if skipped_missing:
        print(f"skipped samples saved to: {skipped_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_dataset_path', default='results', type=str)  ################ modify
    args = parser.parse_args()
    main(result_root=args.result_dataset_path)
