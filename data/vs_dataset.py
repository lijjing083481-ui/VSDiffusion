from io import BytesIO
import lmdb
from PIL import Image
from torch.utils.data import Dataset
import random
import data.util as Util
import os
import torch
import numpy as np

class LRHRDataset(Dataset):
    def __init__(self, dataroot, datatype, l_resolution=16, r_resolution=128, split='train', data_len=-1, need_LR=False):
        self.datatype = datatype
        self.l_res = l_resolution
        self.r_res = r_resolution
        self.data_len = data_len
        self.need_LR = need_LR
        self.split = split
        
        gt_dir = 'shadow_imgs'
        input_dir = 'shadowfree_imgs'
        object_mask_dir = 'object_masks'
        predict_mask_dir = 'mask'
        gt_mask_dir = 'shadow_masks'
        light_dir = 'lighting_reconjpg'  
        depth_dir = 'depths'
        normal_dir = 'normals'
        D_prior_dir = 'D_prior_sh'  
        key_light_dir = 'key_light_dirs'  # << Key light direction txt directory (can be ignored)
        sprior_dir      = 'Sprior_net'        
        
        if datatype == 'img':
            list_file = 'TrainLabel.txt' if split == 'train' else 'TestLabel.txt'
            with open(os.path.join(dataroot, list_file), 'r') as f:
                items = [line.strip() for line in f]
            
            items = [fn if fn.lower().endswith('.jpg') else fn + '.jpg' for fn in items]
            
            self.hr_path = [os.path.join(dataroot, gt_dir, fn) for fn in items]
            self.sr_path = [os.path.join(dataroot, input_dir, fn) for fn in items]
            self.object_mask_path = [os.path.join(dataroot, object_mask_dir, fn) for fn in items]
            self.predict_mask_path = [os.path.join(dataroot, predict_mask_dir, fn) for fn in items]
            self.gt_mask_path = [os.path.join(dataroot, gt_mask_dir, fn) for fn in items]
            self.light_path = [os.path.join(dataroot, light_dir, fn) for fn in items]
            self.depth_path = [os.path.join(dataroot, depth_dir, fn) for fn in items]
            self.normal_path = [os.path.join(dataroot, normal_dir, fn) for fn in items]
            self.D_prior_path = [os.path.join(dataroot, D_prior_dir, fn) for fn in items]  #+
            self.sprior_path    = [os.path.join(dataroot, sprior_dir, fn)      for fn in items]

            self.dataset_len = len(self.hr_path)
            if self.data_len <= 0:
                self.data_len = self.dataset_len
            else:
                self.data_len = min(self.data_len, self.dataset_len)
        else:
            raise NotImplementedError('data_type [{:s}] is not recognized.'.format(datatype))

    def __len__(self):
        return self.data_len

    def __getitem__(self, index):
        img_SR = Image.open(self.sr_path[index]).convert("RGB")   # Shadow-free image (input)
        img_HR = Image.open(self.hr_path[index]).convert("RGB")   # Shadow-added image (target)

        object_mask = Image.open(self.object_mask_path[index]).convert("L")  # Object mask (provided by the dataset)
        predict_mask = Image.open(self.predict_mask_path[index]).convert("L")  # Predicted shadow mask (stage-one prediction)
        gt_mask = Image.open(self.gt_mask_path[index]).convert("L")        # Ground-truth shadow mask (used to compute mask loss)

        img_light = Image.open(self.light_path[index]).convert("RGB")  # Spherical harmonic coefficient visualization
        img_depth = Image.open(self.depth_path[index]).convert("RGB")
        img_normal = Image.open(self.normal_path[index]).convert("RGB")
        img_D_prior = Image.open(self.D_prior_path[index]).convert("RGB")  #+
        img_sprior  = Image.open(self.sprior_path[index]).convert("L")        # Sprior

        hr_name = self.hr_path[index]
        img_basename = os.path.basename(hr_name) 

        if img_light.size != (256, 256):
            img_light = img_light.resize((256, 256), Image.BILINEAR)
        if img_sprior.size != (256, 256):
            img_sprior = img_sprior.resize((256, 256), Image.NEAREST)
            
        object_mask_arr = np.array(object_mask, dtype=np.float32)
        object_mask_arr = (object_mask_arr > 127).astype(np.float32) 
        
        predict_mask_arr = np.array(predict_mask, dtype=np.float32)
        predict_mask_arr = (predict_mask_arr > 127).astype(np.float32)  
        
        gt_mask_arr = np.array(gt_mask, dtype=np.float32)
        gt_mask_arr = (gt_mask_arr > 127).astype(np.float32)  
        
        object_mask_pil = Image.fromarray((object_mask_arr * 255).astype(np.uint8))
        predict_mask_pil = Image.fromarray((predict_mask_arr * 255).astype(np.uint8))
        gt_mask_pil = Image.fromarray((gt_mask_arr * 255).astype(np.uint8))
        
        # Merge the object mask and predicted shadow mask as the UNet input mask
        '''
        combined_mask_arr = np.logical_or(object_mask_arr, predict_mask_arr).astype(np.float32)
        combined_mask_pil = Image.fromarray((combined_mask_arr * 255).astype(np.uint8))
        '''
        combined_mask_arr = object_mask_arr.astype(np.float32)
        combined_mask_pil = Image.fromarray((combined_mask_arr * 255).astype(np.uint8))

        if self.need_LR:
            img_LR = Image.open(self.sr_path[index]).convert("RGB")
            transformed = Util.transform_augment(
                [img_LR, img_SR, img_HR, combined_mask_pil, gt_mask_pil, img_sprior,
                 img_light, img_depth, img_normal, img_D_prior], 
                split=self.split, min_max=(-1, 1))

            img_LR, img_SR, img_HR, combined_mask, gt_mask, Sprior_t, light_tensor, depth_tensor, normal_tensor, D_prior_tensor = transformed

            # Key fix: ensure everything is a tensor before concatenation
            #- cond_map = torch.cat([light_tensor, depth_tensor, normal_tensor, D_prior_tensor], dim=0)  # All physical priors
            cond_map = torch.cat([light_tensor, depth_tensor], dim=0) # LD ablation, 6 channels
            return {
                'LR': img_LR, 
                'HR': img_HR, 
                'SR': img_SR, 
                'mask': combined_mask,
                'gt_mask': gt_mask,
                'cond_map': cond_map, 
                'sprior': Sprior_t,      # Used as physical weighting in the loss
                'Index': index,
                'img_name': img_basename  # Used in val; removed in train
            }
        else:
            transformed = Util.transform_augment(
                [img_SR, img_HR, combined_mask_pil, gt_mask_pil, img_sprior,
                 img_light, img_depth, img_normal, img_D_prior], 
                split=self.split, min_max=(-1, 1))

            img_SR, img_HR, combined_mask, gt_mask, Sprior_t, light_tensor, depth_tensor, normal_tensor, D_prior_tensor = transformed

            # Key fix: ensure everything is a tensor before concatenation
            #- cond_map = torch.cat([light_tensor, depth_tensor, normal_tensor, D_prior_tensor], dim=0)
            cond_map = torch.cat([light_tensor, depth_tensor], dim=0) # LD ablation, 6 channels
            
            return {
                'HR': img_HR, 
                'SR': img_SR, 
                'mask': combined_mask,
                'gt_mask': gt_mask,
                'cond_map': cond_map, 
                'sprior': Sprior_t,      
                'Index': index,
                'img_name': img_basename
            }

        
