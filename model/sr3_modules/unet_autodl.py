import math
import torch
from torch import nn
import torch.nn.functional as F
from inspect import isfunction
import numpy as np

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype,
                            device=noise_level.device) / count
        encoding = noise_level.unsqueeze(
            1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        encoding = torch.cat(
            [torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding


class FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels, out_channels, use_affine_level=False):
        super(FeatureWiseAffine, self).__init__()
        self.use_affine_level = use_affine_level
        self.noise_func = nn.Sequential(
            nn.Linear(in_channels, out_channels*(1+self.use_affine_level))
        )

    def forward(self, x, noise_embed):
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = self.noise_func(noise_embed).view(
                batch, -1, 1, 1).chunk(2, dim=1)
            x = (1 + gamma) * x + beta
        else:
            x = x + self.noise_func(noise_embed).view(batch, -1, 1, 1)
        return x


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


# building block modules


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=32, dropout=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            Swish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1)
        )

    def forward(self, x):
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, noise_level_emb_dim=None, dropout=0, use_affine_level=False, norm_groups=32):
        super().__init__()
        self.noise_func = FeatureWiseAffine(
            noise_level_emb_dim, dim_out, use_affine_level)

        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(
            dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        b, c, h, w = x.shape
        h = self.block1(x)
        h = self.noise_func(h, time_emb)
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=32):
        super().__init__()

        self.n_head = n_head

        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head

        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)  # bhdyx

        attn = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query, key
        ).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))

        return out + input


class ResnetBlocWithAttn(nn.Module):
    def __init__(self, dim, dim_out, *, noise_level_emb_dim=None, norm_groups=32, dropout=0, with_attn=False):
        super().__init__()
        self.with_attn = with_attn
        self.res_block = ResnetBlock(
            dim, dim_out, noise_level_emb_dim, norm_groups=norm_groups, dropout=dropout)
        if with_attn:
            self.attn = SelfAttention(dim_out, norm_groups=norm_groups)

    def forward(self, x, time_emb):
        x = self.res_block(x, time_emb)
        if(self.with_attn):
            x = self.attn(x)
        return x

class ZeroInitConv(nn.Conv2d):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__(in_ch, out_ch, kernel_size, padding=padding)
        self.zero_init = False
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

class SimpleResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, groups=32, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.act1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.act2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        h = self.norm1(x)
        h = self.act1(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = self.act2(h)
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.res_conv(x)

class ResidualControlEncoder(nn.Module):
    def __init__(self, in_ch=6, base_ch=32, out_ch_final=None, zero_init=False):
        super().__init__()
        if out_ch_final is None:
            out_ch_final = base_ch * 4
        ch1 = base_ch
        ch2 = base_ch * 2
        ch3 = out_ch_final

        self.start_conv = ZeroInitConv(in_ch, ch1) if zero_init else nn.Conv2d(in_ch, ch1, 3, padding=1)
        self.res0 = nn.ModuleList([SimpleResBlock(ch1, ch1)])
        self.down1 = nn.Conv2d(ch1, ch2, 3, stride=2, padding=1)
        self.res1 = nn.ModuleList([SimpleResBlock(ch2, ch2) for _ in range(2)])
        self.down2 = nn.Conv2d(ch2, ch3//2, 3, stride=2, padding=1)
        self.res2 = nn.ModuleList([SimpleResBlock(ch3//2, ch3//2) for _ in range(2)])
        self.down3 = nn.Conv2d(ch3//2, ch3, 3, stride=2, padding=1)
        self.res3 = nn.ModuleList([SimpleResBlock(ch3, ch3) for _ in range(2)])
        self.out_proj = nn.Conv2d(ch3, ch3, 1)

    def forward(self, x):
        x0 = self.start_conv(x)
        for blk in self.res0:
            x0 = blk(x0)
        x1 = self.down1(x0)
        for blk in self.res1:
            x1 = blk(x1)
        x2 = self.down2(x1)
        for blk in self.res2:
            x2 = blk(x2)
        x3 = self.down3(x2)
        for blk in self.res3:
            x3 = blk(x3)
        out3 = self.out_proj(x3)
        return [x1, x2, out3]

'''
# Gate comes from UNet
class CrossAttnGate(nn.Module):
    def __init__(self, dim_q, nhead=8, kv_pool_factor=4):
        super().__init__()
        assert dim_q % nhead == 0, "dim_q must be divisible by nhead"
        self.dim_q = dim_q
        self.nhead = nhead
        self.attn = nn.MultiheadAttention(embed_dim=dim_q, num_heads=nhead, batch_first=True)
        self.k_lin = None
        self.v_lin = None
        self.gate = nn.Conv2d(dim_q, dim_q, 1)
        self.sigmoid = nn.Sigmoid()
        self.kv_pool_factor = kv_pool_factor
        
        # Mark layers that require special initialization
        self._needs_special_init = True

    def _ensure_proj(self, dim_k):
        if self.k_lin is None:
            if dim_k != self.dim_q:
                self.k_lin = nn.Linear(dim_k, self.dim_q)
                self.v_lin = nn.Linear(dim_k, self.dim_q)
                # Delayed initialization, executed after external initialization
                if self._needs_special_init:
                    self._special_init_proj_layers()
            else:
                self.k_lin = nn.Identity()
                self.v_lin = nn.Identity()

    def _special_init_proj_layers(self):
        """特殊初始化投影层"""
        if self.k_lin is not None and not isinstance(self.k_lin, nn.Identity):
            nn.init.normal_(self.k_lin.weight, std=1e-3)
            if self.k_lin.bias is not None:
                nn.init.zeros_(self.k_lin.bias)
        if self.v_lin is not None and not isinstance(self.v_lin, nn.Identity):
            nn.init.normal_(self.v_lin.weight, std=1e-3)
            if self.v_lin.bias is not None:
                nn.init.zeros_(self.v_lin.bias)

    def reset_special_init(self):
        """重置特殊初始化标记，用于外部初始化后重新初始化"""
        self._needs_special_init = True

    def forward(self, q_feat, k_feat):
        # ... Forward pass code remains unchanged ...
        B, Cq, Hq, Wq = q_feat.shape
        _, Ck, Hk, Wk = k_feat.shape

        # If the channels do not match, return the original feature directly (safety guard)
        if Cq != self.dim_q:
            print(f"CrossAttnGate early-return: Cq({Cq}) != dim_q({self.dim_q})")
            return q_feat

        target_h = max(4, Hk // self.kv_pool_factor)
        target_w = max(4, Wk // self.kv_pool_factor)
        if (target_h, target_w) != (Hk, Wk):
            k_small = F.adaptive_avg_pool2d(k_feat, (target_h, target_w))
        else:
            k_small = k_feat

        q = q_feat.flatten(2).transpose(1, 2)
        k = k_small.flatten(2).transpose(1, 2)
        v = k

        dim_k = k.shape[-1]
        self._ensure_proj(dim_k)

        k_proj = self.k_lin(k)
        v_proj = self.v_lin(v)

        attn_out, _ = self.attn(q, k_proj, v_proj)
        attn_out = attn_out.transpose(1, 2).reshape(B, Cq, Hq, Wq)
        g = self.sigmoid(self.gate(q_feat))    ###
        return q_feat + g * attn_out
'''
# The conditional gate comes from k_feat
class CrossAttnGate(nn.Module):
    def __init__(self, dim_q, nhead=8, kv_pool_factor=4):
        super().__init__()
        assert dim_q % nhead == 0, "dim_q must be divisible by nhead"
        self.dim_q = dim_q
        self.nhead = nhead
        self.attn = nn.MultiheadAttention(embed_dim=dim_q, num_heads=nhead, batch_first=True)
        self.k_lin = None
        self.v_lin = None
        self.gate = nn.Conv2d(dim_q, dim_q, 1)
        self.sigmoid = nn.Sigmoid()
        # --- condition-gated branch (shadow-gated) ---
        self.gate_drop = nn.Dropout(p=0.1)          # The diagram includes dropout; adjustable or removable
        self.gate_conv = nn.Conv2d(dim_q, dim_q, 1) # 1x1 layer used to generate the gate
        self.gate_proj = None                       # lazy: Ck -> dim_q

        self.kv_pool_factor = kv_pool_factor
        
        # Mark layers that require special initialization
        self._needs_special_init = True

    def _ensure_proj(self, dim_k):
        if self.k_lin is None:
            if dim_k != self.dim_q:
                self.k_lin = nn.Linear(dim_k, self.dim_q)
                self.v_lin = nn.Linear(dim_k, self.dim_q)
                # Delayed initialization, executed after external initialization
                if self._needs_special_init:
                    self._special_init_proj_layers()
            else:
                self.k_lin = nn.Identity()
                self.v_lin = nn.Identity()

    def _special_init_proj_layers(self):
        """特殊初始化投影层"""
        if self.k_lin is not None and not isinstance(self.k_lin, nn.Identity):
            nn.init.normal_(self.k_lin.weight, std=1e-3)
            if self.k_lin.bias is not None:
                nn.init.zeros_(self.k_lin.bias)
        if self.v_lin is not None and not isinstance(self.v_lin, nn.Identity):
            nn.init.normal_(self.v_lin.weight, std=1e-3)
            if self.v_lin.bias is not None:
                nn.init.zeros_(self.v_lin.bias)

    def reset_special_init(self):
        self._needs_special_init = True

    def forward(self, q_feat, k_feat):
        B, Cq, Hq, Wq = q_feat.shape
        _, Ck, Hk, Wk = k_feat.shape

        if Cq != self.dim_q:
            print(f"CrossAttnGate early-return: Cq({Cq}) != dim_q({self.dim_q})")
            return q_feat

        target_h = max(4, Hk // self.kv_pool_factor)
        target_w = max(4, Wk // self.kv_pool_factor)
        if (target_h, target_w) != (Hk, Wk):
            k_small = F.adaptive_avg_pool2d(k_feat, (target_h, target_w))
        else:
            k_small = k_feat

        q = q_feat.flatten(2).transpose(1, 2)
        k = k_small.flatten(2).transpose(1, 2)
        v = k

        dim_k = k.shape[-1]
        self._ensure_proj(dim_k)

        k_proj = self.k_lin(k)
        v_proj = self.v_lin(v)

        attn_out, _ = self.attn(q, k_proj, v_proj)
        attn_out = attn_out.transpose(1, 2).reshape(B, Cq, Hq, Wq)
        '''
        # Standard Cross-Attention ablation:
        # remove the shadow gate, directly add attention output
        return q_feat + attn_out
        '''
        #-g = self.sigmoid(self.gate(q_feat))    ###
        # ---- build condition-driven gate g from k_feat ----
        # 1) resize condition feature to query resolution
        k_gate = k_feat
        if k_gate.shape[2:] != (Hq, Wq):
            k_gate = F.interpolate(k_gate, size=(Hq, Wq), mode='bilinear', align_corners=False)

        # 2) project condition channels to dim_q (lazy init)
        if k_gate.shape[1] != self.dim_q:
            if (self.gate_proj is None) or (self.gate_proj.in_channels != k_gate.shape[1]):
                self.gate_proj = nn.Conv2d(k_gate.shape[1], self.dim_q, kernel_size=1, bias=True).to(k_gate.device)
                # optional: small init for stability
                nn.init.normal_(self.gate_proj.weight, std=1e-3)
                if self.gate_proj.bias is not None:
                    nn.init.zeros_(self.gate_proj.bias)
            k_gate = self.gate_proj(k_gate)

        # 3) dropout + 1x1 conv + sigmoid => g in [0,1]
        g = self.sigmoid(self.gate_conv(self.gate_drop(k_gate)))

        return q_feat + g * attn_out
        

class FCN(nn.Module):
    def __init__(self, in_channels):
        super(FCN, self).__init__()
        self.fcn = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1, 1, 0),
            nn.Sigmoid()  # ☆ Here
        )

    def forward(self, x):
        return self.fcn(x)

    
###  Lightweight CBAM implementation  ####
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False)
        )

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx  = F.adaptive_max_pool2d(x, 1)
        att = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        return x * att

class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=k, padding=k//2, bias=False)

    def forward(self, x):
        # Compute avg/max along channels, concatenate, then apply a 7x7 convolution
        avg = torch.mean(x, dim=1, keepdim=True)
        mx  = torch.max(x, dim=1, keepdim=True)[0]
        att = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * att

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, spa_ks=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(spa_ks)
    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x

class HighFreqFusionModule(nn.Module):
    """
    高频融合（CBAM版，带可学缩放）
    """
    def __init__(self, encoder_channels, decoder_channels, with_attention=True, cbam_reduction=16):
        super().__init__()
        self.channel_adjust = nn.Conv2d(encoder_channels, decoder_channels, kernel_size=1, bias=True)
        self.with_attention = with_attention
        if with_attention:
            self.cbam = CBAM(decoder_channels, reduction=cbam_reduction, spa_ks=7)
        # Learn a gate for "how much to inject"
        #self.gamma = nn.Parameter(torch.tensor(0.1))

        self.out_ch = decoder_channels                     # NEW
        # Fallback: if decoder channels still mismatch after projection, realign with another 1x1 layer
        self.align_to_x = nn.Conv2d(decoder_channels, decoder_channels, 1, bias=True)

    def forward(self, x_decoder, high_freq):
        hf_proj = self.channel_adjust(high_freq)

        if hf_proj.shape[2:] != x_decoder.shape[2:]:
            hf_proj = F.interpolate(hf_proj, size=x_decoder.shape[2:], mode='bilinear', align_corners=False)

        mean = hf_proj.abs().mean(dim=[2,3], keepdim=True).clamp_min(1e-6)
        hf_proj = hf_proj / mean

        if self.with_attention:
            hf_proj = self.cbam(hf_proj)

        # Safe alignment (decoder_channels usually already matches x_decoder.shape[1])
        if hf_proj.shape[1] != x_decoder.shape[1]:
            if self.align_to_x.in_channels == hf_proj.shape[1] and self.align_to_x.out_channels == x_decoder.shape[1]:
                hf_proj = self.align_to_x(hf_proj)
            else:
                hf_single = hf_proj.mean(dim=1, keepdim=True)
                hf_proj = hf_single.repeat(1, x_decoder.shape[1], 1, 1)

        return x_decoder + 0.1 * hf_proj


class UNet(nn.Module):
    def __init__(
        self,
        in_channel=6,
        out_channel=3,
        inner_channel=32,
        norm_groups=32,
        channel_mults=(1, 2, 4, 8, 8),
        attn_res=(8),            
        res_blocks=3,
        dropout=0,
        with_noise_level_emb=True,
        image_size=128,
        use_cond=True,
        cond_in_ch=6,
        cond_base_ch=None,
        debug=False,
        use_high_freq_fusion=True,  # Added: switch to control high-frequency fusion
        high_freq_layer_indices=None  # Added: specify which layers extract high-frequency features
    ):
        super().__init__()
        if cond_base_ch is None:
            cond_base_ch = inner_channel

        self.debug = debug
        self.image_size = image_size
        self.cond_in_ch = cond_in_ch
        self.use_high_freq_fusion = use_high_freq_fusion

        if with_noise_level_emb:
            noise_level_channel = inner_channel
            self.noise_level_mlp = nn.Sequential(
                PositionalEncoding(inner_channel),
                nn.Linear(inner_channel, inner_channel * 4),
                Swish(),
                nn.Linear(inner_channel * 4, inner_channel)
            )
        else:
            noise_level_channel = None
            self.noise_level_mlp = None

        self.use_cond = use_cond

        num_mults = len(channel_mults)
        pre_channel = inner_channel
        feat_channels = [pre_channel]
        now_res = image_size

        downs = [nn.Conv2d(in_channel, inner_channel, kernel_size=3, padding=1)]
        encoder_layer_channels = [inner_channel]  # Record the output channel count of each encoder layer
        res2channel = {}
        res2channel[now_res] = inner_channel

        for ind in range(num_mults):
            is_last = (ind == num_mults - 1)
            use_attn = (now_res in attn_res)
            channel_mult = inner_channel * channel_mults[ind]

            for _ in range(0, res_blocks):
                downs.append(ResnetBlocWithAttn(
                    pre_channel, channel_mult, noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups, dropout=dropout, with_attn=use_attn))
                res2channel[now_res] = channel_mult
                feat_channels.append(channel_mult)
                encoder_layer_channels.append(channel_mult)
                pre_channel = channel_mult

            if not is_last:
                downs.append(Downsample(pre_channel))
                now_res = now_res // 2
                res2channel[now_res] = pre_channel
                feat_channels.append(pre_channel)
                encoder_layer_channels.append(pre_channel)

        self.downs = nn.ModuleList(downs)
        self._res2channel = res2channel
        self.encoder_layer_channels = encoder_layer_channels

        # Initialize high-frequency fusion components; create extractors only when enabled
        if self.use_high_freq_fusion:
            if high_freq_layer_indices is None:
                self.high_freq_layer_indices = [1, 2]  #[2, 4]
            else:
                self.high_freq_layer_indices = high_freq_layer_indices
            
            # Initialize high-frequency fusion modules
            self.high_freq_fusers = nn.ModuleList()
            for enc_idx in self.high_freq_layer_indices:
                if enc_idx < len(encoder_layer_channels):
                    enc_ch = encoder_layer_channels[enc_idx]
                else:
                    enc_ch = inner_channel
                
                # For simplicity, use fixed decoder channel counts (adjust if needed)
                dec_ch = inner_channel * 2  
                
                self.high_freq_fusers.append(
                    HighFreqFusionModule(
                        encoder_channels=enc_ch, 
                        decoder_channels=dec_ch,
                        with_attention=True,
                        cbam_reduction=16  # + cbam
                    )
                )
            #+ 1) Prepare an extractor for each selected layer in __init__
            self.hf_extractors = nn.ModuleDict()
            for enc_idx in self.high_freq_layer_indices:
                enc_ch = self.encoder_layer_channels[enc_idx] if enc_idx < len(self.encoder_layer_channels) else inner_channel
                self.hf_extractors[str(enc_idx)] = RobustHighPass(in_ch=enc_ch, use_laplacian=True)

        if use_cond:
            self.cond_encoder = ResidualControlEncoder(
                in_ch=cond_in_ch, base_ch=cond_base_ch,
                out_ch_final=cond_base_ch*4, zero_init=False
            )

            res_h2 = self.image_size // 2
            res_h4 = self.image_size // 4
            res_h8 = self.image_size // 8

            self.cond_resolutions = {'down': res_h2, 'up': res_h4, 'mid': res_h8}

            ch_down = inner_channel * channel_mults[1]
            ch_up = inner_channel * channel_mults[2]
            ch_mid = inner_channel * channel_mults[3]

            ch_f1 = cond_base_ch * 2
            ch_f2 = cond_base_ch * 2
            ch_f3 = cond_base_ch * 4

            if self.debug:
                print("=== 条件注入配置 ===")
                print(f"H/2: RCE {ch_f1} -> UNet {ch_down}")
                print(f"H/4: RCE {ch_f2} -> UNet {ch_up}")
                print(f"H/8: RCE {ch_f3} -> UNet {ch_mid}")

            self.cond_proj_f1 = nn.Conv2d(ch_f1, ch_down, 1)
            self.cond_proj_f2 = nn.Conv2d(ch_f2, ch_up, 1)
            self.cond_proj_f3 = nn.Conv2d(ch_f3, ch_mid, 1)

            def choose_nhead(dim):
                for n in (8,4,2,1):
                    if dim % n == 0:
                        return n
                return 1

            self.gate_down = CrossAttnGate(dim_q=ch_down, nhead=choose_nhead(ch_down), kv_pool_factor=4)
            self.gate_mid = CrossAttnGate(dim_q=ch_mid, nhead=choose_nhead(ch_mid), kv_pool_factor=4)
            self.gate_up = CrossAttnGate(dim_q=ch_up, nhead=choose_nhead(ch_up), kv_pool_factor=4)

            self.expected_channels = {
                'down': ch_down,
                'up': ch_up,
                'mid': ch_mid
            }

        self.mid = nn.ModuleList([
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel,
                               norm_groups=norm_groups, dropout=dropout, with_attn=True),
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel,
                               norm_groups=norm_groups, dropout=dropout, with_attn=False)
        ])

        ups = []
        up_in_ch_list = []          # NEW: record the x channels before each up residual block input
        for ind in reversed(range(num_mults)):
            is_last = (ind < 1)
            use_attn = (now_res in attn_res)
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(0, res_blocks+1):
                up_in_ch_list.append(pre_channel)            # NEW
                ups.append(ResnetBlocWithAttn(
                    pre_channel+feat_channels.pop(), channel_mult, noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups, dropout=dropout, with_attn=use_attn))
                pre_channel = channel_mult
            if not is_last:
                ups.append(Upsample(pre_channel))
                now_res = now_res*2

        self.ups = nn.ModuleList(ups)
        self.up_in_ch_list = up_in_ch_list                    
        self.final_conv = Block(pre_channel, default(out_channel, in_channel), groups=norm_groups)
        self.mask_tail = FCN(in_channels=pre_channel)

        if self.use_high_freq_fusion:
            n_bind = min(len(self.high_freq_fusers), len(self.up_in_ch_list))
            for f_idx in range(n_bind):
                fuser = self.high_freq_fusers[f_idx]
                target_ch = self.up_in_ch_list[f_idx]   
                fuser.align_to_x = nn.Conv2d(fuser.out_ch, target_ch, kernel_size=1, bias=True)

    def forward(self, x, time, cond_map=None):
        x_lr = x[:, :3, :, :]
        x_mask = x[:, 3, :, :].unsqueeze(1)
        x_noisy = x[:, 4:, :, :]
        x = torch.cat((x_lr, x_mask, x_noisy), dim=1)

        t = self.noise_level_mlp(time) if exists(self.noise_level_mlp) else None

        if self.use_cond:
            if cond_map is None or not isinstance(cond_map, torch.Tensor):
                if self.debug:
                    print(f"❌ cond_map 错误: {type(cond_map)}")
            else:
                if cond_map.dtype != torch.float32:
                    cond_map = cond_map.float()
                if cond_map.device != x.device:
                    cond_map = cond_map.to(x.device)

            cond_feats = self.cond_encoder(cond_map)
            f1, f2, f3 = cond_feats
            k1 = self.cond_proj_f1(f1) if f1 is not None else None
            k2 = self.cond_proj_f2(f2) if f2 is not None else None
            k3 = self.cond_proj_f3(f3) if f3 is not None else None
        else:
            k1 = k2 = k3 = None

        feats = []
        high_freq_feats = []  # Store high-frequency features
        applied_down = applied_mid = applied_up = False
        now_res = x.shape[2]

        if self.debug:
            print(f"输入尺寸: {x.shape}")

        # ---- Down path ----
        for i, layer in enumerate(self.downs):
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)
            feats.append(x)

            # High-frequency feature extraction
            if self.use_high_freq_fusion and i in self.high_freq_layer_indices:
                # Use your high-frequency extraction method
                #-grad_h = torch.abs(torch.diff(x, dim=2, prepend=x[:, :, :1, :]))
                #-grad_w = torch.abs(torch.diff(x, dim=3, prepend=x[:, :, :, :1]))
                #-high_freq = (grad_h + grad_w) / 2.0
                high_freq_raw = x
                hf_module = self.hf_extractors[str(i)]
                high_freq = hf_module(high_freq_raw).detach()  # Optional: stop gradient flow

                # Record the high-frequency feature and its corresponding fusion module index
                hf_idx = self.high_freq_layer_indices.index(i)
                high_freq_feats.append((high_freq, hf_idx))
                
                if self.debug:
                    print(f"✅ 提取高频特征 layer{i}: {high_freq.shape}")

            # Conditional injection logic
            if self.use_cond and (not applied_down):
                if (x.shape[2] == self.cond_resolutions['down'] and
                    x.shape[1] == self.expected_channels['down']):
                    if k1 is not None and k1.shape[2] == x.shape[2] and k1.shape[3] == x.shape[3]:
                        if self.debug:
                            print(f"✅ Down阶段应用gate_down")
                        x = self.gate_down(x, k1)
                        applied_down = True

            if isinstance(layer, Downsample):
                now_res = now_res // 2

        # ---- Mid path ----
        for i, layer in enumerate(self.mid):
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
                if self.use_cond and (not applied_mid):
                    if (x.shape[2] == self.cond_resolutions['mid'] and
                        x.shape[1] == self.expected_channels['mid']):
                        if k3 is not None and k3.shape[2] == x.shape[2] and k3.shape[3] == x.shape[3]:
                            if self.debug:
                                print(f"✅ Mid阶段应用gate_mid")
                            x = self.gate_mid(x, k3)
                            applied_mid = True
            else:
                x = layer(x)

        # ---- Up path ----
        # Prepare the high-frequency feature queue (in decoding order)
        high_freq_queue = high_freq_feats[::-1] if self.use_high_freq_fusion else []
        
        for i, layer in enumerate(self.ups):
            if isinstance(layer, ResnetBlocWithAttn):
                feat = feats.pop()
                
                # High-frequency fusion (before the residual block)
                if self.use_high_freq_fusion and high_freq_queue:
                    high_freq, fuser_idx = high_freq_queue[0]
                    if fuser_idx < len(self.high_freq_fusers):
                        x = self.high_freq_fusers[fuser_idx](x, high_freq)                     #### see
                        high_freq_queue.pop(0)
                        if self.debug:
                            print(f"✅ 应用高频融合 fuser_{fuser_idx}")
                
                # Spatial alignment
                if x.shape[2] != feat.shape[2] or x.shape[3] != feat.shape[3]:
                    feat = F.interpolate(feat, size=x.shape[2:], mode='nearest')
                
                x = layer(torch.cat((x, feat), dim=1), t)

                # Up-path conditional injection
                if self.use_cond and (not applied_up):
                    if (x.shape[2] == self.cond_resolutions['up'] and
                        x.shape[1] == self.expected_channels['up']):
                        if k2 is not None and k2.shape[2] == x.shape[2] and k2.shape[3] == x.shape[3]:
                            if self.debug:
                                print(f"✅ Up阶段应用gate_up")
                            x = self.gate_up(x, k2)
                            applied_up = True
            else:
                x = layer(x)

        if self.debug:
            print(f"最终输出尺寸: {x.shape}")
            print(f"Gate应用情况: down={applied_down}, mid={applied_mid}, up={applied_up}")
            if self.use_high_freq_fusion:
                print(f"高频融合应用: {len(high_freq_feats) - len(high_freq_queue)}/{len(high_freq_feats)}")

        return self.final_conv(x), self.mask_tail(x)
    

def make_depthwise(kernels: torch.Tensor, in_ch: int) -> nn.Conv2d:
    # kernels: [K, 1, k, k]  -> repeat to depthwise [K*in_ch, 1, k, k]
    K, _, kh, kw = kernels.shape
    weight = kernels.repeat(in_ch, 1, 1, 1)  # [K*in_ch, 1, kh, kw]
    conv = nn.Conv2d(in_ch, in_ch*K, kernel_size=(kh, kw), padding=kh//2, groups=in_ch, bias=False)
    with torch.no_grad():
        conv.weight.copy_(weight)
    conv.weight.requires_grad_(False)  
    return conv

class GaussianBlur(nn.Module):
    def __init__(self, ch, ksize=5, sigma=1.0):
        super().__init__()
        ax = torch.arange(ksize) - (ksize-1)/2
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        kernel = torch.exp(-(xx**2 + yy**2)/(2*sigma**2))
        kernel = kernel / kernel.sum()
        kernel = kernel[None,None,:,:]  # [1,1,k,k]
        self.blur = make_depthwise(kernel, ch)

    def forward(self, x):
        return self.blur(x)

class RobustHighPass(nn.Module):
    """ 高斯去噪 + Sobel 幅值 +（可选）Laplacian """
    def __init__(self, in_ch, use_laplacian=True, blur_ks=5, blur_sigma=1.0):
        super().__init__()
        self.blur = GaussianBlur(in_ch, blur_ks, blur_sigma)

        sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32)[None,None,:,:]
        sobel_y = sobel_x.transpose(-1,-2)
        self.sobel_x = make_depthwise(sobel_x, in_ch)
        self.sobel_y = make_depthwise(sobel_y, in_ch)

        self.use_lap = use_laplacian
        if use_laplacian:
            lap = torch.tensor([[0, 1, 0],[1,-4, 1],[0, 1, 0]], dtype=torch.float32)[None,None,:,:]
            self.lap = make_depthwise(lap, in_ch)

    def forward(self, x):
        x_blur = self.blur(x)
        gx = self.sobel_x(x_blur)
        gy = self.sobel_y(x_blur)
        grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-6)

        if self.use_lap:
            lap = self.lap(x_blur).abs()
            hf = grad_mag + 0.5 * lap  # Adjustable ratio
        else:
            hf = grad_mag
        # Normalize to a stable scale
        mean = hf.abs().mean(dim=[2,3], keepdim=True).clamp_min(1e-6)
        return hf / mean
