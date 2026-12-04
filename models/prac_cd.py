# -*- coding: utf-8 -*-
# PRAC-CD backbone: pretrained RWKV-UNet-S encoder with
# parameter-free SE/CE exchange and Cross-Scale Consensus Filtering (CSCF).
import os
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
from timm.layers.activations import *
from timm.layers import DropPath, create_act_layer, LayerType
from typing import Callable, Dict, Optional, Type
import torch.backends.cudnn as cudnn

T_MAX = 32768
inplace = True
current_dir = os.path.dirname(os.path.abspath(__file__))
cuda_dir = os.path.join(current_dir, 'cuda')

wkv_cuda = load(
    name="wkv",
    sources=[
        os.path.join(cuda_dir, "wkv_op.cpp"),
        os.path.join(cuda_dir, "wkv_cuda.cu"),
    ],
    verbose=True,
    extra_cuda_cflags=["-res-usage", "--maxrregcount 60", f"-DTmax={T_MAX}"],
)
deterministic = 1

if not deterministic:
       cudnn.benchmark = True
       cudnn.deterministic = False
else:
       cudnn.benchmark = False
       cudnn.deterministic = True



def drop_path(x, drop_prob: float = 0., training: bool = False):
   """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
   This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
   the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
   See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
   changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
   'survival rate' as the argument.
   """
   if drop_prob == 0. or not training:
       return x
   keep_prob = 1 - drop_prob
   shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
   random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
   random_tensor.floor_()  # binarize
   output = x.div(keep_prob) * random_tensor
   return output

def q_shift(input, shift_pixel=1, gamma=1 / 4, patch_resolution=None):
   assert gamma <= 1 / 4
   B, N, C = input.shape
   input = input.transpose(1, 2).reshape(B, C, patch_resolution[0], patch_resolution[1])
   B, C, H, W = input.shape
   output = torch.zeros_like(input)
   output[:, 0:int(C * gamma), :, shift_pixel:W] = input[:, 0:int(C * gamma), :, 0:W - shift_pixel]
   output[:, int(C * gamma):int(C * gamma * 2), :, 0:W - shift_pixel] = input[:, int(C * gamma):int(C * gamma * 2), :,
                                                                        shift_pixel:W]
   output[:, int(C * gamma * 2):int(C * gamma * 3), shift_pixel:H, :] = input[:, int(C * gamma * 2):int(C * gamma * 3),
                                                                        0:H - shift_pixel, :]
   output[:, int(C * gamma * 3):int(C * gamma * 4), 0:H - shift_pixel, :] = input[:,
                                                                            int(C * gamma * 3):int(C * gamma * 4),
                                                                            shift_pixel:H, :]
   output[:, int(C * gamma * 4):, ...] = input[:, int(C * gamma * 4):, ...]
   return output.flatten(2).transpose(1, 2)

import math
import torch.nn as nn
import numpy as np
from functools import partial
from einops import rearrange, reduce
from timm.layers.weight_init import trunc_normal_
from timm.layers.activations import *
from timm.layers import DropPath
def _parse_ksize(ss):
   if ss.isdigit():
       return int(ss)
   else:
       return [int(k) for k in ss.split('.')]

# ========== For Common ==========
class LayerNorm2d(nn.Module):

   def __init__(self, normalized_shape, eps=1e-6, elementwise_affine=True):
       super().__init__()
       self.norm = nn.LayerNorm(normalized_shape, eps, elementwise_affine)

   def forward(self, x):
       x = rearrange(x, 'b c h w -> b h w c').contiguous()
       x = self.norm(x)
       x = rearrange(x, 'b h w c -> b c h w').contiguous()
       return x


def get_norm(norm_layer='in_1d'):
   eps = 1e-6
   norm_dict = {
       'none': nn.Identity,
       'in_1d': partial(nn.InstanceNorm1d, eps=eps),
       'in_2d': partial(nn.InstanceNorm2d, eps=eps),
       'in_3d': partial(nn.InstanceNorm3d, eps=eps),
       'bn_1d': partial(nn.BatchNorm1d, eps=eps),
       'bn_2d': partial(nn.BatchNorm2d, eps=eps),
       # 'bn_2d': partial(nn.SyncBatchNorm, eps=eps),
       'bn_3d': partial(nn.BatchNorm3d, eps=eps),
       'gn': partial(nn.GroupNorm, eps=eps),
       'ln_1d': partial(nn.LayerNorm, eps=eps),
       'ln_2d': partial(LayerNorm2d, eps=eps),
   }
   return norm_dict[norm_layer]


def get_act(act_layer='relu'):
   act_dict = {
       'none': nn.Identity,
       'sigmoid': Sigmoid,
       'swish': Swish,
       'mish': Mish,
       'hsigmoid': HardSigmoid,
       'hswish': HardSwish,
       'hmish': HardMish,
       'tanh': Tanh,
       'relu': nn.ReLU,
       'relu6': nn.ReLU6,
       'prelu': PReLU,
       'gelu': GELU,
       'silu': nn.SiLU
   }
   return act_dict[act_layer]


class LayerScale(nn.Module):
   def __init__(self, dim, init_values=1e-5, inplace=True):
       super().__init__()
       self.inplace = inplace
       self.gamma = nn.Parameter(init_values * torch.ones(1, 1, dim))

   def forward(self, x):
       return x.mul_(self.gamma) if self.inplace else x * self.gamma


class LayerScale2D(nn.Module):
   def __init__(self, dim, init_values=1e-5, inplace=True):
       super().__init__()
       self.inplace = inplace
       self.gamma = nn.Parameter(init_values * torch.ones(1, dim, 1, 1))

   def forward(self, x):
       return x.mul_(self.gamma) if self.inplace else x * self.gamma


class ConvNormAct(nn.Module):

   def __init__(self, dim_in, dim_out, kernel_size, stride=1, dilation=1, groups=1, bias=False,
                skip=False, norm_layer='bn_2d', act_layer='relu', inplace=True, drop_path_rate=0.):
       super(ConvNormAct, self).__init__()
       self.has_skip = skip and dim_in == dim_out
       padding = math.ceil((kernel_size - stride) / 2)
       self.conv = nn.Conv2d(dim_in, dim_out, kernel_size, stride, padding, dilation, groups, bias)
       self.norm = get_norm(norm_layer)(dim_out)
       self.act = get_act(act_layer)(inplace=inplace)
       self.drop_path = DropPath(drop_path_rate) if drop_path_rate else nn.Identity()

   def forward(self, x):
       shortcut = x
       x = self.conv(x)
       x = self.norm(x)
       x = self.act(x)
       if self.has_skip:
           x = self.drop_path(x) + shortcut
       return x


def num_groups(group_size: Optional[int], channels: int):
   if not group_size:  # 0 or None
       return 1  # normal conv with 1 group
   else:
       # NOTE group_size == 1 -> depthwise conv
       assert channels % group_size == 0
       return channels // group_size


class SE(nn.Module):
   """ Squeeze-and-Excitation w/ specific features for EfficientNet/MobileNet family

   Args:
       in_chs (int): input channels to layer
       rd_ratio (float): ratio of squeeze reduction
       act_layer (nn.Module): activation layer of containing block
       gate_layer (Callable): attention gate function
       force_act_layer (nn.Module): override block's activation fn if this is set/bound
       rd_round_fn (Callable): specify a fn to calculate rounding of reduced chs
   """

   def __init__(
           self,
           in_chs: int,
           rd_ratio: float = 0.25,
           rd_channels: Optional[int] = None,
           act_layer: LayerType = nn.ReLU,
           gate_layer: LayerType = nn.Sigmoid,
           force_act_layer: Optional[LayerType] = None,
           rd_round_fn: Optional[Callable] = None,
   ):
       super(SE, self).__init__()
       if rd_channels is None:
           rd_round_fn = rd_round_fn or round
           rd_channels = rd_round_fn(in_chs * rd_ratio)
       act_layer = force_act_layer or act_layer
       self.conv_reduce = nn.Conv2d(in_chs, rd_channels, 1, bias=True)
       self.act1 = create_act_layer(act_layer, inplace=True)
       self.conv_expand = nn.Conv2d(rd_channels, in_chs, 1, bias=True)
       self.gate = create_act_layer(gate_layer)

   def forward(self, x):
       x_se = x.mean((2, 3), keepdim=True)
       x_se = self.conv_reduce(x_se)
       x_se = self.act1(x_se)
       x_se = self.conv_expand(x_se)
       return x * self.gate(x_se)


class WKV(torch.autograd.Function):
   @staticmethod
   def forward(ctx, B, T, C, w, u, k, v):
       ctx.B = B
       ctx.T = T
       ctx.C = C
       assert T <= T_MAX
       assert B * C % min(C, 1024) == 0

       half_mode = (w.dtype == torch.half)
       bf_mode = (w.dtype == torch.bfloat16)
       ctx.save_for_backward(w, u, k, v)
       w = w.float().contiguous()
       u = u.float().contiguous()
       k = k.float().contiguous()
       v = v.float().contiguous()
       y = torch.empty((B, T, C), device='cuda', memory_format=torch.contiguous_format)
       wkv_cuda.forward(B, T, C, w, u, k, v, y)
       if half_mode:
           y = y.half()
       elif bf_mode:
           y = y.bfloat16()
       return y

   @staticmethod
   def backward(ctx, gy):
       B = ctx.B
       T = ctx.T
       C = ctx.C
       assert T <= T_MAX
       assert B * C % min(C, 1024) == 0
       w, u, k, v = ctx.saved_tensors
       gw = torch.zeros((B, C), device='cuda').contiguous()
       gu = torch.zeros((B, C), device='cuda').contiguous()
       gk = torch.zeros((B, T, C), device='cuda').contiguous()
       gv = torch.zeros((B, T, C), device='cuda').contiguous()
       half_mode = (w.dtype == torch.half)
       bf_mode = (w.dtype == torch.bfloat16)
       wkv_cuda.backward(B, T, C,
                         w.float().contiguous(),
                         u.float().contiguous(),
                         k.float().contiguous(),
                         v.float().contiguous(),
                         gy.float().contiguous(),
                         gw, gu, gk, gv)
       if half_mode:
           gw = torch.sum(gw.half(), dim=0)
           gu = torch.sum(gu.half(), dim=0)
           return (None, None, None, gw.half(), gu.half(), gk.half(), gv.half())
       elif bf_mode:
           gw = torch.sum(gw.bfloat16(), dim=0)
           gu = torch.sum(gu.bfloat16(), dim=0)
           return (None, None, None, gw.bfloat16(), gu.bfloat16(), gk.bfloat16(), gv.bfloat16())
       else:
           gw = torch.sum(gw, dim=0)
           gu = torch.sum(gu, dim=0)
           return (None, None, None, gw, gu, gk, gv)


def RUN_CUDA(B, T, C, w, u, k, v):
   return WKV.apply(B, T, C, w.cuda(), u.cuda(), k.cuda(), v.cuda())


def q_shift(input, shift_pixel=1, gamma=1 / 4, patch_resolution=None):
   assert gamma <= 1 / 4
   B, N, C = input.shape
   input = input.transpose(1, 2).reshape(B, C, patch_resolution[0], patch_resolution[1])
   B, C, H, W = input.shape
   output = torch.zeros_like(input)
   output[:, 0:int(C * gamma), :, shift_pixel:W] = input[:, 0:int(C * gamma), :, 0:W - shift_pixel]
   output[:, int(C * gamma):int(C * gamma * 2), :, 0:W - shift_pixel] = input[:, int(C * gamma):int(C * gamma * 2), :,
                                                                        shift_pixel:W]
   output[:, int(C * gamma * 2):int(C * gamma * 3), shift_pixel:H, :] = input[:, int(C * gamma * 2):int(C * gamma * 3),
                                                                        0:H - shift_pixel, :]
   output[:, int(C * gamma * 3):int(C * gamma * 4), 0:H - shift_pixel, :] = input[:,
                                                                            int(C * gamma * 3):int(C * gamma * 4),
                                                                            shift_pixel:H, :]
   output[:, int(C * gamma * 4):, ...] = input[:, int(C * gamma * 4):, ...]
   return output.flatten(2).transpose(1, 2)


class CSCF(nn.Module):
    """Cross-Scale Consensus Filter.

    Filters multi-scale fused features by cross-scale cosine similarity:
    features that find agreement across scales are amplified;
    scale-specific noise (texture edges, semantic confusion) is suppressed.
    """

    def __init__(self, in_dims, target_dim, target_size):
        super().__init__()
        self.target_size = target_size
        self.num_scales = len(in_dims)

        # Project each scale to unified dimension for cosine computation
        self.projections = nn.ModuleList([
            nn.Conv2d(in_dim, target_dim, 1) for in_dim in in_dims
        ])

        # Final fusion after consensus filtering
        self.fuse = nn.Sequential(
            nn.Conv2d(sum(in_dims), sum(in_dims) // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(sum(in_dims) // 2),
            nn.ReLU(inplace=True)
        )

        self.final_projections = nn.ModuleList([
            nn.Conv2d(sum(in_dims) // 2, in_dim, 1) for in_dim in in_dims
        ])
        self.original_sizes = [target_size // 4, target_size // 2, target_size]

    def forward(self, features):
        # Step 1: project all scales to target_dim, upsample to target_size
        proj = []
        for i, f in enumerate(features):
            f = F.interpolate(f, size=self.target_size, mode='bilinear', align_corners=False)
            f = self.projections[i](f)
            proj.append(f)  # each: (B, target_dim, H, W)

        # Step 2: compute per-scale consensus weight via pairwise cosine similarity
        weights = []
        for i in range(self.num_scales):
            w_sum = 0.0
            for j in range(self.num_scales):
                if i == j:
                    continue
                # cosine similarity along channel dim (B, H, W)
                cos_ij = F.cosine_similarity(proj[i], proj[j], dim=1)
                w_sum = w_sum + cos_ij.clamp(min=0)  # only positive agreement counts
            w = (w_sum / (self.num_scales - 1)).unsqueeze(1)  # (B, 1, H, W)
            weights.append(w)

        # Step 3 & 4: upsample to target_size, then fuse
        filtered = []
        for i in range(self.num_scales):
            w = F.interpolate(weights[i], size=features[i].shape[2:], mode='bilinear', align_corners=False)
            f = features[i] * w
            f = F.interpolate(f, size=self.target_size, mode='bilinear', align_corners=False)
            filtered.append(f)

        fused = self.fuse(torch.cat(filtered, dim=1))

        outputs = []
        for i in range(self.num_scales):
            out = self.final_projections[i](fused)
            out = F.interpolate(out, size=self.original_sizes[i], mode='bilinear', align_corners=False)
            outputs.append(out)
        return outputs


class VRWKV_SpatialMix(nn.Module):
   def __init__(self, n_embd, channel_gamma=1 / 4, shift_pixel=1):
       super().__init__()
       self.n_embd = n_embd
       attn_sz = n_embd
       self._init_weights()
       self.shift_pixel = shift_pixel
       if shift_pixel > 0:
           self.channel_gamma = channel_gamma
       else:
           self.spatial_mix_k = None
           self.spatial_mix_v = None
           self.spatial_mix_r = None

       self.key = nn.Linear(n_embd, attn_sz, bias=False)
       self.value = nn.Linear(n_embd, attn_sz, bias=False)
       self.receptance = nn.Linear(n_embd, attn_sz, bias=False)
       self.key_norm = nn.LayerNorm(n_embd)
       self.output = nn.Linear(attn_sz, n_embd, bias=False)

       self.key.scale_init = 0
       self.receptance.scale_init = 0
       self.output.scale_init = 0

   def _init_weights(self):
       self.spatial_decay = nn.Parameter(torch.zeros(self.n_embd))
       self.spatial_first = nn.Parameter(torch.zeros(self.n_embd))
       self.spatial_mix_k = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)
       self.spatial_mix_v = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)
       self.spatial_mix_r = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)

   def jit_func(self, x, patch_resolution):
       # Mix x with the previous timestep to produce xk, xv, xr
       B, T, C = x.size()
       # Use xk, xv, xr to produce k, v, r
       if self.shift_pixel > 0:
           xx = q_shift(x, self.shift_pixel, self.channel_gamma, patch_resolution)
           xk = x * self.spatial_mix_k + xx * (1 - self.spatial_mix_k)
           xv = x * self.spatial_mix_v + xx * (1 - self.spatial_mix_v)
           xr = x * self.spatial_mix_r + xx * (1 - self.spatial_mix_r)
       else:
           xk = x
           xv = x
           xr = x
       k = self.key(xk)
       v = self.value(xv)
       r = self.receptance(xr)
       sr = torch.sigmoid(r)
       return sr, k, v

   def forward(self, x, patch_resolution=None):
       B, T, C = x.size()
       sr, k, v = self.jit_func(x, patch_resolution)
       x = RUN_CUDA(B, T, C, self.spatial_decay / T, self.spatial_first / T, k, v)
       x = self.key_norm(x)
       x = sr * x
       x = self.output(x)
       return x



class UpBlock(nn.Module):
   def __init__(self, dim_in, dim_out, norm_in=False, has_skip=False, exp_ratio=1.0, norm_layer='bn_2d',
                act_layer='relu', dw_ks=3, stride=1, dilation=1, se_ratio=0.0, drop_path=0., drop=0.):
       super().__init__()
       self.has_skip = has_skip
       self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
       dim_mid = int(dim_in * exp_ratio)
       self.ln1 = nn.LayerNorm(dim_mid)
       self.conv = ConvNormAct(dim_in, dim_mid, kernel_size=1)
       self.se = SE(dim_mid, rd_ratio=se_ratio, act_layer=get_act(act_layer)) if se_ratio > 0.0 else nn.Identity()
       self.proj_drop = nn.Dropout(drop)
       self.proj = ConvNormAct(dim_mid, dim_out, kernel_size=1, norm_layer='bn_2d', act_layer='relu', inplace=inplace)
       self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()
       self.conv_local = ConvNormAct(dim_mid, dim_mid, kernel_size=dw_ks, stride=stride, dilation=dilation,
                                     groups=dim_mid, norm_layer='bn_2d', act_layer='silu', inplace=inplace)
       self.upsample = nn.Upsample(scale_factor=2, mode='bilinear')

   def forward(self, x):
       shortcut = x
       x = self.norm(x)
       x = self.conv(x)
       x = x + self.se(self.conv_local(x)) if self.has_skip else self.se(self.conv_local(x))
       x = self.proj(x)
       # x = x + self.se(self.conv_local(x)) if self.has_skip else self.se(self.conv_local(x))
       x = self.proj_drop(x)
       x = self.upsample(x)
       return x


class iR_RWKV(nn.Module):
   def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True, exp_ratio=1.0, norm_layer='bn_2d',
                act_layer='relu', dw_ks=3, stride=1, dilation=1, se_ratio=0.0,
                attn_s=True, drop_path=0., drop=0., img_size=224, channel_gamma=1 / 4, shift_pixel=1):
       super().__init__()
       self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
       dim_mid = int(dim_in * exp_ratio)
       self.ln1 = nn.LayerNorm(dim_mid)
       self.conv = ConvNormAct(dim_in, dim_mid, kernel_size=1)
       self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
       if attn_s == True:
           self.att = VRWKV_SpatialMix(dim_mid, channel_gamma, shift_pixel)
       self.se = SE(dim_mid, rd_ratio=se_ratio, act_layer=get_act(act_layer)) if se_ratio > 0.0 else nn.Identity()
       self.proj_drop = nn.Dropout(drop)
       self.proj = ConvNormAct(dim_mid, dim_out, kernel_size=1, norm_layer='none', act_layer='none', inplace=inplace)
       self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()
       self.attn_s = attn_s
       self.conv_local = ConvNormAct(dim_mid, dim_mid, kernel_size=dw_ks, stride=stride, dilation=dilation,
                                     groups=dim_mid, norm_layer='bn_2d', act_layer='silu', inplace=inplace)

   def forward(self, x):
       shortcut = x
       x = self.norm(x)
       x = self.conv(x)
       if self.attn_s:
           B, hidden, H, W = x.size()
           patch_resolution = (H, W)
           x = x.view(B, hidden, -1)  # (B, hidden, H*W) = (B, C, N)
           x = x.permute(0, 2, 1)
           x = x + self.drop_path(self.ln1(self.att(x, patch_resolution)))
           B, n_patch, hidden = x.size()  # reshape from (B, n_patch, hidden) to (B, h, w, hidde
           h, w = int(np.sqrt(n_patch)), int(np.sqrt(n_patch))
           x = x.permute(0, 2, 1)
           x = x.contiguous().view(B, hidden, h, w)
       x = x + self.se(self.conv_local(x)) if self.has_skip else self.se(self.conv_local(x))
       x = self.proj_drop(x)
       x = self.proj(x)
       x = (shortcut + self.drop_path(x)) if self.has_skip else x
       return x


class RWKV_UNet_encoder(nn.Module):
   def __init__(self, dim_in=3, num_classes=1000, img_size=224,
                depths=[2, 4, 4, 2], stem_dim=16, embed_dims=[64, 128, 256, 512], exp_ratios=[2., 2., 4., 4.],
                norm_layers=['bn_2d', 'bn_2d', 'bn_2d', 'bn_2d'], act_layers=['relu', 'relu', 'relu', 'relu'],
                dw_kss=[3, 3, 1, 1], se_ratios=[0.0, 0.0, 0.0, 0.0], attn_ss=[False, False, True, True], drop=0.,
                drop_path=0., channel_gamma=1 / 4, shift_pixel=1):
       super().__init__()
       self.num_classes = num_classes
       assert num_classes > 0
       dprs = [x.item() for x in torch.linspace(0, drop_path, sum(depths))]
       self.stage0 = nn.ModuleList([
           iR_RWKV(  # ds
               dim_in, stem_dim, norm_in=False, has_skip=False, exp_ratio=1,
               norm_layer=norm_layers[0], act_layer=act_layers[0], dw_ks=dw_kss[0],
               stride=1, dilation=1, se_ratio=1, attn_s=False,
               drop_path=0., drop=0., img_size=img_size, shift_pixel=shift_pixel
           )
       ])
       img_size = img_size // 2
       emb_dim_pre = stem_dim
       for i in range(len(depths)):
           layers = []
           dpr = dprs[sum(depths[:i]):sum(depths[:i + 1])]
           for j in range(depths[i]):
               if j == 0:
                   stride, has_skip, attn_s, exp_ratio = 2, False, False, exp_ratios[i] * 2
                   img_size = img_size // 2
               else:
                   stride, has_skip, attn_s, exp_ratio = 1, True, attn_ss[i], exp_ratios[i]
               layers.append(iR_RWKV(
                   emb_dim_pre, embed_dims[i], norm_in=True, has_skip=has_skip, exp_ratio=exp_ratio,
                   norm_layer=norm_layers[i], act_layer=act_layers[i], dw_ks=dw_kss[i],
                   stride=stride, dilation=1, se_ratio=se_ratios[i], attn_s=attn_s,
                   drop_path=dpr[j], drop=drop, img_size=img_size, shift_pixel=shift_pixel))
               emb_dim_pre = embed_dims[i]
           self.__setattr__(f'stage{i + 1}', nn.ModuleList(layers))
       self.pre_dim = embed_dims[-1]
       self.norm = get_norm(norm_layers[-1])(embed_dims[-1])
       self.head = nn.Linear(self.pre_dim, num_classes)
       self.apply(self._init_weights)

   def _init_weights(self, m):
       if isinstance(m, nn.Linear):
           trunc_normal_(m.weight, std=.02)
           if m.bias is not None:
               nn.init.zeros_(m.bias)
       elif isinstance(m, (nn.LayerNorm, nn.GroupNorm,
                           nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                           nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
           nn.init.zeros_(m.bias)
           nn.init.ones_(m.weight)

   @torch.jit.ignore
   def no_weight_decay(self):
       return {'token'}

   @torch.jit.ignore
   def no_weight_decay_keywords(self):
       return {'alpha', 'gamma', 'beta'}

   @torch.jit.ignore
   def no_ft_keywords(self):
       # return {'head.weight', 'head.bias'}
       return {}

   @torch.jit.ignore
   def ft_head_keywords(self):
       return {'head.weight', 'head.bias'}, self.num_classes

   def get_classifier(self):
       return self.head

   def reset_classifier(self, num_classes):
       self.num_classes = num_classes
       self.head = nn.Linear(self.pre_dim, num_classes) if num_classes > 0 else nn.Identity()

   def check_bn(self):
       for name, m in self.named_modules():
           if isinstance(m, nn.modules.batchnorm._NormBase):
               m.running_mean = torch.nan_to_num(m.running_mean, nan=0, posinf=1, neginf=-1)
               m.running_var = torch.nan_to_num(m.running_var, nan=0, posinf=1, neginf=-1)

   def forward_features(self, x):
       for blk in self.stage0:
           x = blk(x)
       for blk in self.stage1:
           x = blk(x)
       for blk in self.stage2:
           x = blk(x)
       for blk in self.stage3:
           x = blk(x)
       for blk in self.stage4:
           x = blk(x)
       return x

   def forward(self, x):
       x = self.forward_features(x)
       x = self.norm(x)
       x = reduce(x, 'b c h w -> b c', 'mean').contiguous()
       x = self.head(x)
       return {'out': x, 'out_kd': x}


# def RWKV_UNet_encoder_B(pretrained=False, **kwargs):
#    model = RWKV_UNet_encoder(
#        # dim_in=3, num_classes=1000, img_size=224,
#        depths=[3, 3, 6, 3], stem_dim=24, embed_dims=[48, 72, 144, 240], exp_ratios=[2., 2.5, 4.0, 4.0],
#        norm_layers=['bn_2d', 'bn_2d', 'ln_2d', 'ln_2d'], act_layers=['silu', 'silu', 'gelu', 'gelu'],
#        dw_kss=[5, 5, 5, 5], attn_ss=[False, False, True, True], drop=0., drop_path=0.05, **kwargs)
#    return model


def RWKV_UNet_encoder_S(pretrained=False, **kwargs):
    model = RWKV_UNet_encoder(
        # dim_in=3, num_classes=1000, img_size=224,
        depths=[3, 3, 6, 3], stem_dim=24, embed_dims=[32, 64, 128, 192], exp_ratios=[2., 2.5, 3.0, 4.0],
        norm_layers=['bn_2d', 'bn_2d', 'ln_2d', 'ln_2d'], act_layers=['silu', 'silu', 'gelu', 'gelu'],
        dw_kss=[5, 5, 5, 5], attn_ss=[False, False, True, True],drop=0., drop_path=0.05,**kwargs)
    return model

class Conv_Fuse_Block(nn.Module):
   def __init__(self, in_dim):
       super().__init__()
       self.fuse = nn.Sequential(nn.Conv2d(in_channels=in_dim*2, out_channels=in_dim,
                                           kernel_size=1, padding=0, bias=False),
                                 nn.BatchNorm2d(in_dim),
                                 nn.ReLU(inplace=True),
                                 )

   def forward(self, x1, x2):
       # b c h w --> b h w c
       output = torch.cat([x1, x2], dim=1)
       output = self.fuse(output)
       return output


class SpatialExchange(nn.Module):
   """
   spatial exchange
   Args:
       p (float, optional): p of the features will be exchanged.
           Defaults to 1/2.
   """

   def __init__(self, p=1 / 2):
       super().__init__()
       assert p >= 0 and p <= 1
       self.p = int(1 / p)

   def forward(self, x1, x2):

       # print("se_x1:", x1.is_contiguous(), "se_x2:", x2.is_contiguous())
       N, c, h, w = x1.shape
       exchange_mask = torch.arange(w) % self.p == 0

       out_x1, out_x2 = torch.zeros_like(x1), torch.zeros_like(x2)
       out_x1[..., ~exchange_mask] = x1[..., ~exchange_mask]
       out_x2[..., ~exchange_mask] = x2[..., ~exchange_mask]
       out_x1[..., exchange_mask] = x2[..., exchange_mask]
       out_x2[..., exchange_mask] = x1[..., exchange_mask]

       # print("se_out_x1:", out_x1.is_contiguous(), "se_out_x2:", out_x2.is_contiguous())
       return out_x1, out_x2


class ChannelExchange(nn.Module):
   """
   channel exchange
   Args:
       p (float, optional): p of the features will be exchanged.
           Defaults to 1/2.
   """

   def __init__(self, p=1 / 2):
       super().__init__()
       assert p >= 0 and p <= 1
       self.p = int(1 / p)

   def forward(self, x1, x2):
       # print("ce_x1:", x1.is_contiguous(), "ce_x2:", x2.is_contiguous())
       N, c, h, w = x1.shape

       exchange_map = torch.arange(c) % self.p == 0
       exchange_mask = exchange_map.unsqueeze(0).expand((N, -1))

       out_x1, out_x2 = torch.zeros_like(x1), torch.zeros_like(x2)
       out_x1[~exchange_mask, ...] = x1[~exchange_mask, ...]
       out_x2[~exchange_mask, ...] = x2[~exchange_mask, ...]
       out_x1[exchange_mask, ...] = x2[exchange_mask, ...]
       out_x2[exchange_mask, ...] = x1[exchange_mask, ...]

       # print("ce_out_x1:", out_x1.is_contiguous(), "ce_out_x2:", out_x2.is_contiguous())
       return out_x1, out_x2

from opencd.registry import MODELS
@MODELS.register_module()
class RWKV_UNet(nn.Module):
   def __init__(self, in_channels=3, num_classes=2, img_size=256, pretrained_path='pretrained/net_S.pth'):
       super(RWKV_UNet, self).__init__()
       self.encoder = RWKV_UNet_encoder_S(img_size=img_size)
       if pretrained_path:
           model_dict = self.encoder.state_dict()
           pretrained_dict = torch.load(pretrained_path)
           self.encoder.load_state_dict(pretrained_dict, strict=False)

       self.embed_dims = [32, 64, 128, 192]

       self.fuses = nn.ModuleList()
       self.fuses.append(Conv_Fuse_Block(self.embed_dims[0]))
       self.fuses.append(Conv_Fuse_Block(self.embed_dims[1]))
       self.fuses.append(Conv_Fuse_Block(self.embed_dims[2]))
       self.fuses.append(Conv_Fuse_Block(self.embed_dims[3]))

       self.se = SpatialExchange()
       self.ce1 = ChannelExchange()
       self.ce2 = ChannelExchange()

       self.cscf = CSCF([self.embed_dims[2], self.embed_dims[1], self.embed_dims[0]], self.embed_dims[0],
                        img_size // 2)

       # Decoder layers using iRWKV and 1x1 Conv with bilinear upsampling
       self.decoder1 = UpBlock(self.embed_dims[3], self.embed_dims[2], norm_in=False, has_skip=False, exp_ratio=1.0,
                               dw_ks=9, stride=1, dilation=1, se_ratio=0.0, drop_path=0., drop=0.)
       self.decoder2 = UpBlock(self.embed_dims[2] * 2, self.embed_dims[1], norm_in=False, has_skip=False,
                               exp_ratio=1.0, dw_ks=9, stride=1, dilation=1, se_ratio=0.0, drop_path=0., drop=0.)
       self.decoder3 = UpBlock(self.embed_dims[1] * 2, self.embed_dims[0], norm_in=False, has_skip=False,
                               exp_ratio=1.0, dw_ks=9, stride=1, dilation=1, se_ratio=0.0, drop_path=0., drop=0.)
       self.decoder4 = UpBlock(self.embed_dims[0] * 2, 24, norm_in=False, has_skip=False, exp_ratio=1.0, dw_ks=9,
                               stride=1, dilation=1, se_ratio=0.0, drop_path=0., drop=0.)
       self.final_conv = nn.Conv2d(24, num_classes, kernel_size=1)


   def forward(self, x1, x2):
       # Encoder path
       if x1.size()[1] == 1:
           x1 = x1.repeat(1, 3, 1, 1)
           x2 = x2.repeat(1, 3, 1, 1)

       for blk in self.encoder.stage0:
           x1 = blk(x1)
           x2 = blk(x2)

       for blk in self.encoder.stage1:
           x1 = blk(x1)
           x2 = blk(x2)
       enc1 = self.fuses[0](x1, x2)

       for blk in self.encoder.stage2:
           x1 = blk(x1)
           x2 = blk(x2)
       x1, x2 = self.se(x1, x2)
       enc2 = self.fuses[1](x1, x2)

       for blk in self.encoder.stage3:
           x1 = blk(x1)
           x2 = blk(x2)
       x1, x2 = self.ce1(x1, x2)
       enc3 = self.fuses[2](x1, x2)

       for blk in self.encoder.stage4:
           x1 = blk(x1)
           x2 = blk(x2)
       x1, x2 = self.ce2(x1, x2)
       x = self.fuses[3](x1, x2)

       enc3, enc2, enc1 = self.cscf([enc3, enc2, enc1])

       # Decoder path with concatenated skip connections
       dec3 = self.decoder1(x)
       dec2 = self.decoder2(torch.cat([dec3, enc3], dim=1))
       dec1 = self.decoder3(torch.cat([dec2, enc2], dim=1))
       dec0 = self.decoder4(torch.cat([dec1, enc1], dim=1))
       # Final output
       out = self.final_conv(dec0)
       return (out, )

if __name__ == '__main__':
   import torch
   from mmengine.analysis import get_model_complexity_info
   from mmengine.analysis.print_helper import _format_size

   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   network = RWKV_UNet(in_channels=3, num_classes=2, img_size=256,
                       pretrained_path='pretrained/net_S.pth')
   network = network.to(device=device)

   # get flops
   network = network.to(device=device)
   # input_shape = (3, 256, 256)
   input_shape = ((3, 256, 256), (3, 256, 256))
   outputs = get_model_complexity_info(network, input_shape=input_shape, show_table=False, show_arch=False)
   flops = _format_size(outputs['flops'])
   params = _format_size(outputs['params'])
   print("flops:{}".format(flops))
   print("params:{}".format(params))
   # print(output.shape)
