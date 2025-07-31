import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings

from mmseg.core import add_prefix
from mmseg.ops import resize
from .. import builder
from ..builder import SEGMENTORS
from .base import BaseSegmentor
from mmcv.runner import BaseModule
from ..losses import accuracy
from mmseg.models.builder import build_loss
from mmseg.utils import pcd_utils

class SeparableConv(BaseModule):
    """
    分离的伪3D卷积，专注于空间维度的卷积。
    输入: [B, C_in, D, H, W]
    输出: [B, C_out, D, H, W]
    此模块使用深度可分离卷积的思想，在XY和XZ/YZ平面上进行。
    """
    def __init__(self, in_channels, out_channels, kernel_size=3,init_cfg=None):
        super(SeparableConv, self).__init__(init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        padding = kernel_size // 2

        # 1x1卷积用于通道混合和变换
        self.pointwise_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn_pointwise = nn.BatchNorm2d(out_channels)
        
        # XY平面深度卷积
        self.depthwise_conv_xy = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, groups=out_channels)
        self.bn_xy = nn.BatchNorm2d(out_channels)
        
        # XZ平面深度卷积 (也可以是YZ平面)
        self.depthwise_conv_xz = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, groups=out_channels)
        self.bn_xz = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # x shape: [B, C, D, H, W]
        b, c, d, h, w = x.shape

        # --- 1x1 Pointwise Convolution ---
        # Reshape to [B*D, C, H, W] to apply 2D conv
        x_reshaped = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        x_pointwise = F.relu(self.bn_pointwise(self.pointwise_conv(x_reshaped)), inplace=False)
        
        # --- Step 1: XY Depthwise Convolution ---
        x_xy = self.depthwise_conv_xy(x_pointwise)
        x_xy = F.relu(self.bn_xy(x_xy), inplace=False)
        x_xy = x_xy.view(b, d, self.out_channels, h, w).permute(0, 2, 1, 3, 4) # -> [B, C_out, D, H, W]
        
        # --- Step 2: XZ Depthwise Convolution ---
        # x_xz input shape: [B, C_out, D, H, W]
        b, c_out, d, h, w = x_xy.shape
        x_xz = x_xy.permute(0, 3, 1, 2, 4).reshape(b * h, c_out, d, w) # -> [B*H, C_out, D, W]
        x_xz = self.depthwise_conv_xz(x_xz)
        x_xz = F.relu(self.bn_xz(x_xz), inplace=False)
        x_xz = x_xz.view(b, h, self.out_channels, d, w).permute(0, 2, 3, 1, 4) # -> [B, C_out, D, H, W]
        
        return x_xz

class PointwiseConv(BaseModule):
    def __init__(self, in_channels, out_channels,init_cfg=None):
        super(PointwiseConv, self).__init__(init_cfg)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        # x shape: [B, C, D, H, W]
        b, c, d, h, w = x.shape
        x_reshaped = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        x_reshaped = self.conv(x_reshaped)
        x_out = x_reshaped.view(b, d, -1, h, w).permute(0, 2, 1, 3, 4)
        return x_out

class P3DResNetBasicBlock(BaseModule):
    def __init__(self, in_channels, out_channels, stride_3d=(1,1,1),kernel_size=3, init_cfg=None):
        super(P3DResNetBasicBlock,self).__init__(init_cfg)
        
        self.conv1 = SeparableConv(in_channels, out_channels, kernel_size=kernel_size)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = SeparableConv(out_channels, out_channels, kernel_size=kernel_size)

        self.shortcut = nn.Sequential()
        if stride_3d != (1, 1, 1) or in_channels != out_channels:
            self.shortcut = PointwiseConv(in_channels, out_channels)

    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.conv2(out)
        
        out = out + identity
        out = self.relu(out)
        
        return out

class P3DResNetBottleneckBlock(BaseModule):
    expansion = 2

    def __init__(self, in_channels, base_channels, kernel_size=3, init_cfg=None):
        super(P3DResNetBottleneckBlock,self).__init__(init_cfg)
        out_channels = base_channels * self.expansion

        self.conv1 = PointwiseConv(in_channels, base_channels)
        # self.bn1 = nn.BatchNorm3d(base_channels)
        
        self.conv2 = SeparableConv(base_channels, base_channels, kernel_size=kernel_size)
        
        self.conv3 = PointwiseConv(base_channels, out_channels)
        # self.bn3 = nn.BatchNorm3d(out_channels)

        self.relu = nn.ReLU(inplace=False)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
             self.shortcut = PointwiseConv(in_channels, out_channels)

    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        
        out = out + identity
        out = self.relu(out)
        
        return out

class Down(BaseModule):
    def __init__(self, block, num_blocks, in_channels, out_channels, init_cfg=None):
        super(Down,self).__init__(init_cfg)
        layers = []
        layers.append(block(in_channels, out_channels))
        for _ in range(1, num_blocks):
            layers.append(block(out_channels, out_channels))
        self.conv_blocks = nn.Sequential(*layers)
        self.pool_hw = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.pool_d = nn.MaxPool2d(kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))
    def forward(self, x):
        skip_feature = self.conv_blocks(x)
        B, C_out, D, H, W = skip_feature.shape
        pooled_res = skip_feature.permute(0, 2, 1, 3, 4).reshape(B * D, C_out, H, W)
        pooled_res = self.pool_hw(pooled_res)
        H_new, W_new = pooled_res.shape[2], pooled_res.shape[3]
        pooled_res = pooled_res.view(B, D, C_out, H_new, W_new)
        pooled_res = pooled_res.permute(0, 3, 2, 1, 4).reshape(B * H_new, C_out, D, W_new)
        pooled_res = self.pool_d(pooled_res)
        D_new = pooled_res.shape[2]
        down_x = pooled_res.view(B, H_new, C_out, D_new, W_new)
        down_x = down_x.permute(0, 2, 3, 1, 4)
        return skip_feature, down_x

class Up(BaseModule):
    def __init__(self, block, num_blocks, low_in_channels, high_in_channels, out_channels, init_cfg=None):
        super(Up,self).__init__(init_cfg)
        self.up_hw = nn.ConvTranspose2d(low_in_channels, low_in_channels // 2, kernel_size=2, stride=2)
        self.up_d = nn.ConvTranspose2d(low_in_channels // 2, low_in_channels // 2, kernel_size=(2, 1), stride=(2, 1))
        conv_in_channels = low_in_channels // 2 + high_in_channels
        layers = []
        layers.append(block(conv_in_channels, out_channels))
        for _ in range(1, num_blocks):
            layers.append(block(out_channels, out_channels))
        self.conv_blocks = nn.Sequential(*layers)
    def forward(self, x, skip_feature):
        B_x, C_in, D_x, H_x, W_x = x.shape
        up_res = x.permute(0, 2, 1, 3, 4).reshape(B_x * D_x, C_in, H_x, W_x)
        up_res = self.up_hw(up_res)
        H_new, W_new = up_res.shape[2], up_res.shape[3]
        C_mid = up_res.shape[1]
        up_res = up_res.view(B_x, D_x, C_mid, H_new, W_new)
        up_res = up_res.permute(0, 3, 2, 1, 4).reshape(B_x * H_new, C_mid, D_x, W_new)
        up_res = self.up_d(up_res)
        D_new = up_res.shape[2]
        up_res = up_res.view(B_x, H_new, C_mid, D_new, W_new)
        up_res = up_res.permute(0, 2, 3, 1, 4)
        x = torch.cat([up_res, skip_feature], dim=1)
        return self.conv_blocks(x)

class P3D_ResUNet(BaseModule):
    def __init__(self, block, layers, in_channels, n_classes, base_c=64, init_cfg=None):
        super(P3D_ResUNet,self).__init__(init_cfg)
        self.inc = SeparableConv(in_channels, base_c, kernel_size=7)
        # Encoder
        self.down1 = Down(block, layers[0], base_c, base_c * 2)
        self.down2 = Down(block, layers[1], base_c * 2, base_c * 4)
        self.down3 = Down(block, layers[2], base_c * 4, base_c * 8)
        # Bottleneck
        bottleneck_layers = []
        bottleneck_layers.append(block(base_c * 8, base_c * 16))
        for _ in range(1, layers[3]):
             bottleneck_layers.append(block(base_c * 16, base_c * 16))
        self.bottleneck = nn.Sequential(*bottleneck_layers)
        # Decoder
        self.up1 = Up(block, layers[2], base_c * 16, base_c * 8, base_c * 8)
        self.up2 = Up(block, layers[1], base_c * 8, base_c * 4, base_c * 4)
        self.up3 = Up(block, layers[0], base_c * 4, base_c * 2, base_c * 2)
        
        final_merge_in_channels = base_c * 2 + base_c
        final_merge_out_channels = base_c * 2
        self.final_merge_conv = SeparableConv(final_merge_in_channels, final_merge_out_channels)
        
        self.final_conv = PointwiseConv(final_merge_out_channels, n_classes)


    def forward(self, x):
        x_inc = self.inc(x) # [B, base_c, d,h,w]
        s1, d1 = self.down1(x_inc) # s1: [B, base_c*2, d,h,w], d1: [B, base_c*2, d/2,h/2,w/2]
        s2, d2 = self.down2(d1) # s2: [B, base_c*4, d/2,h/2,w/2], d2: [B, base_c*4, d/4,h/4,w/4]
        s3, d3 = self.down3(d2) # s3: [B, base_c*8, d/4,h/4,w/4], d3: [B, base_c*8, d/8,h/8,w/8]
        b = self.bottleneck(d3) # b: [B, base_c*16, d/8,h/8,w/8]
        u1 = self.up1(b, s3) # [B, base_c*8, d/4,h/4,w/4]
        u2 = self.up2(u1, s2)
        u3 = self.up3(u2, s1)
        
        final_features = torch.cat([u3, x_inc], dim=1)
        
        final_merged = self.final_merge_conv(final_features)
        logits = self.final_conv(final_merged)
        
        return logits


def P3D_ResUNet18(in_channels=1, n_classes=20, base_c=32):
    """
    Constructs a P3D-ResUNet-18 model.
    ResNet18 layers: [2, 2, 2, 2]
    """
    return P3D_ResUNet(P3DResNetBasicBlock, [2, 2, 2, 2], in_channels, n_classes, base_c)

def P3D_ResUNet34(in_channels=1, n_classes=20, base_c=32):
    """
    Constructs a P3D-ResUNet-34 model.
    ResNet34 layers: [3, 4, 6, 3]
    """
    return P3D_ResUNet(P3DResNetBasicBlock, [3, 4, 6, 3], in_channels, n_classes, base_c)

def P3D_ResUNetX(in_channels=1, n_classes=20, base_c=32, layers=[2, 2, 2, 2]):
    """
    Constructs a P3D-ResUNet-18 model.
    ResNet18 layers: [2, 2, 2, 2]
    """
    return P3D_ResUNet(P3DResNetBasicBlock, layers, in_channels, n_classes, base_c)

@SEGMENTORS.register_module()
class VoxelEncoderDecoder(BaseSegmentor):
    def __init__(self,
                train_cfg=None,
                test_cfg=None,
                init_cfg=dict(
                     type='Normal', std=0.01),
                ignore_index=255,
                loss_decode=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=False,
                     loss_weight=1.0),
                num_classes=5,
                resolution=64,
                base_r=2,
                in_channels=1,
                layers=[2, 2, 2, 2],
                pretrained=None):
        super(VoxelEncoderDecoder, self).__init__(init_cfg)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.model = P3D_ResUNetX(in_channels=in_channels, n_classes=num_classes, base_c=base_r, layers=layers)
        self.num_classes = num_classes
        # init loss
        self.loss_decode = build_loss(loss_decode)
        self.ignore_index = ignore_index
        self.resolution = resolution

    def forward_train(self, img, img_metas, gt_semantic_seg):
        logits = self.encode_decode(img.unsqueeze(1), img_metas) # [B, C, D,H,W] TODO
        batch = logits.shape[0]
        logits = logits.reshape(batch, self.num_classes, self.resolution**2, self.resolution)
        
        losses = dict()
        seg_label = gt_semantic_seg.squeeze(1)
        seg_label = seg_label.reshape(batch, -1, self.resolution)
        loss = self.loss_decode(logits, seg_label,ignore_index=self.ignore_index)
        losses['loss_voxel'] = loss
        losses['acc_seg'] = accuracy(
            logits, seg_label, ignore_index=self.ignore_index)
        return losses
        
    def simple_test(self, img, img_meta, **kwargs):
        logit = self.encode_decode(img.unsqueeze(1), img_meta) # TODO
        batch = logit.shape[0]
        logit = logit.reshape(batch, self.num_classes, self.resolution**2, self.resolution)
        pred_label = logit.argmax(dim=1)
        pred_label = list(pred_label.cpu().numpy())
        return pred_label

    def aug_test(self, imgs, img_metas, rescale=True):
        pred_label = self.simple_test(imgs[0], img_metas[0], rescale=rescale)
        return pred_label

    def encode_decode(self, img, img_metas):
        # pcd_utils.vis_voxel(img[0,0].cpu().numpy().transpose((2,1,0)), 'voxel_hwd.txt')
        out = self.extract_feat(img)
        return out
    
    def extract_feat(self, img):
        return self.model(img)

    def forward_dummy(self, img):
        """Dummy forward function."""
        seg_logit = self.encode_decode(img, None)

        return seg_logit