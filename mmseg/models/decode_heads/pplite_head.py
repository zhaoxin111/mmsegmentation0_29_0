import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmseg.core import add_prefix

from mmseg.ops import resize
from ..builder import HEADS
from .decode_head import BaseDecodeHead


class UAFMMobile(nn.Module):
    """
    Unified Attention Fusion Module for mobile.
    Args:
        x_ch (int): The channel of x tensor, which is the low level feature.
        y_ch (int): The channel of y tensor, which is the high level feature.
        out_ch (int): The channel of output tensor.
        ksize (int, optional): The kernel size of the conv for x tensor. Default: 3.
        resize_mode (str, optional): The resize model in unsampling y tensor. Default: bilinear.
    """

    def __init__(self,
                 x_ch,
                 y_ch,
                 out_ch,
                 ksize=3,
                 resize_mode='bilinear',
                 norm_cfg=dict(type='BN', requires_grad=True)):
        super().__init__()
        self.resize_mode = resize_mode
        self.conv_x = DepthwiseSeparableConvModule(
            x_ch,
            y_ch,
            kernel_size=ksize,
            padding=ksize // 2,
            norm_cfg=norm_cfg,
            dw_act_cfg=None)
        self.conv_out = DepthwiseSeparableConvModule(
            y_ch,
            out_ch,
            kernel_size=3,
            padding=1,
            norm_cfg=norm_cfg,
            dw_act_cfg=None)

    def check(self, x, y):
        assert x.ndim == 4 and y.ndim == 4
        x_h, x_w = x.shape[2:]
        y_h, y_w = y.shape[2:]
        assert x_h >= y_h and x_w >= y_w

    def prepare(self, x, y):
        x = self.prepare_x(x, y)
        y = self.prepare_y(x, y)
        return x, y

    def prepare_x(self, x, y):
        x = self.conv_x(x)
        return x

    def prepare_y(self, x, y):
        y_up = F.interpolate(y, x.shape[2:], mode=self.resize_mode)
        return y_up

    def fuse(self, x, y):
        out = x + y
        out = self.conv_out(out)
        return out

    def forward(self, x, y):
        """
        Args:
            x (Tensor): The low level feature.
            y (Tensor): The high level feature.
        """
        self.check(x, y)
        x, y = self.prepare(x, y)
        out = self.fuse(x, y)
        return out


@HEADS.register_module()
class MobileSegHead(BaseDecodeHead):
    """
    The head of MobileSeg.

    Args:
        backbone_out_chs (List(Tensor)): The channels of output tensors in the backbone.
        arm_out_chs (List(int)): The out channels of each arm module.
        cm_bin_sizes (List(int)): The bin size of context module.
        cm_out_ch (int): The output channel of the last context module.
        arm_type (str): The type of attention refinement module.
        resize_mode (str): The resize mode for the upsampling operation in decoder.
    """

    def __init__(
            self,
            in_channels=[24, 40, 112, 160],
            channels=128,
            arm_out_chs=[32, 64, 96, 128],
            cm_bin_sizes=[1, 2, 4],
            seg_head_inter_chs=[16, 32, 32, 32],
            num_aux_head=1,
            cm_out_ch=128,
            arm_type='UAFMMobile',
            resize_mode='bilinear',
            use_last_fuse=True,
            norm_cfg=None,
            num_convs=1,
            weight_list=None,  # 不同分支损失权重
            **kwargs):
        super(MobileSegHead, self).__init__(
            in_channels=in_channels, channels=channels, **kwargs)
        self.weight_list = weight_list if weight_list else [1] * (
            len(num_aux_head) + 1)
        assert len(weight_list) == num_aux_head + 1
        backbone_out_chs = in_channels
        self.resize_mode = resize_mode
        self.num_aux_head = num_aux_head
        self.cm = MobileContextModule(
            backbone_out_chs[-1],
            cm_out_ch,
            cm_out_ch,
            cm_bin_sizes,
            norm_cfg=norm_cfg,
            resize_mode=self.resize_mode)

        self.arm_list = nn.ModuleList()  # [..., arm8, arm16, arm32]
        for i in range(len(backbone_out_chs)):
            low_chs = backbone_out_chs[i]
            high_ch = cm_out_ch if i == len(
                backbone_out_chs) - 1 else arm_out_chs[i + 1]
            out_ch = arm_out_chs[i]
            arm = UAFMMobile(
                low_chs,
                high_ch,
                out_ch,
                ksize=3,
                resize_mode=resize_mode,
                norm_cfg=norm_cfg)
            self.arm_list.append(arm)

        self.use_last_fuse = use_last_fuse
        if self.use_last_fuse:
            self.fuse_convs = nn.ModuleList()
            for i in range(1, len(arm_out_chs)):
                conv = DepthwiseSeparableConvModule(
                    arm_out_chs[i],
                    arm_out_chs[0],
                    kernel_size=3,
                    padding=1,
                    norm_cfg=norm_cfg,
                    dw_act_cfg=None)
                self.fuse_convs.append(conv)
            self.last_conv = DepthwiseSeparableConvModule(
                len(arm_out_chs) * arm_out_chs[0],
                arm_out_chs[0],
                kernel_size=3,
                padding=1,
                norm_cfg=norm_cfg,
                dw_act_cfg=None)
        self.conv_seg_list = nn.ModuleList()
        for in_ch, mid_ch in zip(arm_out_chs, seg_head_inter_chs):
            self.conv_seg_list.append(
                SegHead(
                    in_ch,
                    mid_ch,
                    self.num_classes,
                    dropout_ratio=self.dropout_ratio,
                    norm_cfg=norm_cfg,
                    num_convs=num_convs))

    def _forward_feature(self, in_feat_list):
        """
        Args:
            in_feat_list (List(Tensor)): Such as [x2, x4, x8, x16, x32].
                x2, x4 and x8 are optional.
        Returns:
            out_feat_list (List(Tensor)): Such as [x2, x4, x8, x16, x32].
                x2, x4 and x8 are optional.
                The length of in_feat_list and out_feat_list are the same.
        """

        high_feat = self.cm(in_feat_list[-1])
        out_feat_list = []

        for i in reversed(range(len(in_feat_list))):
            low_feat = in_feat_list[i]
            arm = self.arm_list[i]
            high_feat = arm(low_feat, high_feat)
            out_feat_list.insert(0, high_feat)

        if self.use_last_fuse:
            x_list = [out_feat_list[0]]
            size = out_feat_list[0].shape[2:]
            for i, (x, conv) in enumerate(
                    zip(out_feat_list[1:], self.fuse_convs)):
                x = conv(x)
                # x = F.interpolate(
                #     x, size=size, mode=self.resize_mode, align_corners=False)
                x = resize(
                    x,
                    size=size,
                    mode=self.resize_mode,
                    align_corners=self.align_corners)
                x_list.append(x)
            x = torch.concat(x_list, axis=1)
            x = self.last_conv(x)
            out_feat_list[0] = x

        return out_feat_list

    def forward(self, inputs):
        """Forward function."""
        features = self._forward_feature(inputs)
        output = []
        if self.training:
            for i in range(len(inputs)):
                output.append(self.conv_seg_list[i](features[i]))
        else:
            output = self.conv_seg_list[0](features[0])
        # output = self.conv_seg_list[0](features[0])
        return output

    def forward_train(self, inputs, img_metas, gt_semantic_seg, train_cfg):
        """Forward function for training.
        Args:
            inputs (list[Tensor]): List of multi-level img features.
            img_metas (list[dict]): List of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:Collect`.
            gt_semantic_seg (Tensor): Semantic segmentation masks
                used if the architecture supports semantic segmentation task.
            train_cfg (dict): The training config.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        seg_logits = self(inputs)
        losses = dict()
        if not isinstance(seg_logits, list):
            losses = self.losses(seg_logits, gt_semantic_seg)
        else:
            for idx in range(self.num_aux_head + 1):
                loss = self.losses(seg_logits[idx], gt_semantic_seg)
                for key, value in loss.items():
                    if 'loss' in key:
                        loss[key] = value * self.weight_list[idx]
                if idx > 0:
                    losses.update(add_prefix(loss, f'aux_{idx}'))
                else:
                    losses.update(loss)
        return losses


class SegHead(nn.Module):

    def __init__(self,
                 in_chan,
                 mid_chan,
                 n_classes,
                 dropout_ratio=0,
                 norm_cfg=None,
                 num_convs=1):
        super().__init__()
        conv_list = nn.ModuleList()
        for i in range(num_convs):
            if i == 0:
                layer = DepthwiseSeparableConvModule(
                    in_chan,
                    mid_chan,
                    kernel_size=3,
                    norm_cfg=norm_cfg,
                    padding=1,
                    dw_act_cfg=None)
            else:
                layer = DepthwiseSeparableConvModule(
                    mid_chan,
                    mid_chan,
                    kernel_size=3,
                    norm_cfg=norm_cfg,
                    padding=1,
                    dw_act_cfg=None)
            conv_list.append(layer)
        self.conv = nn.Sequential(*conv_list)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1)
        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None

    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.conv_out(x)
        return x


class MobileContextModule(nn.Module):
    """
    Context Module for Mobile Model.

    Args:
        in_channels (int): The number of input channels to pyramid pooling module.
        inter_channels (int): The number of inter channels to pyramid pooling module.
        out_channels (int): The number of output channels after pyramid pooling module.
        bin_sizes (tuple, optional): The out size of pooled feature maps. Default: (1, 3).
        align_corners (bool): An argument of F.interpolate. It should be set to False
            when the output size of feature is even, e.g. 1024x512, otherwise it is True, e.g. 769x769.
    """

    def __init__(self,
                 in_channels,
                 inter_channels,
                 out_channels,
                 bin_sizes,
                 norm_cfg,
                 align_corners=False,
                 resize_mode='bilinear'):
        super().__init__()
        self.norm_cfg = norm_cfg
        self.resize_mode = resize_mode
        self.stages = nn.ModuleList([
            self._make_stage(in_channels, inter_channels, size)
            for size in bin_sizes
        ])

        self.conv_out = DepthwiseSeparableConvModule(
            in_channels=inter_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            norm_cfg=norm_cfg,
            dw_act_cfg=None)

        self.align_corners = align_corners

    def _make_stage(self, in_channels, out_channels, size):
        prior = nn.AdaptiveAvgPool2d(output_size=size)
        conv = ConvModule(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            norm_cfg=self.norm_cfg)
        return nn.Sequential(prior, conv)

    def forward(self, input):
        out = None
        input_shape = input.shape[2:]

        for stage in self.stages:
            x = stage(input)
            # x = F.interpolate(
            #     x,
            #     input_shape,
            #     mode=self.resize_mode,
            #     align_corners=self.align_corners)
            x = resize(
                x,
                input_shape,
                mode=self.resize_mode,
                align_corners=self.align_corners)
            if out is None:
                out = x
            else:
                out += x

        out = self.conv_out(out)
        return out


# x1 = torch.randn((2, 24, 224 // 4, 224 // 4))
# x2 = torch.randn((2, 40, 224 // 8, 224 // 8))
# x3 = torch.randn((2, 112, 224 // 16, 224 // 16))
# x4 = torch.randn((2, 160, 224 // 32, 224 // 32))

# x = [x1, x2, x3, x4]
# backbone_out_chs = [24, 40, 112, 160]
# arm_out_chs = [32, 64, 96, 128]
# cm_bin_sizes = [1, 2, 4]
# cm_out_ch = 128
# arm_type = 'UAFMMobile'
# resize_mode = 'bilinear'
# use_last_fuse = True
# layer = MobileSegHead(
#     backbone_out_chs=backbone_out_chs,
#     arm_out_chs=arm_out_chs,
#     cm_bin_sizes=cm_bin_sizes,
#     cm_out_ch=cm_out_ch,
#     use_last_fuse=use_last_fuse,
#     arm_type=arm_type,
#     resize_mode=resize_mode)

# out = layer(x)
# print('done')