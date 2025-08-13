# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule

from ..builder import HEADS
from .decode_head import BaseDecodeHead
from mmseg.ops import resize
from mmcv.runner import BaseModule, auto_fp16, force_fp32
from ..losses import accuracy
from ..builder import build_loss
from mmseg.core import eval_metrics, intersect_and_union


@HEADS.register_module()
class FCNHead(BaseDecodeHead):
    """Fully Convolution Networks for Semantic Segmentation.

    This head is implemented of `FCNNet <https://arxiv.org/abs/1411.4038>`_.

    Args:
        num_convs (int): Number of convs in the head. Default: 2.
        kernel_size (int): The kernel size for convs in the head. Default: 3.
        concat_input (bool): Whether concat the input and output of convs
            before classification layer.
        dilation (int): The dilation rate for convs in the head. Default: 1.
    """

    def __init__(self,
                 num_convs=2,
                 kernel_size=3,
                 concat_input=True,
                 dilation=1,
                 use_DW=False,
                 **kwargs):
        assert num_convs >= 0 and dilation > 0 and isinstance(dilation, int)
        self.num_convs = num_convs
        self.concat_input = concat_input
        self.kernel_size = kernel_size
        self.use_DW = use_DW
        super(FCNHead, self).__init__(**kwargs)
        if num_convs == 0:
            assert self.in_channels == self.channels

        conv_padding = (kernel_size // 2) * dilation
        convs = []
        for i in range(num_convs):
            _in_channels = self.in_channels if i == 0 else self.channels
            if self.use_DW:
                layer = DepthwiseSeparableConvModule(
                    _in_channels,
                    self.channels,
                    kernel_size=kernel_size,
                    padding=conv_padding,
                    dilation=dilation,
                    norm_cfg=self.norm_cfg,
                    dw_act_cfg=None)
            else:
                layer = ConvModule(
                    _in_channels,
                    self.channels,
                    kernel_size=kernel_size,
                    padding=conv_padding,
                    dilation=dilation,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg)
            convs.append(layer)

        if len(convs) == 0:
            self.convs = nn.Identity()
        else:
            self.convs = nn.Sequential(*convs)
        if self.concat_input:
            if self.use_DW:
                self.conv_cat = DepthwiseSeparableConvModule(
                    self.in_channels + self.channels,
                    self.channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                    dw_act_cfg=None)
            else:
                self.conv_cat = ConvModule(
                    self.in_channels + self.channels,
                    self.channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg)

    def _forward_feature(self, inputs):
        """Forward function for feature maps before classifying each pixel with
        ``self.cls_seg`` fc.

        Args:
            inputs (list[Tensor]): List of multi-level img features.

        Returns:
            feats (Tensor): A tensor of shape (batch_size, self.channels,
                H, W) which is feature map for last layer of decoder head.
        """
        x = self._transform_inputs(inputs)
        feats = self.convs(x)
        if self.concat_input:
            feats = self.conv_cat(torch.cat([x, feats], dim=1))
        return feats

    def forward(self, inputs):
        """Forward function."""
        output = self._forward_feature(inputs)
        output = self.cls_seg(output)
        return output


@HEADS.register_module()
class FCNHead_occupancy(FCNHead):

    def __init__(self,
                 num_convs=2,
                 kernel_size=3,
                 concat_input=True,
                 dilation=1,
                 use_DW=False,
                 channels=64,
                 resolution=224,
                 **kwargs):
        super().__init__(
            num_convs,
            kernel_size,
            concat_input,
            dilation,
            use_DW,
            channels=channels,
            **kwargs)
        self.resolution = resolution
        self.conv_seg = nn.Conv2d(
            channels, self.out_channels * resolution, kernel_size=1)

    def cls_seg(self, feat):
        """Classify each pixel."""
        if self.dropout is not None:
            feat = self.dropout(feat)
        output = self.conv_seg(feat)
        return output

    def forward(self, inputs):
        """Forward function."""

        output = self._forward_feature(inputs)

        seg_logit = self.cls_seg(output)
        seg_logit = resize(
            input=seg_logit,
            size=[self.resolution, self.resolution],
            mode=self.resize_mode,
            align_corners=self.align_corners)

        batch, _, h, w = seg_logit.shape # batch,cls*D,H,W
        seg_logit = torch.permute(seg_logit, (0, 2, 3, 1)) # batch,H,W,cls*D
        seg_logit = seg_logit.reshape(batch, h, w, self.resolution, # batch,H,W,D,cls
                                      self.num_classes)
        seg_logit = torch.permute(seg_logit, (0, 4, 1, 2, 3))  # batch,cls,H,W,D

        batch, num_classes, l, w, h = seg_logit.shape
        seg_logit = seg_logit.reshape(batch, num_classes, l * w, h) # batch,cls,H*W,D
        return seg_logit

    @force_fp32(apply_to=('seg_logit', ))
    def losses(self, seg_logit, seg_label):
        """Compute segmentation loss."""
        loss = dict()

        batch = seg_logit.shape[0]
        if self.sampler is not None:
            seg_weight = self.sampler.sample(seg_logit, seg_label)
        else:
            seg_weight = None

        seg_label = seg_label.squeeze(1) # batch,D,H,W
        seg_label = seg_label.reshape(batch, -1, self.resolution) # batch,D*H,W

        if not isinstance(self.loss_decode, nn.ModuleList):
            losses_decode = [self.loss_decode]
        else:
            losses_decode = self.loss_decode
        for loss_decode in losses_decode:
            if loss_decode.loss_name not in loss:
                loss[loss_decode.loss_name] = loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)
            else:
                loss[loss_decode.loss_name] += loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)

        loss['acc_seg'] = accuracy(
            seg_logit, seg_label, ignore_index=self.ignore_index)
        return loss

@HEADS.register_module()
class FCNHead_occupancy_v2(FCNHead_occupancy):

    def __init__(self,
                 num_convs=2,
                 kernel_size=3,
                 concat_input=True,
                 dilation=1,
                 use_DW=False,
                 channels=64,
                 resolution=224,
                 **kwargs):
        super().__init__(
            num_convs,
            kernel_size,
            concat_input,
            dilation,
            use_DW,
            channels=channels,
            **kwargs)
        self.resolution = resolution

    def forward(self, inputs):
        """Forward function."""

        output = self._forward_feature(inputs)

        seg_logit = self.cls_seg(output)
        seg_logit = resize(
            input=seg_logit,
            size=[self.resolution, self.resolution],
            mode=self.resize_mode,
            align_corners=self.align_corners) # batch,cls*D,H,W
        seg_logit = seg_logit.reshape(seg_logit.shape[0], self.num_classes, self.resolution, -1) # batch,cls,D,H*W

        return seg_logit

    @force_fp32(apply_to=('seg_logit', ))
    def losses(self, seg_logit, seg_label):
        """Compute segmentation loss."""
        loss = dict()

        batch = seg_logit.shape[0]
        if self.sampler is not None:
            seg_weight = self.sampler.sample(seg_logit, seg_label)
        else:
            seg_weight = None

        seg_label = seg_label.squeeze(1) # batch,D,H,W
        seg_label = seg_label.reshape(batch, self.resolution, -1) # batch,D,H*W

        if not isinstance(self.loss_decode, nn.ModuleList):
            losses_decode = [self.loss_decode]
        else:
            losses_decode = self.loss_decode
        for loss_decode in losses_decode:
            if loss_decode.loss_name not in loss:
                loss[loss_decode.loss_name] = loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)
            else:
                loss[loss_decode.loss_name] += loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)

        loss['acc_seg'] = accuracy(
            seg_logit, seg_label, ignore_index=self.ignore_index)
        return loss

@HEADS.register_module()
class FCNHead_occupancy_QAT(BaseModule):
    def __init__(
        self,
        resolution,
        num_classes,
        ignore_index,
        align_corners=False,
        out_channels=-1,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ):
        super().__init__()
        self.resolution = resolution
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.align_corners = align_corners
        self.out_channels = out_channels
        if isinstance(loss_decode, dict):
            self.loss_decode = build_loss(loss_decode)
        elif isinstance(loss_decode, (list, tuple)):
            self.loss_decode = nn.ModuleList()
            for loss in loss_decode:
                self.loss_decode.append(build_loss(loss))
        else:
            raise TypeError(f'loss_decode must be a dict or sequence of dict,\
                but got {type(loss_decode)}')

    def forward(self, inputs):
        """Forward function."""
        return inputs

    @force_fp32(apply_to=('seg_logit', ))
    def losses(self, seg_logit, seg_label):
        """Compute segmentation loss."""
        loss = dict()

        batch = seg_logit.shape[0]
        seg_weight = None

        seg_label = seg_label.squeeze(1)
        seg_label = seg_label.reshape(batch, -1, self.resolution)

        if not isinstance(self.loss_decode, nn.ModuleList):
            losses_decode = [self.loss_decode]
        else:
            losses_decode = self.loss_decode
        for loss_decode in losses_decode:
            if loss_decode.loss_name not in loss:
                loss[loss_decode.loss_name] = loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)
            else:
                loss[loss_decode.loss_name] += loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)

        loss['acc_seg'] = accuracy(
            seg_logit, seg_label, ignore_index=self.ignore_index)
        return loss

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
        losses = self.losses(seg_logits, gt_semantic_seg)
        return losses

    def forward_test(self, inputs, img_metas, test_cfg):
        """Forward function for testing.

        Args:
            inputs (list[Tensor]): List of multi-level img features.
            img_metas (list[dict]): List of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:Collect`.
            test_cfg (dict): The testing config.

        Returns:
            Tensor: Output segmentation map.
        """
        return self.forward(inputs)

@HEADS.register_module()
class FCNHead_occupancy_v2_QAT(FCNHead_occupancy_QAT):
    def __init__(
        self,
        resolution,
        num_classes,
        ignore_index,
        align_corners=False,
        out_channels=-1,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ):
        super().__init__(
            resolution,
            num_classes,
            ignore_index,
            align_corners,
            out_channels,
            loss_decode,
        )
    def losses(self, seg_logit, seg_label):
        """Compute segmentation loss."""
        loss = dict()

        batch = seg_logit.shape[0]
        seg_weight = None

        seg_label = seg_label.squeeze(1) # batch,D,H,W
        seg_label = seg_label.reshape(batch, self.resolution, -1) # batch,D,H*W

        if not isinstance(self.loss_decode, nn.ModuleList):
            losses_decode = [self.loss_decode]
        else:
            losses_decode = self.loss_decode
        for loss_decode in losses_decode:
            if loss_decode.loss_name not in loss:
                loss[loss_decode.loss_name] = loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)
            else:
                loss[loss_decode.loss_name] += loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)

        loss['acc_seg'] = accuracy(
            seg_logit, seg_label, ignore_index=self.ignore_index)
        return loss