import torch
import torch.nn
import torch.functional
import torch.nn.functional
import torch.quantization
import torch.nn.quantized
from mmseg.models.builder import BACKBONES
from mmcv.runner import BaseModule
from mmseg.utils import get_root_logger
from .utils import channel_shuffle, load_checkpoint


@BACKBONES.register_module()
class HR18s_FCN(BaseModule):

    def __init__(self, pretrained=None):
        super().__init__()
        self.pretrained = pretrained
        self.fake_quant_0 = torch.quantization.QuantStub()
        self.backbone_conv1 = torch.nn.Conv2d(
            224,
            64,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_bn1 = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_relu = torch.nn.ReLU(inplace=True)
        self.backbone_conv2 = torch.nn.Conv2d(
            64,
            64,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_bn2 = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer1_0_conv1 = torch.nn.Conv2d(
            64, 64, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer1_0_bn1 = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer1_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_layer1_0_conv2 = torch.nn.Conv2d(
            64,
            64,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_layer1_0_bn2 = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer1_0_conv3 = torch.nn.Conv2d(
            64, 256, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer1_0_bn3 = torch.nn.BatchNorm2d(
            256,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer1_0_downsample_0 = torch.nn.Conv2d(
            64, 256, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer1_0_downsample_1 = torch.nn.BatchNorm2d(
            256,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer1_1_conv1 = torch.nn.Conv2d(
            256, 64, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer1_1_bn1 = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer1_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_layer1_1_conv2 = torch.nn.Conv2d(
            64,
            64,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_layer1_1_bn2 = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer1_1_conv3 = torch.nn.Conv2d(
            64, 256, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer1_1_bn3 = torch.nn.BatchNorm2d(
            256,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_transition1_0_0 = torch.nn.Conv2d(
            256,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_transition1_0_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_transition1_0_2 = torch.nn.ReLU(inplace=True)
        self.backbone_transition1_1_0_0 = torch.nn.Conv2d(
            256,
            36,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_transition1_1_0_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_transition1_1_0_2 = torch.nn.ReLU(inplace=True)
        self.backbone_stage2_0_branches_0_0_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage2_0_branches_0_0_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage2_0_branches_0_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage2_0_branches_0_0_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage2_0_branches_0_0_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage2_0_branches_0_1_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage2_0_branches_0_1_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage2_0_branches_0_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage2_0_branches_0_1_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage2_0_branches_0_1_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage2_0_branches_1_0_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage2_0_branches_1_0_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage2_0_branches_1_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage2_0_branches_1_0_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage2_0_branches_1_0_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage2_0_branches_1_1_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage2_0_branches_1_1_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage2_0_branches_1_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage2_0_branches_1_1_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage2_0_branches_1_1_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage2_0_fuse_layers_0_1_0 = torch.nn.Conv2d(
            36, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage2_0_fuse_layers_0_1_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage2_0_fuse_layers_1_0_0_0 = torch.nn.Conv2d(
            18,
            36,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage2_0_fuse_layers_1_0_0_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_transition2_2_0_0 = torch.nn.Conv2d(
            36,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_transition2_2_0_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_transition2_2_0_2 = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_0_branches_0_0_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_0_0_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_0_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_0_branches_0_0_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_0_0_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_0_1_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_0_1_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_0_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_0_branches_0_1_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_0_1_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_1_0_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_1_0_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_1_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_0_branches_1_0_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_1_0_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_1_1_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_1_1_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_1_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_0_branches_1_1_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_1_1_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_2_0_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_2_0_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_2_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_0_branches_2_0_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_2_0_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_2_1_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_2_1_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_branches_2_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_0_branches_2_1_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_branches_2_1_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_fuse_layers_0_1_0 = torch.nn.Conv2d(
            36, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage3_0_fuse_layers_0_1_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_fuse_layers_0_2_0 = torch.nn.Conv2d(
            72, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage3_0_fuse_layers_0_2_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_fuse_layers_1_0_0_0 = torch.nn.Conv2d(
            18,
            36,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_fuse_layers_1_0_0_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_fuse_layers_1_2_0 = torch.nn.Conv2d(
            72, 36, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage3_0_fuse_layers_1_2_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_fuse_layers_2_0_0_0 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_fuse_layers_2_0_0_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_fuse_layers_2_0_0_2 = torch.nn.ReLU()
        self.backbone_stage3_0_fuse_layers_2_0_1_0 = torch.nn.Conv2d(
            18,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_fuse_layers_2_0_1_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_0_fuse_layers_2_1_0_0 = torch.nn.Conv2d(
            36,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_0_fuse_layers_2_1_0_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_0_0_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_0_0_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_0_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_1_branches_0_0_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_0_0_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_0_1_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_0_1_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_0_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_1_branches_0_1_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_0_1_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_1_0_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_1_0_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_1_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_1_branches_1_0_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_1_0_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_1_1_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_1_1_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_1_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_1_branches_1_1_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_1_1_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_2_0_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_2_0_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_2_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_1_branches_2_0_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_2_0_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_2_1_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_2_1_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_branches_2_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_1_branches_2_1_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_branches_2_1_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_fuse_layers_0_1_0 = torch.nn.Conv2d(
            36, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage3_1_fuse_layers_0_1_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_fuse_layers_0_2_0 = torch.nn.Conv2d(
            72, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage3_1_fuse_layers_0_2_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_fuse_layers_1_0_0_0 = torch.nn.Conv2d(
            18,
            36,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_fuse_layers_1_0_0_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_fuse_layers_1_2_0 = torch.nn.Conv2d(
            72, 36, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage3_1_fuse_layers_1_2_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_fuse_layers_2_0_0_0 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_fuse_layers_2_0_0_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_fuse_layers_2_0_0_2 = torch.nn.ReLU()
        self.backbone_stage3_1_fuse_layers_2_0_1_0 = torch.nn.Conv2d(
            18,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_fuse_layers_2_0_1_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_1_fuse_layers_2_1_0_0 = torch.nn.Conv2d(
            36,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_1_fuse_layers_2_1_0_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_0_0_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_0_0_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_0_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_2_branches_0_0_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_0_0_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_0_1_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_0_1_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_0_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_2_branches_0_1_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_0_1_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_1_0_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_1_0_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_1_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_2_branches_1_0_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_1_0_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_1_1_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_1_1_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_1_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_2_branches_1_1_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_1_1_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_2_0_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_2_0_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_2_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_2_branches_2_0_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_2_0_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_2_1_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_2_1_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_branches_2_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage3_2_branches_2_1_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_branches_2_1_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_fuse_layers_0_1_0 = torch.nn.Conv2d(
            36, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage3_2_fuse_layers_0_1_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_fuse_layers_0_2_0 = torch.nn.Conv2d(
            72, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage3_2_fuse_layers_0_2_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_fuse_layers_1_0_0_0 = torch.nn.Conv2d(
            18,
            36,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_fuse_layers_1_0_0_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_fuse_layers_1_2_0 = torch.nn.Conv2d(
            72, 36, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage3_2_fuse_layers_1_2_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_fuse_layers_2_0_0_0 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_fuse_layers_2_0_0_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_fuse_layers_2_0_0_2 = torch.nn.ReLU()
        self.backbone_stage3_2_fuse_layers_2_0_1_0 = torch.nn.Conv2d(
            18,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_fuse_layers_2_0_1_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage3_2_fuse_layers_2_1_0_0 = torch.nn.Conv2d(
            36,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage3_2_fuse_layers_2_1_0_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_transition3_3_0_0 = torch.nn.Conv2d(
            72,
            144,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_transition3_3_0_1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_transition3_3_0_2 = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_0_branches_0_0_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_0_0_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_0_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_0_branches_0_0_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_0_0_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_0_1_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_0_1_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_0_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_0_branches_0_1_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_0_1_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_1_0_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_1_0_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_1_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_0_branches_1_0_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_1_0_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_1_1_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_1_1_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_1_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_0_branches_1_1_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_1_1_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_2_0_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_2_0_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_2_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_0_branches_2_0_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_2_0_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_2_1_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_2_1_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_2_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_0_branches_2_1_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_2_1_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_branches_3_0_conv1 = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_3_0_bn1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_0_branches_3_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_0_branches_3_0_conv2 = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_3_0_bn2 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_0_branches_3_1_conv1 = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_3_1_bn1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_0_branches_3_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_0_branches_3_1_conv2 = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_branches_3_1_bn2 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_0_1_0 = torch.nn.Conv2d(
            36, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_0_fuse_layers_0_1_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_0_2_0 = torch.nn.Conv2d(
            72, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_0_fuse_layers_0_2_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_0_3_0 = torch.nn.Conv2d(
            144, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_0_fuse_layers_0_3_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_1_0_0_0 = torch.nn.Conv2d(
            18,
            36,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_1_0_0_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_1_2_0 = torch.nn.Conv2d(
            72, 36, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_0_fuse_layers_1_2_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_1_3_0 = torch.nn.Conv2d(
            144, 36, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_0_fuse_layers_1_3_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_2_0_0_0 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_2_0_0_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_2_0_0_2 = torch.nn.ReLU()
        self.backbone_stage4_0_fuse_layers_2_0_1_0 = torch.nn.Conv2d(
            18,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_2_0_1_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_2_1_0_0 = torch.nn.Conv2d(
            36,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_2_1_0_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_2_3_0 = torch.nn.Conv2d(
            144, 72, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_0_fuse_layers_2_3_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_3_0_0_0 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_3_0_0_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_3_0_0_2 = torch.nn.ReLU()
        self.backbone_stage4_0_fuse_layers_3_0_1_0 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_3_0_1_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_3_0_1_2 = torch.nn.ReLU()
        self.backbone_stage4_0_fuse_layers_3_0_2_0 = torch.nn.Conv2d(
            18,
            144,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_3_0_2_1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_3_1_0_0 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_3_1_0_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_3_1_0_2 = torch.nn.ReLU()
        self.backbone_stage4_0_fuse_layers_3_1_1_0 = torch.nn.Conv2d(
            36,
            144,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_3_1_1_1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_0_fuse_layers_3_2_0_0 = torch.nn.Conv2d(
            72,
            144,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_0_fuse_layers_3_2_0_1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_1_branches_0_0_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_0_0_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_0_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_1_branches_0_0_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_0_0_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_0_1_conv1 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_0_1_bn1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_0_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_1_branches_0_1_conv2 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_0_1_bn2 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_1_0_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_1_0_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_1_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_1_branches_1_0_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_1_0_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_1_1_conv1 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_1_1_bn1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_1_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_1_branches_1_1_conv2 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_1_1_bn2 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_2_0_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_2_0_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_2_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_1_branches_2_0_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_2_0_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_2_1_conv1 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_2_1_bn1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_2_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_1_branches_2_1_conv2 = torch.nn.Conv2d(
            72,
            72,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_2_1_bn2 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_branches_3_0_conv1 = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_3_0_bn1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_1_branches_3_0_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_1_branches_3_0_conv2 = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_3_0_bn2 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_1_branches_3_1_conv1 = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_3_1_bn1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_1_branches_3_1_relu = torch.nn.ReLU(inplace=True)
        self.backbone_stage4_1_branches_3_1_conv2 = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_branches_3_1_bn2 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_0_1_0 = torch.nn.Conv2d(
            36, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_1_fuse_layers_0_1_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_0_2_0 = torch.nn.Conv2d(
            72, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_1_fuse_layers_0_2_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_0_3_0 = torch.nn.Conv2d(
            144, 18, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_1_fuse_layers_0_3_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_1_0_0_0 = torch.nn.Conv2d(
            18,
            36,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_1_0_0_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_1_2_0 = torch.nn.Conv2d(
            72, 36, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_1_fuse_layers_1_2_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_1_3_0 = torch.nn.Conv2d(
            144, 36, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_1_fuse_layers_1_3_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_2_0_0_0 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_2_0_0_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_2_0_0_2 = torch.nn.ReLU()
        self.backbone_stage4_1_fuse_layers_2_0_1_0 = torch.nn.Conv2d(
            18,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_2_0_1_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_2_1_0_0 = torch.nn.Conv2d(
            36,
            72,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_2_1_0_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_2_3_0 = torch.nn.Conv2d(
            144, 72, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_stage4_1_fuse_layers_2_3_1 = torch.nn.BatchNorm2d(
            72, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_3_0_0_0 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_3_0_0_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_3_0_0_2 = torch.nn.ReLU()
        self.backbone_stage4_1_fuse_layers_3_0_1_0 = torch.nn.Conv2d(
            18,
            18,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_3_0_1_1 = torch.nn.BatchNorm2d(
            18, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_3_0_1_2 = torch.nn.ReLU()
        self.backbone_stage4_1_fuse_layers_3_0_2_0 = torch.nn.Conv2d(
            18,
            144,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_3_0_2_1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_3_1_0_0 = torch.nn.Conv2d(
            36,
            36,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_3_1_0_1 = torch.nn.BatchNorm2d(
            36, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_3_1_0_2 = torch.nn.ReLU()
        self.backbone_stage4_1_fuse_layers_3_1_1_0 = torch.nn.Conv2d(
            36,
            144,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_3_1_1_1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_stage4_1_fuse_layers_3_2_0_0 = torch.nn.Conv2d(
            72,
            144,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stage4_1_fuse_layers_3_2_0_1 = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_0_depthwise_conv_conv = torch.nn.Conv2d(
            270,
            270,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=270,
            bias=False)
        self.decode_head_convs_0_depthwise_conv_bn = torch.nn.BatchNorm2d(
            270,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_0_pointwise_conv_conv = torch.nn.Conv2d(
            270, 270, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_convs_0_pointwise_conv_bn = torch.nn.BatchNorm2d(
            270,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_0_pointwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_convs_1_depthwise_conv_conv = torch.nn.Conv2d(
            270,
            270,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=270,
            bias=False)
        self.decode_head_convs_1_depthwise_conv_bn = torch.nn.BatchNorm2d(
            270,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_1_pointwise_conv_conv = torch.nn.Conv2d(
            270, 270, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_convs_1_pointwise_conv_bn = torch.nn.BatchNorm2d(
            270,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_1_pointwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_convs_2_depthwise_conv_conv = torch.nn.Conv2d(
            270,
            270,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=270,
            bias=False)
        self.decode_head_convs_2_depthwise_conv_bn = torch.nn.BatchNorm2d(
            270,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_2_pointwise_conv_conv = torch.nn.Conv2d(
            270, 270, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_convs_2_pointwise_conv_bn = torch.nn.BatchNorm2d(
            270,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_2_pointwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_conv_seg = torch.nn.Conv2d(
            270, 1344, kernel_size=(1, 1), stride=(1, 1))
        self.fake_dequant_0 = torch.quantization.DeQuantStub()
        self.float_functional_simple_0 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_1 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_2 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_3 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_4 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_5 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_6 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_7 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_8 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_9 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_10 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_11 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_12 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_13 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_14 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_15 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_16 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_17 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_18 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_19 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_20 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_21 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_22 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_23 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_24 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_25 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_26 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_27 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_28 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_29 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_30 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_31 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_32 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_33 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_34 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_35 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_36 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_37 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_38 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_39 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_40 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_41 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_42 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_43 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_44 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_45 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_46 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_47 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_48 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_49 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_50 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_51 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_52 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_53 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_54 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_55 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_56 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_57 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_58 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_59 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_60 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_61 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_62 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_63 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_64 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_65 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_66 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_67 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_68 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_69 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_70 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_71 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_72 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_73 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_74 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_75 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_76 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_77 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_78 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_79 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_80 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_81 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_82 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_83 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_84 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_85 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_86 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_87 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_88 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_89 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_90 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_91 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_92 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_93 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_94 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_95 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_96 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_97 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_98 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_99 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_100 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_101 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_102 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_103 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_104 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_105 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_106 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_107 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_108 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_109 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_110 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_111 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_112 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_113 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_114 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_115 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_116 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_117 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_118 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_119 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_120 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_121 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_122 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_123 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_124 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_125 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_126 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_127 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_128 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_129 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_130 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_131 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_132 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_133 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_134 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_135 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_136 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_137 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_138 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_139 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_140 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_141 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_142 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_143 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_144 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_145 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_146 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_147 = torch.nn.quantized.FloatFunctional()

        # logger = get_root_logger()
        if pretrained:
            load_checkpoint(self, pretrained, strict=False, logger=None)

    def forward(self, input_0_f):
        fake_quant_0 = self.fake_quant_0(input_0_f)
        input_0_f = None
        backbone_conv1 = self.backbone_conv1(fake_quant_0)
        fake_quant_0 = None
        backbone_bn1 = self.backbone_bn1(backbone_conv1)
        backbone_conv1 = None
        backbone_relu = self.backbone_relu(backbone_bn1)
        backbone_bn1 = None
        backbone_conv2 = self.backbone_conv2(backbone_relu)
        backbone_relu = None
        backbone_bn2 = self.backbone_bn2(backbone_conv2)
        backbone_conv2 = None
        backbone_relu_1 = self.backbone_relu(backbone_bn2)
        backbone_bn2 = None
        backbone_layer1_0_conv1 = self.backbone_layer1_0_conv1(backbone_relu_1)
        backbone_layer1_0_bn1 = self.backbone_layer1_0_bn1(
            backbone_layer1_0_conv1)
        backbone_layer1_0_conv1 = None
        backbone_layer1_0_relu = self.backbone_layer1_0_relu(
            backbone_layer1_0_bn1)
        backbone_layer1_0_bn1 = None
        backbone_layer1_0_conv2 = self.backbone_layer1_0_conv2(
            backbone_layer1_0_relu)
        backbone_layer1_0_relu = None
        backbone_layer1_0_bn2 = self.backbone_layer1_0_bn2(
            backbone_layer1_0_conv2)
        backbone_layer1_0_conv2 = None
        backbone_layer1_0_relu_1 = self.backbone_layer1_0_relu(
            backbone_layer1_0_bn2)
        backbone_layer1_0_bn2 = None
        backbone_layer1_0_conv3 = self.backbone_layer1_0_conv3(
            backbone_layer1_0_relu_1)
        backbone_layer1_0_relu_1 = None
        backbone_layer1_0_bn3 = self.backbone_layer1_0_bn3(
            backbone_layer1_0_conv3)
        backbone_layer1_0_conv3 = None
        backbone_layer1_0_downsample_0 = self.backbone_layer1_0_downsample_0(
            backbone_relu_1)
        backbone_relu_1 = None
        backbone_layer1_0_downsample_1 = self.backbone_layer1_0_downsample_1(
            backbone_layer1_0_downsample_0)
        backbone_layer1_0_downsample_0 = None
        add_0_f = self.float_functional_simple_0.add_relu(
            backbone_layer1_0_bn3, backbone_layer1_0_downsample_1)
        backbone_layer1_0_bn3 = None
        backbone_layer1_0_downsample_1 = None
        backbone_layer1_1_conv1 = self.backbone_layer1_1_conv1(add_0_f)
        backbone_layer1_1_bn1 = self.backbone_layer1_1_bn1(
            backbone_layer1_1_conv1)
        backbone_layer1_1_conv1 = None
        backbone_layer1_1_relu = self.backbone_layer1_1_relu(
            backbone_layer1_1_bn1)
        backbone_layer1_1_bn1 = None
        backbone_layer1_1_conv2 = self.backbone_layer1_1_conv2(
            backbone_layer1_1_relu)
        backbone_layer1_1_relu = None
        backbone_layer1_1_bn2 = self.backbone_layer1_1_bn2(
            backbone_layer1_1_conv2)
        backbone_layer1_1_conv2 = None
        backbone_layer1_1_relu_1 = self.backbone_layer1_1_relu(
            backbone_layer1_1_bn2)
        backbone_layer1_1_bn2 = None
        backbone_layer1_1_conv3 = self.backbone_layer1_1_conv3(
            backbone_layer1_1_relu_1)
        backbone_layer1_1_relu_1 = None
        backbone_layer1_1_bn3 = self.backbone_layer1_1_bn3(
            backbone_layer1_1_conv3)
        backbone_layer1_1_conv3 = None
        add_1_f = self.float_functional_simple_1.add_relu(
            backbone_layer1_1_bn3, add_0_f)
        backbone_layer1_1_bn3 = None
        add_0_f = None
        backbone_transition1_0_0 = self.backbone_transition1_0_0(add_1_f)
        backbone_transition1_0_1 = self.backbone_transition1_0_1(
            backbone_transition1_0_0)
        backbone_transition1_0_0 = None
        backbone_transition1_0_2 = self.backbone_transition1_0_2(
            backbone_transition1_0_1)
        backbone_transition1_0_1 = None
        backbone_transition1_1_0_0 = self.backbone_transition1_1_0_0(add_1_f)
        add_1_f = None
        backbone_transition1_1_0_1 = self.backbone_transition1_1_0_1(
            backbone_transition1_1_0_0)
        backbone_transition1_1_0_0 = None
        backbone_transition1_1_0_2 = self.backbone_transition1_1_0_2(
            backbone_transition1_1_0_1)
        backbone_transition1_1_0_1 = None
        backbone_stage2_0_branches_0_0_conv1 = self.backbone_stage2_0_branches_0_0_conv1(
            backbone_transition1_0_2)
        backbone_stage2_0_branches_0_0_bn1 = self.backbone_stage2_0_branches_0_0_bn1(
            backbone_stage2_0_branches_0_0_conv1)
        backbone_stage2_0_branches_0_0_conv1 = None
        backbone_stage2_0_branches_0_0_relu = self.backbone_stage2_0_branches_0_0_relu(
            backbone_stage2_0_branches_0_0_bn1)
        backbone_stage2_0_branches_0_0_bn1 = None
        backbone_stage2_0_branches_0_0_conv2 = self.backbone_stage2_0_branches_0_0_conv2(
            backbone_stage2_0_branches_0_0_relu)
        backbone_stage2_0_branches_0_0_relu = None
        backbone_stage2_0_branches_0_0_bn2 = self.backbone_stage2_0_branches_0_0_bn2(
            backbone_stage2_0_branches_0_0_conv2)
        backbone_stage2_0_branches_0_0_conv2 = None
        add_2_f = self.float_functional_simple_2.add_relu(
            backbone_stage2_0_branches_0_0_bn2, backbone_transition1_0_2)
        backbone_stage2_0_branches_0_0_bn2 = None
        backbone_transition1_0_2 = None
        backbone_stage2_0_branches_0_1_conv1 = self.backbone_stage2_0_branches_0_1_conv1(
            add_2_f)
        backbone_stage2_0_branches_0_1_bn1 = self.backbone_stage2_0_branches_0_1_bn1(
            backbone_stage2_0_branches_0_1_conv1)
        backbone_stage2_0_branches_0_1_conv1 = None
        backbone_stage2_0_branches_0_1_relu = self.backbone_stage2_0_branches_0_1_relu(
            backbone_stage2_0_branches_0_1_bn1)
        backbone_stage2_0_branches_0_1_bn1 = None
        backbone_stage2_0_branches_0_1_conv2 = self.backbone_stage2_0_branches_0_1_conv2(
            backbone_stage2_0_branches_0_1_relu)
        backbone_stage2_0_branches_0_1_relu = None
        backbone_stage2_0_branches_0_1_bn2 = self.backbone_stage2_0_branches_0_1_bn2(
            backbone_stage2_0_branches_0_1_conv2)
        backbone_stage2_0_branches_0_1_conv2 = None
        add_3_f = self.float_functional_simple_3.add_relu(
            backbone_stage2_0_branches_0_1_bn2, add_2_f)
        backbone_stage2_0_branches_0_1_bn2 = None
        add_2_f = None
        backbone_stage2_0_branches_1_0_conv1 = self.backbone_stage2_0_branches_1_0_conv1(
            backbone_transition1_1_0_2)
        backbone_stage2_0_branches_1_0_bn1 = self.backbone_stage2_0_branches_1_0_bn1(
            backbone_stage2_0_branches_1_0_conv1)
        backbone_stage2_0_branches_1_0_conv1 = None
        backbone_stage2_0_branches_1_0_relu = self.backbone_stage2_0_branches_1_0_relu(
            backbone_stage2_0_branches_1_0_bn1)
        backbone_stage2_0_branches_1_0_bn1 = None
        backbone_stage2_0_branches_1_0_conv2 = self.backbone_stage2_0_branches_1_0_conv2(
            backbone_stage2_0_branches_1_0_relu)
        backbone_stage2_0_branches_1_0_relu = None
        backbone_stage2_0_branches_1_0_bn2 = self.backbone_stage2_0_branches_1_0_bn2(
            backbone_stage2_0_branches_1_0_conv2)
        backbone_stage2_0_branches_1_0_conv2 = None
        add_4_f = self.float_functional_simple_4.add_relu(
            backbone_stage2_0_branches_1_0_bn2, backbone_transition1_1_0_2)
        backbone_stage2_0_branches_1_0_bn2 = None
        backbone_transition1_1_0_2 = None
        backbone_stage2_0_branches_1_1_conv1 = self.backbone_stage2_0_branches_1_1_conv1(
            add_4_f)
        backbone_stage2_0_branches_1_1_bn1 = self.backbone_stage2_0_branches_1_1_bn1(
            backbone_stage2_0_branches_1_1_conv1)
        backbone_stage2_0_branches_1_1_conv1 = None
        backbone_stage2_0_branches_1_1_relu = self.backbone_stage2_0_branches_1_1_relu(
            backbone_stage2_0_branches_1_1_bn1)
        backbone_stage2_0_branches_1_1_bn1 = None
        backbone_stage2_0_branches_1_1_conv2 = self.backbone_stage2_0_branches_1_1_conv2(
            backbone_stage2_0_branches_1_1_relu)
        backbone_stage2_0_branches_1_1_relu = None
        backbone_stage2_0_branches_1_1_bn2 = self.backbone_stage2_0_branches_1_1_bn2(
            backbone_stage2_0_branches_1_1_conv2)
        backbone_stage2_0_branches_1_1_conv2 = None
        add_5_f = self.float_functional_simple_5.add_relu(
            backbone_stage2_0_branches_1_1_bn2, add_4_f)
        backbone_stage2_0_branches_1_1_bn2 = None
        add_4_f = None
        add_6_f = self.float_functional_simple_6.add_scalar(add_3_f, 0)
        backbone_stage2_0_fuse_layers_0_1_0 = self.backbone_stage2_0_fuse_layers_0_1_0(
            add_5_f)
        backbone_stage2_0_fuse_layers_0_1_1 = self.backbone_stage2_0_fuse_layers_0_1_1(
            backbone_stage2_0_fuse_layers_0_1_0)
        backbone_stage2_0_fuse_layers_0_1_0 = None
        shape_0_f = backbone_stage2_0_fuse_layers_0_1_1.shape
        shape_0_f = None
        interpolate_0_f = torch.nn.functional.interpolate(
            backbone_stage2_0_fuse_layers_0_1_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage2_0_fuse_layers_0_1_1 = None
        shape_1_f = interpolate_0_f.shape
        eq_0_f = shape_1_f[2].__eq__(shape_1_f[2])
        eq_1_f = shape_1_f[3].__eq__(shape_1_f[3])
        shape_1_f = None
        add_7_f = self.float_functional_simple_9.add_relu(
            add_6_f, interpolate_0_f)
        add_6_f = None
        interpolate_0_f = None
        backbone_stage2_0_fuse_layers_1_0_0_0 = self.backbone_stage2_0_fuse_layers_1_0_0_0(
            add_3_f)
        add_3_f = None
        backbone_stage2_0_fuse_layers_1_0_0_1 = self.backbone_stage2_0_fuse_layers_1_0_0_1(
            backbone_stage2_0_fuse_layers_1_0_0_0)
        backbone_stage2_0_fuse_layers_1_0_0_0 = None
        add_8_f = self.float_functional_simple_10.add_scalar(
            backbone_stage2_0_fuse_layers_1_0_0_1, 0)
        backbone_stage2_0_fuse_layers_1_0_0_1 = None
        add_9_f = self.float_functional_simple_11.add_relu(add_8_f, add_5_f)
        add_8_f = None
        add_5_f = None
        backbone_transition2_2_0_0 = self.backbone_transition2_2_0_0(add_9_f)
        backbone_transition2_2_0_1 = self.backbone_transition2_2_0_1(
            backbone_transition2_2_0_0)
        backbone_transition2_2_0_0 = None
        backbone_transition2_2_0_2 = self.backbone_transition2_2_0_2(
            backbone_transition2_2_0_1)
        backbone_transition2_2_0_1 = None
        backbone_stage3_0_branches_0_0_conv1 = self.backbone_stage3_0_branches_0_0_conv1(
            add_7_f)
        backbone_stage3_0_branches_0_0_bn1 = self.backbone_stage3_0_branches_0_0_bn1(
            backbone_stage3_0_branches_0_0_conv1)
        backbone_stage3_0_branches_0_0_conv1 = None
        backbone_stage3_0_branches_0_0_relu = self.backbone_stage3_0_branches_0_0_relu(
            backbone_stage3_0_branches_0_0_bn1)
        backbone_stage3_0_branches_0_0_bn1 = None
        backbone_stage3_0_branches_0_0_conv2 = self.backbone_stage3_0_branches_0_0_conv2(
            backbone_stage3_0_branches_0_0_relu)
        backbone_stage3_0_branches_0_0_relu = None
        backbone_stage3_0_branches_0_0_bn2 = self.backbone_stage3_0_branches_0_0_bn2(
            backbone_stage3_0_branches_0_0_conv2)
        backbone_stage3_0_branches_0_0_conv2 = None
        add_10_f = self.float_functional_simple_12.add_relu(
            backbone_stage3_0_branches_0_0_bn2, add_7_f)
        backbone_stage3_0_branches_0_0_bn2 = None
        add_7_f = None
        backbone_stage3_0_branches_0_1_conv1 = self.backbone_stage3_0_branches_0_1_conv1(
            add_10_f)
        backbone_stage3_0_branches_0_1_bn1 = self.backbone_stage3_0_branches_0_1_bn1(
            backbone_stage3_0_branches_0_1_conv1)
        backbone_stage3_0_branches_0_1_conv1 = None
        backbone_stage3_0_branches_0_1_relu = self.backbone_stage3_0_branches_0_1_relu(
            backbone_stage3_0_branches_0_1_bn1)
        backbone_stage3_0_branches_0_1_bn1 = None
        backbone_stage3_0_branches_0_1_conv2 = self.backbone_stage3_0_branches_0_1_conv2(
            backbone_stage3_0_branches_0_1_relu)
        backbone_stage3_0_branches_0_1_relu = None
        backbone_stage3_0_branches_0_1_bn2 = self.backbone_stage3_0_branches_0_1_bn2(
            backbone_stage3_0_branches_0_1_conv2)
        backbone_stage3_0_branches_0_1_conv2 = None
        add_11_f = self.float_functional_simple_13.add_relu(
            backbone_stage3_0_branches_0_1_bn2, add_10_f)
        backbone_stage3_0_branches_0_1_bn2 = None
        add_10_f = None
        backbone_stage3_0_branches_1_0_conv1 = self.backbone_stage3_0_branches_1_0_conv1(
            add_9_f)
        backbone_stage3_0_branches_1_0_bn1 = self.backbone_stage3_0_branches_1_0_bn1(
            backbone_stage3_0_branches_1_0_conv1)
        backbone_stage3_0_branches_1_0_conv1 = None
        backbone_stage3_0_branches_1_0_relu = self.backbone_stage3_0_branches_1_0_relu(
            backbone_stage3_0_branches_1_0_bn1)
        backbone_stage3_0_branches_1_0_bn1 = None
        backbone_stage3_0_branches_1_0_conv2 = self.backbone_stage3_0_branches_1_0_conv2(
            backbone_stage3_0_branches_1_0_relu)
        backbone_stage3_0_branches_1_0_relu = None
        backbone_stage3_0_branches_1_0_bn2 = self.backbone_stage3_0_branches_1_0_bn2(
            backbone_stage3_0_branches_1_0_conv2)
        backbone_stage3_0_branches_1_0_conv2 = None
        add_12_f = self.float_functional_simple_14.add_relu(
            backbone_stage3_0_branches_1_0_bn2, add_9_f)
        backbone_stage3_0_branches_1_0_bn2 = None
        add_9_f = None
        backbone_stage3_0_branches_1_1_conv1 = self.backbone_stage3_0_branches_1_1_conv1(
            add_12_f)
        backbone_stage3_0_branches_1_1_bn1 = self.backbone_stage3_0_branches_1_1_bn1(
            backbone_stage3_0_branches_1_1_conv1)
        backbone_stage3_0_branches_1_1_conv1 = None
        backbone_stage3_0_branches_1_1_relu = self.backbone_stage3_0_branches_1_1_relu(
            backbone_stage3_0_branches_1_1_bn1)
        backbone_stage3_0_branches_1_1_bn1 = None
        backbone_stage3_0_branches_1_1_conv2 = self.backbone_stage3_0_branches_1_1_conv2(
            backbone_stage3_0_branches_1_1_relu)
        backbone_stage3_0_branches_1_1_relu = None
        backbone_stage3_0_branches_1_1_bn2 = self.backbone_stage3_0_branches_1_1_bn2(
            backbone_stage3_0_branches_1_1_conv2)
        backbone_stage3_0_branches_1_1_conv2 = None
        add_13_f = self.float_functional_simple_15.add_relu(
            backbone_stage3_0_branches_1_1_bn2, add_12_f)
        backbone_stage3_0_branches_1_1_bn2 = None
        add_12_f = None
        backbone_stage3_0_branches_2_0_conv1 = self.backbone_stage3_0_branches_2_0_conv1(
            backbone_transition2_2_0_2)
        backbone_stage3_0_branches_2_0_bn1 = self.backbone_stage3_0_branches_2_0_bn1(
            backbone_stage3_0_branches_2_0_conv1)
        backbone_stage3_0_branches_2_0_conv1 = None
        backbone_stage3_0_branches_2_0_relu = self.backbone_stage3_0_branches_2_0_relu(
            backbone_stage3_0_branches_2_0_bn1)
        backbone_stage3_0_branches_2_0_bn1 = None
        backbone_stage3_0_branches_2_0_conv2 = self.backbone_stage3_0_branches_2_0_conv2(
            backbone_stage3_0_branches_2_0_relu)
        backbone_stage3_0_branches_2_0_relu = None
        backbone_stage3_0_branches_2_0_bn2 = self.backbone_stage3_0_branches_2_0_bn2(
            backbone_stage3_0_branches_2_0_conv2)
        backbone_stage3_0_branches_2_0_conv2 = None
        add_14_f = self.float_functional_simple_16.add_relu(
            backbone_stage3_0_branches_2_0_bn2, backbone_transition2_2_0_2)
        backbone_stage3_0_branches_2_0_bn2 = None
        backbone_transition2_2_0_2 = None
        backbone_stage3_0_branches_2_1_conv1 = self.backbone_stage3_0_branches_2_1_conv1(
            add_14_f)
        backbone_stage3_0_branches_2_1_bn1 = self.backbone_stage3_0_branches_2_1_bn1(
            backbone_stage3_0_branches_2_1_conv1)
        backbone_stage3_0_branches_2_1_conv1 = None
        backbone_stage3_0_branches_2_1_relu = self.backbone_stage3_0_branches_2_1_relu(
            backbone_stage3_0_branches_2_1_bn1)
        backbone_stage3_0_branches_2_1_bn1 = None
        backbone_stage3_0_branches_2_1_conv2 = self.backbone_stage3_0_branches_2_1_conv2(
            backbone_stage3_0_branches_2_1_relu)
        backbone_stage3_0_branches_2_1_relu = None
        backbone_stage3_0_branches_2_1_bn2 = self.backbone_stage3_0_branches_2_1_bn2(
            backbone_stage3_0_branches_2_1_conv2)
        backbone_stage3_0_branches_2_1_conv2 = None
        add_15_f = self.float_functional_simple_17.add_relu(
            backbone_stage3_0_branches_2_1_bn2, add_14_f)
        backbone_stage3_0_branches_2_1_bn2 = None
        add_14_f = None
        add_16_f = self.float_functional_simple_18.add_scalar(add_11_f, 0)
        backbone_stage3_0_fuse_layers_0_1_0 = self.backbone_stage3_0_fuse_layers_0_1_0(
            add_13_f)
        backbone_stage3_0_fuse_layers_0_1_1 = self.backbone_stage3_0_fuse_layers_0_1_1(
            backbone_stage3_0_fuse_layers_0_1_0)
        backbone_stage3_0_fuse_layers_0_1_0 = None
        shape_2_f = backbone_stage3_0_fuse_layers_0_1_1.shape
        shape_2_f = None
        interpolate_1_f = torch.nn.functional.interpolate(
            backbone_stage3_0_fuse_layers_0_1_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage3_0_fuse_layers_0_1_1 = None
        shape_3_f = interpolate_1_f.shape
        eq_2_f = shape_3_f[2].__eq__(shape_3_f[2])
        eq_3_f = shape_3_f[3].__eq__(shape_3_f[3])
        shape_3_f = None
        add_17_f = self.float_functional_simple_21.add(add_16_f,
                                                       interpolate_1_f)
        add_16_f = None
        interpolate_1_f = None
        backbone_stage3_0_fuse_layers_0_2_0 = self.backbone_stage3_0_fuse_layers_0_2_0(
            add_15_f)
        backbone_stage3_0_fuse_layers_0_2_1 = self.backbone_stage3_0_fuse_layers_0_2_1(
            backbone_stage3_0_fuse_layers_0_2_0)
        backbone_stage3_0_fuse_layers_0_2_0 = None
        shape_4_f = backbone_stage3_0_fuse_layers_0_2_1.shape
        shape_4_f = None
        interpolate_2_f = torch.nn.functional.interpolate(
            backbone_stage3_0_fuse_layers_0_2_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage3_0_fuse_layers_0_2_1 = None
        shape_5_f = interpolate_2_f.shape
        eq_4_f = shape_5_f[2].__eq__(shape_5_f[2])
        eq_5_f = shape_5_f[3].__eq__(shape_5_f[3])
        shape_5_f = None
        add_18_f = self.float_functional_simple_24.add_relu(
            add_17_f, interpolate_2_f)
        add_17_f = None
        interpolate_2_f = None
        backbone_stage3_0_fuse_layers_1_0_0_0 = self.backbone_stage3_0_fuse_layers_1_0_0_0(
            add_11_f)
        backbone_stage3_0_fuse_layers_1_0_0_1 = self.backbone_stage3_0_fuse_layers_1_0_0_1(
            backbone_stage3_0_fuse_layers_1_0_0_0)
        backbone_stage3_0_fuse_layers_1_0_0_0 = None
        add_19_f = self.float_functional_simple_25.add_scalar(
            backbone_stage3_0_fuse_layers_1_0_0_1, 0)
        backbone_stage3_0_fuse_layers_1_0_0_1 = None
        add_20_f = self.float_functional_simple_26.add(add_19_f, add_13_f)
        add_19_f = None
        backbone_stage3_0_fuse_layers_1_2_0 = self.backbone_stage3_0_fuse_layers_1_2_0(
            add_15_f)
        backbone_stage3_0_fuse_layers_1_2_1 = self.backbone_stage3_0_fuse_layers_1_2_1(
            backbone_stage3_0_fuse_layers_1_2_0)
        backbone_stage3_0_fuse_layers_1_2_0 = None
        shape_6_f = backbone_stage3_0_fuse_layers_1_2_1.shape
        shape_6_f = None
        interpolate_3_f = torch.nn.functional.interpolate(
            backbone_stage3_0_fuse_layers_1_2_1, [28, 28], None, 'bilinear',
            False)
        backbone_stage3_0_fuse_layers_1_2_1 = None
        shape_7_f = interpolate_3_f.shape
        eq_6_f = shape_7_f[2].__eq__(shape_7_f[2])
        eq_7_f = shape_7_f[3].__eq__(shape_7_f[3])
        shape_7_f = None
        add_21_f = self.float_functional_simple_29.add_relu(
            add_20_f, interpolate_3_f)
        add_20_f = None
        interpolate_3_f = None
        backbone_stage3_0_fuse_layers_2_0_0_0 = self.backbone_stage3_0_fuse_layers_2_0_0_0(
            add_11_f)
        add_11_f = None
        backbone_stage3_0_fuse_layers_2_0_0_1 = self.backbone_stage3_0_fuse_layers_2_0_0_1(
            backbone_stage3_0_fuse_layers_2_0_0_0)
        backbone_stage3_0_fuse_layers_2_0_0_0 = None
        backbone_stage3_0_fuse_layers_2_0_0_2 = self.backbone_stage3_0_fuse_layers_2_0_0_2(
            backbone_stage3_0_fuse_layers_2_0_0_1)
        backbone_stage3_0_fuse_layers_2_0_0_1 = None
        backbone_stage3_0_fuse_layers_2_0_1_0 = self.backbone_stage3_0_fuse_layers_2_0_1_0(
            backbone_stage3_0_fuse_layers_2_0_0_2)
        backbone_stage3_0_fuse_layers_2_0_0_2 = None
        backbone_stage3_0_fuse_layers_2_0_1_1 = self.backbone_stage3_0_fuse_layers_2_0_1_1(
            backbone_stage3_0_fuse_layers_2_0_1_0)
        backbone_stage3_0_fuse_layers_2_0_1_0 = None
        add_22_f = self.float_functional_simple_30.add_scalar(
            backbone_stage3_0_fuse_layers_2_0_1_1, 0)
        backbone_stage3_0_fuse_layers_2_0_1_1 = None
        backbone_stage3_0_fuse_layers_2_1_0_0 = self.backbone_stage3_0_fuse_layers_2_1_0_0(
            add_13_f)
        add_13_f = None
        backbone_stage3_0_fuse_layers_2_1_0_1 = self.backbone_stage3_0_fuse_layers_2_1_0_1(
            backbone_stage3_0_fuse_layers_2_1_0_0)
        backbone_stage3_0_fuse_layers_2_1_0_0 = None
        add_23_f = self.float_functional_simple_31.add(
            add_22_f, backbone_stage3_0_fuse_layers_2_1_0_1)
        add_22_f = None
        backbone_stage3_0_fuse_layers_2_1_0_1 = None
        add_24_f = self.float_functional_simple_32.add_relu(add_23_f, add_15_f)
        add_23_f = None
        add_15_f = None
        backbone_stage3_1_branches_0_0_conv1 = self.backbone_stage3_1_branches_0_0_conv1(
            add_18_f)
        backbone_stage3_1_branches_0_0_bn1 = self.backbone_stage3_1_branches_0_0_bn1(
            backbone_stage3_1_branches_0_0_conv1)
        backbone_stage3_1_branches_0_0_conv1 = None
        backbone_stage3_1_branches_0_0_relu = self.backbone_stage3_1_branches_0_0_relu(
            backbone_stage3_1_branches_0_0_bn1)
        backbone_stage3_1_branches_0_0_bn1 = None
        backbone_stage3_1_branches_0_0_conv2 = self.backbone_stage3_1_branches_0_0_conv2(
            backbone_stage3_1_branches_0_0_relu)
        backbone_stage3_1_branches_0_0_relu = None
        backbone_stage3_1_branches_0_0_bn2 = self.backbone_stage3_1_branches_0_0_bn2(
            backbone_stage3_1_branches_0_0_conv2)
        backbone_stage3_1_branches_0_0_conv2 = None
        add_25_f = self.float_functional_simple_33.add_relu(
            backbone_stage3_1_branches_0_0_bn2, add_18_f)
        backbone_stage3_1_branches_0_0_bn2 = None
        add_18_f = None
        backbone_stage3_1_branches_0_1_conv1 = self.backbone_stage3_1_branches_0_1_conv1(
            add_25_f)
        backbone_stage3_1_branches_0_1_bn1 = self.backbone_stage3_1_branches_0_1_bn1(
            backbone_stage3_1_branches_0_1_conv1)
        backbone_stage3_1_branches_0_1_conv1 = None
        backbone_stage3_1_branches_0_1_relu = self.backbone_stage3_1_branches_0_1_relu(
            backbone_stage3_1_branches_0_1_bn1)
        backbone_stage3_1_branches_0_1_bn1 = None
        backbone_stage3_1_branches_0_1_conv2 = self.backbone_stage3_1_branches_0_1_conv2(
            backbone_stage3_1_branches_0_1_relu)
        backbone_stage3_1_branches_0_1_relu = None
        backbone_stage3_1_branches_0_1_bn2 = self.backbone_stage3_1_branches_0_1_bn2(
            backbone_stage3_1_branches_0_1_conv2)
        backbone_stage3_1_branches_0_1_conv2 = None
        add_26_f = self.float_functional_simple_34.add_relu(
            backbone_stage3_1_branches_0_1_bn2, add_25_f)
        backbone_stage3_1_branches_0_1_bn2 = None
        add_25_f = None
        backbone_stage3_1_branches_1_0_conv1 = self.backbone_stage3_1_branches_1_0_conv1(
            add_21_f)
        backbone_stage3_1_branches_1_0_bn1 = self.backbone_stage3_1_branches_1_0_bn1(
            backbone_stage3_1_branches_1_0_conv1)
        backbone_stage3_1_branches_1_0_conv1 = None
        backbone_stage3_1_branches_1_0_relu = self.backbone_stage3_1_branches_1_0_relu(
            backbone_stage3_1_branches_1_0_bn1)
        backbone_stage3_1_branches_1_0_bn1 = None
        backbone_stage3_1_branches_1_0_conv2 = self.backbone_stage3_1_branches_1_0_conv2(
            backbone_stage3_1_branches_1_0_relu)
        backbone_stage3_1_branches_1_0_relu = None
        backbone_stage3_1_branches_1_0_bn2 = self.backbone_stage3_1_branches_1_0_bn2(
            backbone_stage3_1_branches_1_0_conv2)
        backbone_stage3_1_branches_1_0_conv2 = None
        add_27_f = self.float_functional_simple_35.add_relu(
            backbone_stage3_1_branches_1_0_bn2, add_21_f)
        backbone_stage3_1_branches_1_0_bn2 = None
        add_21_f = None
        backbone_stage3_1_branches_1_1_conv1 = self.backbone_stage3_1_branches_1_1_conv1(
            add_27_f)
        backbone_stage3_1_branches_1_1_bn1 = self.backbone_stage3_1_branches_1_1_bn1(
            backbone_stage3_1_branches_1_1_conv1)
        backbone_stage3_1_branches_1_1_conv1 = None
        backbone_stage3_1_branches_1_1_relu = self.backbone_stage3_1_branches_1_1_relu(
            backbone_stage3_1_branches_1_1_bn1)
        backbone_stage3_1_branches_1_1_bn1 = None
        backbone_stage3_1_branches_1_1_conv2 = self.backbone_stage3_1_branches_1_1_conv2(
            backbone_stage3_1_branches_1_1_relu)
        backbone_stage3_1_branches_1_1_relu = None
        backbone_stage3_1_branches_1_1_bn2 = self.backbone_stage3_1_branches_1_1_bn2(
            backbone_stage3_1_branches_1_1_conv2)
        backbone_stage3_1_branches_1_1_conv2 = None
        add_28_f = self.float_functional_simple_36.add_relu(
            backbone_stage3_1_branches_1_1_bn2, add_27_f)
        backbone_stage3_1_branches_1_1_bn2 = None
        add_27_f = None
        backbone_stage3_1_branches_2_0_conv1 = self.backbone_stage3_1_branches_2_0_conv1(
            add_24_f)
        backbone_stage3_1_branches_2_0_bn1 = self.backbone_stage3_1_branches_2_0_bn1(
            backbone_stage3_1_branches_2_0_conv1)
        backbone_stage3_1_branches_2_0_conv1 = None
        backbone_stage3_1_branches_2_0_relu = self.backbone_stage3_1_branches_2_0_relu(
            backbone_stage3_1_branches_2_0_bn1)
        backbone_stage3_1_branches_2_0_bn1 = None
        backbone_stage3_1_branches_2_0_conv2 = self.backbone_stage3_1_branches_2_0_conv2(
            backbone_stage3_1_branches_2_0_relu)
        backbone_stage3_1_branches_2_0_relu = None
        backbone_stage3_1_branches_2_0_bn2 = self.backbone_stage3_1_branches_2_0_bn2(
            backbone_stage3_1_branches_2_0_conv2)
        backbone_stage3_1_branches_2_0_conv2 = None
        add_29_f = self.float_functional_simple_37.add_relu(
            backbone_stage3_1_branches_2_0_bn2, add_24_f)
        backbone_stage3_1_branches_2_0_bn2 = None
        add_24_f = None
        backbone_stage3_1_branches_2_1_conv1 = self.backbone_stage3_1_branches_2_1_conv1(
            add_29_f)
        backbone_stage3_1_branches_2_1_bn1 = self.backbone_stage3_1_branches_2_1_bn1(
            backbone_stage3_1_branches_2_1_conv1)
        backbone_stage3_1_branches_2_1_conv1 = None
        backbone_stage3_1_branches_2_1_relu = self.backbone_stage3_1_branches_2_1_relu(
            backbone_stage3_1_branches_2_1_bn1)
        backbone_stage3_1_branches_2_1_bn1 = None
        backbone_stage3_1_branches_2_1_conv2 = self.backbone_stage3_1_branches_2_1_conv2(
            backbone_stage3_1_branches_2_1_relu)
        backbone_stage3_1_branches_2_1_relu = None
        backbone_stage3_1_branches_2_1_bn2 = self.backbone_stage3_1_branches_2_1_bn2(
            backbone_stage3_1_branches_2_1_conv2)
        backbone_stage3_1_branches_2_1_conv2 = None
        add_30_f = self.float_functional_simple_38.add_relu(
            backbone_stage3_1_branches_2_1_bn2, add_29_f)
        backbone_stage3_1_branches_2_1_bn2 = None
        add_29_f = None
        add_31_f = self.float_functional_simple_39.add_scalar(add_26_f, 0)
        backbone_stage3_1_fuse_layers_0_1_0 = self.backbone_stage3_1_fuse_layers_0_1_0(
            add_28_f)
        backbone_stage3_1_fuse_layers_0_1_1 = self.backbone_stage3_1_fuse_layers_0_1_1(
            backbone_stage3_1_fuse_layers_0_1_0)
        backbone_stage3_1_fuse_layers_0_1_0 = None
        shape_8_f = backbone_stage3_1_fuse_layers_0_1_1.shape
        shape_8_f = None
        interpolate_4_f = torch.nn.functional.interpolate(
            backbone_stage3_1_fuse_layers_0_1_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage3_1_fuse_layers_0_1_1 = None
        shape_9_f = interpolate_4_f.shape
        eq_8_f = shape_9_f[2].__eq__(shape_9_f[2])
        eq_9_f = shape_9_f[3].__eq__(shape_9_f[3])
        shape_9_f = None
        add_32_f = self.float_functional_simple_42.add(add_31_f,
                                                       interpolate_4_f)
        add_31_f = None
        interpolate_4_f = None
        backbone_stage3_1_fuse_layers_0_2_0 = self.backbone_stage3_1_fuse_layers_0_2_0(
            add_30_f)
        backbone_stage3_1_fuse_layers_0_2_1 = self.backbone_stage3_1_fuse_layers_0_2_1(
            backbone_stage3_1_fuse_layers_0_2_0)
        backbone_stage3_1_fuse_layers_0_2_0 = None
        shape_10_f = backbone_stage3_1_fuse_layers_0_2_1.shape
        shape_10_f = None
        interpolate_5_f = torch.nn.functional.interpolate(
            backbone_stage3_1_fuse_layers_0_2_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage3_1_fuse_layers_0_2_1 = None
        shape_11_f = interpolate_5_f.shape
        eq_10_f = shape_11_f[2].__eq__(shape_11_f[2])
        eq_11_f = shape_11_f[3].__eq__(shape_11_f[3])
        shape_11_f = None
        add_33_f = self.float_functional_simple_45.add_relu(
            add_32_f, interpolate_5_f)
        add_32_f = None
        interpolate_5_f = None
        backbone_stage3_1_fuse_layers_1_0_0_0 = self.backbone_stage3_1_fuse_layers_1_0_0_0(
            add_26_f)
        backbone_stage3_1_fuse_layers_1_0_0_1 = self.backbone_stage3_1_fuse_layers_1_0_0_1(
            backbone_stage3_1_fuse_layers_1_0_0_0)
        backbone_stage3_1_fuse_layers_1_0_0_0 = None
        add_34_f = self.float_functional_simple_46.add_scalar(
            backbone_stage3_1_fuse_layers_1_0_0_1, 0)
        backbone_stage3_1_fuse_layers_1_0_0_1 = None
        add_35_f = self.float_functional_simple_47.add(add_34_f, add_28_f)
        add_34_f = None
        backbone_stage3_1_fuse_layers_1_2_0 = self.backbone_stage3_1_fuse_layers_1_2_0(
            add_30_f)
        backbone_stage3_1_fuse_layers_1_2_1 = self.backbone_stage3_1_fuse_layers_1_2_1(
            backbone_stage3_1_fuse_layers_1_2_0)
        backbone_stage3_1_fuse_layers_1_2_0 = None
        shape_12_f = backbone_stage3_1_fuse_layers_1_2_1.shape
        shape_12_f = None
        interpolate_6_f = torch.nn.functional.interpolate(
            backbone_stage3_1_fuse_layers_1_2_1, [28, 28], None, 'bilinear',
            False)
        backbone_stage3_1_fuse_layers_1_2_1 = None
        shape_13_f = interpolate_6_f.shape
        eq_12_f = shape_13_f[2].__eq__(shape_13_f[2])
        eq_13_f = shape_13_f[3].__eq__(shape_13_f[3])
        shape_13_f = None
        add_36_f = self.float_functional_simple_50.add_relu(
            add_35_f, interpolate_6_f)
        add_35_f = None
        interpolate_6_f = None
        backbone_stage3_1_fuse_layers_2_0_0_0 = self.backbone_stage3_1_fuse_layers_2_0_0_0(
            add_26_f)
        add_26_f = None
        backbone_stage3_1_fuse_layers_2_0_0_1 = self.backbone_stage3_1_fuse_layers_2_0_0_1(
            backbone_stage3_1_fuse_layers_2_0_0_0)
        backbone_stage3_1_fuse_layers_2_0_0_0 = None
        backbone_stage3_1_fuse_layers_2_0_0_2 = self.backbone_stage3_1_fuse_layers_2_0_0_2(
            backbone_stage3_1_fuse_layers_2_0_0_1)
        backbone_stage3_1_fuse_layers_2_0_0_1 = None
        backbone_stage3_1_fuse_layers_2_0_1_0 = self.backbone_stage3_1_fuse_layers_2_0_1_0(
            backbone_stage3_1_fuse_layers_2_0_0_2)
        backbone_stage3_1_fuse_layers_2_0_0_2 = None
        backbone_stage3_1_fuse_layers_2_0_1_1 = self.backbone_stage3_1_fuse_layers_2_0_1_1(
            backbone_stage3_1_fuse_layers_2_0_1_0)
        backbone_stage3_1_fuse_layers_2_0_1_0 = None
        add_37_f = self.float_functional_simple_51.add_scalar(
            backbone_stage3_1_fuse_layers_2_0_1_1, 0)
        backbone_stage3_1_fuse_layers_2_0_1_1 = None
        backbone_stage3_1_fuse_layers_2_1_0_0 = self.backbone_stage3_1_fuse_layers_2_1_0_0(
            add_28_f)
        add_28_f = None
        backbone_stage3_1_fuse_layers_2_1_0_1 = self.backbone_stage3_1_fuse_layers_2_1_0_1(
            backbone_stage3_1_fuse_layers_2_1_0_0)
        backbone_stage3_1_fuse_layers_2_1_0_0 = None
        add_38_f = self.float_functional_simple_52.add(
            add_37_f, backbone_stage3_1_fuse_layers_2_1_0_1)
        add_37_f = None
        backbone_stage3_1_fuse_layers_2_1_0_1 = None
        add_39_f = self.float_functional_simple_53.add_relu(add_38_f, add_30_f)
        add_38_f = None
        add_30_f = None
        backbone_stage3_2_branches_0_0_conv1 = self.backbone_stage3_2_branches_0_0_conv1(
            add_33_f)
        backbone_stage3_2_branches_0_0_bn1 = self.backbone_stage3_2_branches_0_0_bn1(
            backbone_stage3_2_branches_0_0_conv1)
        backbone_stage3_2_branches_0_0_conv1 = None
        backbone_stage3_2_branches_0_0_relu = self.backbone_stage3_2_branches_0_0_relu(
            backbone_stage3_2_branches_0_0_bn1)
        backbone_stage3_2_branches_0_0_bn1 = None
        backbone_stage3_2_branches_0_0_conv2 = self.backbone_stage3_2_branches_0_0_conv2(
            backbone_stage3_2_branches_0_0_relu)
        backbone_stage3_2_branches_0_0_relu = None
        backbone_stage3_2_branches_0_0_bn2 = self.backbone_stage3_2_branches_0_0_bn2(
            backbone_stage3_2_branches_0_0_conv2)
        backbone_stage3_2_branches_0_0_conv2 = None
        add_40_f = self.float_functional_simple_54.add_relu(
            backbone_stage3_2_branches_0_0_bn2, add_33_f)
        backbone_stage3_2_branches_0_0_bn2 = None
        add_33_f = None
        backbone_stage3_2_branches_0_1_conv1 = self.backbone_stage3_2_branches_0_1_conv1(
            add_40_f)
        backbone_stage3_2_branches_0_1_bn1 = self.backbone_stage3_2_branches_0_1_bn1(
            backbone_stage3_2_branches_0_1_conv1)
        backbone_stage3_2_branches_0_1_conv1 = None
        backbone_stage3_2_branches_0_1_relu = self.backbone_stage3_2_branches_0_1_relu(
            backbone_stage3_2_branches_0_1_bn1)
        backbone_stage3_2_branches_0_1_bn1 = None
        backbone_stage3_2_branches_0_1_conv2 = self.backbone_stage3_2_branches_0_1_conv2(
            backbone_stage3_2_branches_0_1_relu)
        backbone_stage3_2_branches_0_1_relu = None
        backbone_stage3_2_branches_0_1_bn2 = self.backbone_stage3_2_branches_0_1_bn2(
            backbone_stage3_2_branches_0_1_conv2)
        backbone_stage3_2_branches_0_1_conv2 = None
        add_41_f = self.float_functional_simple_55.add_relu(
            backbone_stage3_2_branches_0_1_bn2, add_40_f)
        backbone_stage3_2_branches_0_1_bn2 = None
        add_40_f = None
        backbone_stage3_2_branches_1_0_conv1 = self.backbone_stage3_2_branches_1_0_conv1(
            add_36_f)
        backbone_stage3_2_branches_1_0_bn1 = self.backbone_stage3_2_branches_1_0_bn1(
            backbone_stage3_2_branches_1_0_conv1)
        backbone_stage3_2_branches_1_0_conv1 = None
        backbone_stage3_2_branches_1_0_relu = self.backbone_stage3_2_branches_1_0_relu(
            backbone_stage3_2_branches_1_0_bn1)
        backbone_stage3_2_branches_1_0_bn1 = None
        backbone_stage3_2_branches_1_0_conv2 = self.backbone_stage3_2_branches_1_0_conv2(
            backbone_stage3_2_branches_1_0_relu)
        backbone_stage3_2_branches_1_0_relu = None
        backbone_stage3_2_branches_1_0_bn2 = self.backbone_stage3_2_branches_1_0_bn2(
            backbone_stage3_2_branches_1_0_conv2)
        backbone_stage3_2_branches_1_0_conv2 = None
        add_42_f = self.float_functional_simple_56.add_relu(
            backbone_stage3_2_branches_1_0_bn2, add_36_f)
        backbone_stage3_2_branches_1_0_bn2 = None
        add_36_f = None
        backbone_stage3_2_branches_1_1_conv1 = self.backbone_stage3_2_branches_1_1_conv1(
            add_42_f)
        backbone_stage3_2_branches_1_1_bn1 = self.backbone_stage3_2_branches_1_1_bn1(
            backbone_stage3_2_branches_1_1_conv1)
        backbone_stage3_2_branches_1_1_conv1 = None
        backbone_stage3_2_branches_1_1_relu = self.backbone_stage3_2_branches_1_1_relu(
            backbone_stage3_2_branches_1_1_bn1)
        backbone_stage3_2_branches_1_1_bn1 = None
        backbone_stage3_2_branches_1_1_conv2 = self.backbone_stage3_2_branches_1_1_conv2(
            backbone_stage3_2_branches_1_1_relu)
        backbone_stage3_2_branches_1_1_relu = None
        backbone_stage3_2_branches_1_1_bn2 = self.backbone_stage3_2_branches_1_1_bn2(
            backbone_stage3_2_branches_1_1_conv2)
        backbone_stage3_2_branches_1_1_conv2 = None
        add_43_f = self.float_functional_simple_57.add_relu(
            backbone_stage3_2_branches_1_1_bn2, add_42_f)
        backbone_stage3_2_branches_1_1_bn2 = None
        add_42_f = None
        backbone_stage3_2_branches_2_0_conv1 = self.backbone_stage3_2_branches_2_0_conv1(
            add_39_f)
        backbone_stage3_2_branches_2_0_bn1 = self.backbone_stage3_2_branches_2_0_bn1(
            backbone_stage3_2_branches_2_0_conv1)
        backbone_stage3_2_branches_2_0_conv1 = None
        backbone_stage3_2_branches_2_0_relu = self.backbone_stage3_2_branches_2_0_relu(
            backbone_stage3_2_branches_2_0_bn1)
        backbone_stage3_2_branches_2_0_bn1 = None
        backbone_stage3_2_branches_2_0_conv2 = self.backbone_stage3_2_branches_2_0_conv2(
            backbone_stage3_2_branches_2_0_relu)
        backbone_stage3_2_branches_2_0_relu = None
        backbone_stage3_2_branches_2_0_bn2 = self.backbone_stage3_2_branches_2_0_bn2(
            backbone_stage3_2_branches_2_0_conv2)
        backbone_stage3_2_branches_2_0_conv2 = None
        add_44_f = self.float_functional_simple_58.add_relu(
            backbone_stage3_2_branches_2_0_bn2, add_39_f)
        backbone_stage3_2_branches_2_0_bn2 = None
        add_39_f = None
        backbone_stage3_2_branches_2_1_conv1 = self.backbone_stage3_2_branches_2_1_conv1(
            add_44_f)
        backbone_stage3_2_branches_2_1_bn1 = self.backbone_stage3_2_branches_2_1_bn1(
            backbone_stage3_2_branches_2_1_conv1)
        backbone_stage3_2_branches_2_1_conv1 = None
        backbone_stage3_2_branches_2_1_relu = self.backbone_stage3_2_branches_2_1_relu(
            backbone_stage3_2_branches_2_1_bn1)
        backbone_stage3_2_branches_2_1_bn1 = None
        backbone_stage3_2_branches_2_1_conv2 = self.backbone_stage3_2_branches_2_1_conv2(
            backbone_stage3_2_branches_2_1_relu)
        backbone_stage3_2_branches_2_1_relu = None
        backbone_stage3_2_branches_2_1_bn2 = self.backbone_stage3_2_branches_2_1_bn2(
            backbone_stage3_2_branches_2_1_conv2)
        backbone_stage3_2_branches_2_1_conv2 = None
        add_45_f = self.float_functional_simple_59.add_relu(
            backbone_stage3_2_branches_2_1_bn2, add_44_f)
        backbone_stage3_2_branches_2_1_bn2 = None
        add_44_f = None
        add_46_f = self.float_functional_simple_60.add_scalar(add_41_f, 0)
        backbone_stage3_2_fuse_layers_0_1_0 = self.backbone_stage3_2_fuse_layers_0_1_0(
            add_43_f)
        backbone_stage3_2_fuse_layers_0_1_1 = self.backbone_stage3_2_fuse_layers_0_1_1(
            backbone_stage3_2_fuse_layers_0_1_0)
        backbone_stage3_2_fuse_layers_0_1_0 = None
        shape_14_f = backbone_stage3_2_fuse_layers_0_1_1.shape
        shape_14_f = None
        interpolate_7_f = torch.nn.functional.interpolate(
            backbone_stage3_2_fuse_layers_0_1_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage3_2_fuse_layers_0_1_1 = None
        shape_15_f = interpolate_7_f.shape
        eq_14_f = shape_15_f[2].__eq__(shape_15_f[2])
        eq_15_f = shape_15_f[3].__eq__(shape_15_f[3])
        shape_15_f = None
        add_47_f = self.float_functional_simple_63.add(add_46_f,
                                                       interpolate_7_f)
        add_46_f = None
        interpolate_7_f = None
        backbone_stage3_2_fuse_layers_0_2_0 = self.backbone_stage3_2_fuse_layers_0_2_0(
            add_45_f)
        backbone_stage3_2_fuse_layers_0_2_1 = self.backbone_stage3_2_fuse_layers_0_2_1(
            backbone_stage3_2_fuse_layers_0_2_0)
        backbone_stage3_2_fuse_layers_0_2_0 = None
        shape_16_f = backbone_stage3_2_fuse_layers_0_2_1.shape
        shape_16_f = None
        interpolate_8_f = torch.nn.functional.interpolate(
            backbone_stage3_2_fuse_layers_0_2_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage3_2_fuse_layers_0_2_1 = None
        shape_17_f = interpolate_8_f.shape
        eq_16_f = shape_17_f[2].__eq__(shape_17_f[2])
        eq_17_f = shape_17_f[3].__eq__(shape_17_f[3])
        shape_17_f = None
        add_48_f = self.float_functional_simple_66.add_relu(
            add_47_f, interpolate_8_f)
        add_47_f = None
        interpolate_8_f = None
        backbone_stage3_2_fuse_layers_1_0_0_0 = self.backbone_stage3_2_fuse_layers_1_0_0_0(
            add_41_f)
        backbone_stage3_2_fuse_layers_1_0_0_1 = self.backbone_stage3_2_fuse_layers_1_0_0_1(
            backbone_stage3_2_fuse_layers_1_0_0_0)
        backbone_stage3_2_fuse_layers_1_0_0_0 = None
        add_49_f = self.float_functional_simple_67.add_scalar(
            backbone_stage3_2_fuse_layers_1_0_0_1, 0)
        backbone_stage3_2_fuse_layers_1_0_0_1 = None
        add_50_f = self.float_functional_simple_68.add(add_49_f, add_43_f)
        add_49_f = None
        backbone_stage3_2_fuse_layers_1_2_0 = self.backbone_stage3_2_fuse_layers_1_2_0(
            add_45_f)
        backbone_stage3_2_fuse_layers_1_2_1 = self.backbone_stage3_2_fuse_layers_1_2_1(
            backbone_stage3_2_fuse_layers_1_2_0)
        backbone_stage3_2_fuse_layers_1_2_0 = None
        shape_18_f = backbone_stage3_2_fuse_layers_1_2_1.shape
        shape_18_f = None
        interpolate_9_f = torch.nn.functional.interpolate(
            backbone_stage3_2_fuse_layers_1_2_1, [28, 28], None, 'bilinear',
            False)
        backbone_stage3_2_fuse_layers_1_2_1 = None
        shape_19_f = interpolate_9_f.shape
        eq_18_f = shape_19_f[2].__eq__(shape_19_f[2])
        eq_19_f = shape_19_f[3].__eq__(shape_19_f[3])
        shape_19_f = None
        add_51_f = self.float_functional_simple_71.add_relu(
            add_50_f, interpolate_9_f)
        add_50_f = None
        interpolate_9_f = None
        backbone_stage3_2_fuse_layers_2_0_0_0 = self.backbone_stage3_2_fuse_layers_2_0_0_0(
            add_41_f)
        add_41_f = None
        backbone_stage3_2_fuse_layers_2_0_0_1 = self.backbone_stage3_2_fuse_layers_2_0_0_1(
            backbone_stage3_2_fuse_layers_2_0_0_0)
        backbone_stage3_2_fuse_layers_2_0_0_0 = None
        backbone_stage3_2_fuse_layers_2_0_0_2 = self.backbone_stage3_2_fuse_layers_2_0_0_2(
            backbone_stage3_2_fuse_layers_2_0_0_1)
        backbone_stage3_2_fuse_layers_2_0_0_1 = None
        backbone_stage3_2_fuse_layers_2_0_1_0 = self.backbone_stage3_2_fuse_layers_2_0_1_0(
            backbone_stage3_2_fuse_layers_2_0_0_2)
        backbone_stage3_2_fuse_layers_2_0_0_2 = None
        backbone_stage3_2_fuse_layers_2_0_1_1 = self.backbone_stage3_2_fuse_layers_2_0_1_1(
            backbone_stage3_2_fuse_layers_2_0_1_0)
        backbone_stage3_2_fuse_layers_2_0_1_0 = None
        add_52_f = self.float_functional_simple_72.add_scalar(
            backbone_stage3_2_fuse_layers_2_0_1_1, 0)
        backbone_stage3_2_fuse_layers_2_0_1_1 = None
        backbone_stage3_2_fuse_layers_2_1_0_0 = self.backbone_stage3_2_fuse_layers_2_1_0_0(
            add_43_f)
        add_43_f = None
        backbone_stage3_2_fuse_layers_2_1_0_1 = self.backbone_stage3_2_fuse_layers_2_1_0_1(
            backbone_stage3_2_fuse_layers_2_1_0_0)
        backbone_stage3_2_fuse_layers_2_1_0_0 = None
        add_53_f = self.float_functional_simple_73.add(
            add_52_f, backbone_stage3_2_fuse_layers_2_1_0_1)
        add_52_f = None
        backbone_stage3_2_fuse_layers_2_1_0_1 = None
        add_54_f = self.float_functional_simple_74.add_relu(add_53_f, add_45_f)
        add_53_f = None
        add_45_f = None
        backbone_transition3_3_0_0 = self.backbone_transition3_3_0_0(add_54_f)
        backbone_transition3_3_0_1 = self.backbone_transition3_3_0_1(
            backbone_transition3_3_0_0)
        backbone_transition3_3_0_0 = None
        backbone_transition3_3_0_2 = self.backbone_transition3_3_0_2(
            backbone_transition3_3_0_1)
        backbone_transition3_3_0_1 = None
        backbone_stage4_0_branches_0_0_conv1 = self.backbone_stage4_0_branches_0_0_conv1(
            add_48_f)
        backbone_stage4_0_branches_0_0_bn1 = self.backbone_stage4_0_branches_0_0_bn1(
            backbone_stage4_0_branches_0_0_conv1)
        backbone_stage4_0_branches_0_0_conv1 = None
        backbone_stage4_0_branches_0_0_relu = self.backbone_stage4_0_branches_0_0_relu(
            backbone_stage4_0_branches_0_0_bn1)
        backbone_stage4_0_branches_0_0_bn1 = None
        backbone_stage4_0_branches_0_0_conv2 = self.backbone_stage4_0_branches_0_0_conv2(
            backbone_stage4_0_branches_0_0_relu)
        backbone_stage4_0_branches_0_0_relu = None
        backbone_stage4_0_branches_0_0_bn2 = self.backbone_stage4_0_branches_0_0_bn2(
            backbone_stage4_0_branches_0_0_conv2)
        backbone_stage4_0_branches_0_0_conv2 = None
        add_55_f = self.float_functional_simple_75.add_relu(
            backbone_stage4_0_branches_0_0_bn2, add_48_f)
        backbone_stage4_0_branches_0_0_bn2 = None
        add_48_f = None
        backbone_stage4_0_branches_0_1_conv1 = self.backbone_stage4_0_branches_0_1_conv1(
            add_55_f)
        backbone_stage4_0_branches_0_1_bn1 = self.backbone_stage4_0_branches_0_1_bn1(
            backbone_stage4_0_branches_0_1_conv1)
        backbone_stage4_0_branches_0_1_conv1 = None
        backbone_stage4_0_branches_0_1_relu = self.backbone_stage4_0_branches_0_1_relu(
            backbone_stage4_0_branches_0_1_bn1)
        backbone_stage4_0_branches_0_1_bn1 = None
        backbone_stage4_0_branches_0_1_conv2 = self.backbone_stage4_0_branches_0_1_conv2(
            backbone_stage4_0_branches_0_1_relu)
        backbone_stage4_0_branches_0_1_relu = None
        backbone_stage4_0_branches_0_1_bn2 = self.backbone_stage4_0_branches_0_1_bn2(
            backbone_stage4_0_branches_0_1_conv2)
        backbone_stage4_0_branches_0_1_conv2 = None
        add_56_f = self.float_functional_simple_76.add_relu(
            backbone_stage4_0_branches_0_1_bn2, add_55_f)
        backbone_stage4_0_branches_0_1_bn2 = None
        add_55_f = None
        backbone_stage4_0_branches_1_0_conv1 = self.backbone_stage4_0_branches_1_0_conv1(
            add_51_f)
        backbone_stage4_0_branches_1_0_bn1 = self.backbone_stage4_0_branches_1_0_bn1(
            backbone_stage4_0_branches_1_0_conv1)
        backbone_stage4_0_branches_1_0_conv1 = None
        backbone_stage4_0_branches_1_0_relu = self.backbone_stage4_0_branches_1_0_relu(
            backbone_stage4_0_branches_1_0_bn1)
        backbone_stage4_0_branches_1_0_bn1 = None
        backbone_stage4_0_branches_1_0_conv2 = self.backbone_stage4_0_branches_1_0_conv2(
            backbone_stage4_0_branches_1_0_relu)
        backbone_stage4_0_branches_1_0_relu = None
        backbone_stage4_0_branches_1_0_bn2 = self.backbone_stage4_0_branches_1_0_bn2(
            backbone_stage4_0_branches_1_0_conv2)
        backbone_stage4_0_branches_1_0_conv2 = None
        add_57_f = self.float_functional_simple_77.add_relu(
            backbone_stage4_0_branches_1_0_bn2, add_51_f)
        backbone_stage4_0_branches_1_0_bn2 = None
        add_51_f = None
        backbone_stage4_0_branches_1_1_conv1 = self.backbone_stage4_0_branches_1_1_conv1(
            add_57_f)
        backbone_stage4_0_branches_1_1_bn1 = self.backbone_stage4_0_branches_1_1_bn1(
            backbone_stage4_0_branches_1_1_conv1)
        backbone_stage4_0_branches_1_1_conv1 = None
        backbone_stage4_0_branches_1_1_relu = self.backbone_stage4_0_branches_1_1_relu(
            backbone_stage4_0_branches_1_1_bn1)
        backbone_stage4_0_branches_1_1_bn1 = None
        backbone_stage4_0_branches_1_1_conv2 = self.backbone_stage4_0_branches_1_1_conv2(
            backbone_stage4_0_branches_1_1_relu)
        backbone_stage4_0_branches_1_1_relu = None
        backbone_stage4_0_branches_1_1_bn2 = self.backbone_stage4_0_branches_1_1_bn2(
            backbone_stage4_0_branches_1_1_conv2)
        backbone_stage4_0_branches_1_1_conv2 = None
        add_58_f = self.float_functional_simple_78.add_relu(
            backbone_stage4_0_branches_1_1_bn2, add_57_f)
        backbone_stage4_0_branches_1_1_bn2 = None
        add_57_f = None
        backbone_stage4_0_branches_2_0_conv1 = self.backbone_stage4_0_branches_2_0_conv1(
            add_54_f)
        backbone_stage4_0_branches_2_0_bn1 = self.backbone_stage4_0_branches_2_0_bn1(
            backbone_stage4_0_branches_2_0_conv1)
        backbone_stage4_0_branches_2_0_conv1 = None
        backbone_stage4_0_branches_2_0_relu = self.backbone_stage4_0_branches_2_0_relu(
            backbone_stage4_0_branches_2_0_bn1)
        backbone_stage4_0_branches_2_0_bn1 = None
        backbone_stage4_0_branches_2_0_conv2 = self.backbone_stage4_0_branches_2_0_conv2(
            backbone_stage4_0_branches_2_0_relu)
        backbone_stage4_0_branches_2_0_relu = None
        backbone_stage4_0_branches_2_0_bn2 = self.backbone_stage4_0_branches_2_0_bn2(
            backbone_stage4_0_branches_2_0_conv2)
        backbone_stage4_0_branches_2_0_conv2 = None
        add_59_f = self.float_functional_simple_79.add_relu(
            backbone_stage4_0_branches_2_0_bn2, add_54_f)
        backbone_stage4_0_branches_2_0_bn2 = None
        add_54_f = None
        backbone_stage4_0_branches_2_1_conv1 = self.backbone_stage4_0_branches_2_1_conv1(
            add_59_f)
        backbone_stage4_0_branches_2_1_bn1 = self.backbone_stage4_0_branches_2_1_bn1(
            backbone_stage4_0_branches_2_1_conv1)
        backbone_stage4_0_branches_2_1_conv1 = None
        backbone_stage4_0_branches_2_1_relu = self.backbone_stage4_0_branches_2_1_relu(
            backbone_stage4_0_branches_2_1_bn1)
        backbone_stage4_0_branches_2_1_bn1 = None
        backbone_stage4_0_branches_2_1_conv2 = self.backbone_stage4_0_branches_2_1_conv2(
            backbone_stage4_0_branches_2_1_relu)
        backbone_stage4_0_branches_2_1_relu = None
        backbone_stage4_0_branches_2_1_bn2 = self.backbone_stage4_0_branches_2_1_bn2(
            backbone_stage4_0_branches_2_1_conv2)
        backbone_stage4_0_branches_2_1_conv2 = None
        add_60_f = self.float_functional_simple_80.add_relu(
            backbone_stage4_0_branches_2_1_bn2, add_59_f)
        backbone_stage4_0_branches_2_1_bn2 = None
        add_59_f = None
        backbone_stage4_0_branches_3_0_conv1 = self.backbone_stage4_0_branches_3_0_conv1(
            backbone_transition3_3_0_2)
        backbone_stage4_0_branches_3_0_bn1 = self.backbone_stage4_0_branches_3_0_bn1(
            backbone_stage4_0_branches_3_0_conv1)
        backbone_stage4_0_branches_3_0_conv1 = None
        backbone_stage4_0_branches_3_0_relu = self.backbone_stage4_0_branches_3_0_relu(
            backbone_stage4_0_branches_3_0_bn1)
        backbone_stage4_0_branches_3_0_bn1 = None
        backbone_stage4_0_branches_3_0_conv2 = self.backbone_stage4_0_branches_3_0_conv2(
            backbone_stage4_0_branches_3_0_relu)
        backbone_stage4_0_branches_3_0_relu = None
        backbone_stage4_0_branches_3_0_bn2 = self.backbone_stage4_0_branches_3_0_bn2(
            backbone_stage4_0_branches_3_0_conv2)
        backbone_stage4_0_branches_3_0_conv2 = None
        add_61_f = self.float_functional_simple_81.add_relu(
            backbone_stage4_0_branches_3_0_bn2, backbone_transition3_3_0_2)
        backbone_stage4_0_branches_3_0_bn2 = None
        backbone_transition3_3_0_2 = None
        backbone_stage4_0_branches_3_1_conv1 = self.backbone_stage4_0_branches_3_1_conv1(
            add_61_f)
        backbone_stage4_0_branches_3_1_bn1 = self.backbone_stage4_0_branches_3_1_bn1(
            backbone_stage4_0_branches_3_1_conv1)
        backbone_stage4_0_branches_3_1_conv1 = None
        backbone_stage4_0_branches_3_1_relu = self.backbone_stage4_0_branches_3_1_relu(
            backbone_stage4_0_branches_3_1_bn1)
        backbone_stage4_0_branches_3_1_bn1 = None
        backbone_stage4_0_branches_3_1_conv2 = self.backbone_stage4_0_branches_3_1_conv2(
            backbone_stage4_0_branches_3_1_relu)
        backbone_stage4_0_branches_3_1_relu = None
        backbone_stage4_0_branches_3_1_bn2 = self.backbone_stage4_0_branches_3_1_bn2(
            backbone_stage4_0_branches_3_1_conv2)
        backbone_stage4_0_branches_3_1_conv2 = None
        add_62_f = self.float_functional_simple_82.add_relu(
            backbone_stage4_0_branches_3_1_bn2, add_61_f)
        backbone_stage4_0_branches_3_1_bn2 = None
        add_61_f = None
        add_63_f = self.float_functional_simple_83.add_scalar(add_56_f, 0)
        backbone_stage4_0_fuse_layers_0_1_0 = self.backbone_stage4_0_fuse_layers_0_1_0(
            add_58_f)
        backbone_stage4_0_fuse_layers_0_1_1 = self.backbone_stage4_0_fuse_layers_0_1_1(
            backbone_stage4_0_fuse_layers_0_1_0)
        backbone_stage4_0_fuse_layers_0_1_0 = None
        shape_20_f = backbone_stage4_0_fuse_layers_0_1_1.shape
        shape_20_f = None
        interpolate_10_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_0_1_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage4_0_fuse_layers_0_1_1 = None
        shape_21_f = interpolate_10_f.shape
        eq_20_f = shape_21_f[2].__eq__(shape_21_f[2])
        eq_21_f = shape_21_f[3].__eq__(shape_21_f[3])
        shape_21_f = None
        add_64_f = self.float_functional_simple_86.add(add_63_f,
                                                       interpolate_10_f)
        add_63_f = None
        interpolate_10_f = None
        backbone_stage4_0_fuse_layers_0_2_0 = self.backbone_stage4_0_fuse_layers_0_2_0(
            add_60_f)
        backbone_stage4_0_fuse_layers_0_2_1 = self.backbone_stage4_0_fuse_layers_0_2_1(
            backbone_stage4_0_fuse_layers_0_2_0)
        backbone_stage4_0_fuse_layers_0_2_0 = None
        shape_22_f = backbone_stage4_0_fuse_layers_0_2_1.shape
        shape_22_f = None
        interpolate_11_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_0_2_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage4_0_fuse_layers_0_2_1 = None
        shape_23_f = interpolate_11_f.shape
        eq_22_f = shape_23_f[2].__eq__(shape_23_f[2])
        eq_23_f = shape_23_f[3].__eq__(shape_23_f[3])
        shape_23_f = None
        add_65_f = self.float_functional_simple_89.add(add_64_f,
                                                       interpolate_11_f)
        add_64_f = None
        interpolate_11_f = None
        backbone_stage4_0_fuse_layers_0_3_0 = self.backbone_stage4_0_fuse_layers_0_3_0(
            add_62_f)
        backbone_stage4_0_fuse_layers_0_3_1 = self.backbone_stage4_0_fuse_layers_0_3_1(
            backbone_stage4_0_fuse_layers_0_3_0)
        backbone_stage4_0_fuse_layers_0_3_0 = None
        shape_24_f = backbone_stage4_0_fuse_layers_0_3_1.shape
        shape_24_f = None
        interpolate_12_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_0_3_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage4_0_fuse_layers_0_3_1 = None
        shape_25_f = interpolate_12_f.shape
        eq_24_f = shape_25_f[2].__eq__(shape_25_f[2])
        eq_25_f = shape_25_f[3].__eq__(shape_25_f[3])
        shape_25_f = None
        add_66_f = self.float_functional_simple_92.add_relu(
            add_65_f, interpolate_12_f)
        add_65_f = None
        interpolate_12_f = None
        backbone_stage4_0_fuse_layers_1_0_0_0 = self.backbone_stage4_0_fuse_layers_1_0_0_0(
            add_56_f)
        backbone_stage4_0_fuse_layers_1_0_0_1 = self.backbone_stage4_0_fuse_layers_1_0_0_1(
            backbone_stage4_0_fuse_layers_1_0_0_0)
        backbone_stage4_0_fuse_layers_1_0_0_0 = None
        add_67_f = self.float_functional_simple_93.add_scalar(
            backbone_stage4_0_fuse_layers_1_0_0_1, 0)
        backbone_stage4_0_fuse_layers_1_0_0_1 = None
        add_68_f = self.float_functional_simple_94.add(add_67_f, add_58_f)
        add_67_f = None
        backbone_stage4_0_fuse_layers_1_2_0 = self.backbone_stage4_0_fuse_layers_1_2_0(
            add_60_f)
        backbone_stage4_0_fuse_layers_1_2_1 = self.backbone_stage4_0_fuse_layers_1_2_1(
            backbone_stage4_0_fuse_layers_1_2_0)
        backbone_stage4_0_fuse_layers_1_2_0 = None
        shape_26_f = backbone_stage4_0_fuse_layers_1_2_1.shape
        shape_26_f = None
        interpolate_13_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_1_2_1, [28, 28], None, 'bilinear',
            False)
        backbone_stage4_0_fuse_layers_1_2_1 = None
        shape_27_f = interpolate_13_f.shape
        eq_26_f = shape_27_f[2].__eq__(shape_27_f[2])
        eq_27_f = shape_27_f[3].__eq__(shape_27_f[3])
        shape_27_f = None
        add_69_f = self.float_functional_simple_97.add(add_68_f,
                                                       interpolate_13_f)
        add_68_f = None
        interpolate_13_f = None
        backbone_stage4_0_fuse_layers_1_3_0 = self.backbone_stage4_0_fuse_layers_1_3_0(
            add_62_f)
        backbone_stage4_0_fuse_layers_1_3_1 = self.backbone_stage4_0_fuse_layers_1_3_1(
            backbone_stage4_0_fuse_layers_1_3_0)
        backbone_stage4_0_fuse_layers_1_3_0 = None
        shape_28_f = backbone_stage4_0_fuse_layers_1_3_1.shape
        shape_28_f = None
        interpolate_14_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_1_3_1, [28, 28], None, 'bilinear',
            False)
        backbone_stage4_0_fuse_layers_1_3_1 = None
        shape_29_f = interpolate_14_f.shape
        eq_28_f = shape_29_f[2].__eq__(shape_29_f[2])
        eq_29_f = shape_29_f[3].__eq__(shape_29_f[3])
        shape_29_f = None
        add_70_f = self.float_functional_simple_100.add_relu(
            add_69_f, interpolate_14_f)
        add_69_f = None
        interpolate_14_f = None
        backbone_stage4_0_fuse_layers_2_0_0_0 = self.backbone_stage4_0_fuse_layers_2_0_0_0(
            add_56_f)
        backbone_stage4_0_fuse_layers_2_0_0_1 = self.backbone_stage4_0_fuse_layers_2_0_0_1(
            backbone_stage4_0_fuse_layers_2_0_0_0)
        backbone_stage4_0_fuse_layers_2_0_0_0 = None
        backbone_stage4_0_fuse_layers_2_0_0_2 = self.backbone_stage4_0_fuse_layers_2_0_0_2(
            backbone_stage4_0_fuse_layers_2_0_0_1)
        backbone_stage4_0_fuse_layers_2_0_0_1 = None
        backbone_stage4_0_fuse_layers_2_0_1_0 = self.backbone_stage4_0_fuse_layers_2_0_1_0(
            backbone_stage4_0_fuse_layers_2_0_0_2)
        backbone_stage4_0_fuse_layers_2_0_0_2 = None
        backbone_stage4_0_fuse_layers_2_0_1_1 = self.backbone_stage4_0_fuse_layers_2_0_1_1(
            backbone_stage4_0_fuse_layers_2_0_1_0)
        backbone_stage4_0_fuse_layers_2_0_1_0 = None
        add_71_f = self.float_functional_simple_101.add_scalar(
            backbone_stage4_0_fuse_layers_2_0_1_1, 0)
        backbone_stage4_0_fuse_layers_2_0_1_1 = None
        backbone_stage4_0_fuse_layers_2_1_0_0 = self.backbone_stage4_0_fuse_layers_2_1_0_0(
            add_58_f)
        backbone_stage4_0_fuse_layers_2_1_0_1 = self.backbone_stage4_0_fuse_layers_2_1_0_1(
            backbone_stage4_0_fuse_layers_2_1_0_0)
        backbone_stage4_0_fuse_layers_2_1_0_0 = None
        add_72_f = self.float_functional_simple_102.add(
            add_71_f, backbone_stage4_0_fuse_layers_2_1_0_1)
        add_71_f = None
        backbone_stage4_0_fuse_layers_2_1_0_1 = None
        add_73_f = self.float_functional_simple_103.add(add_72_f, add_60_f)
        add_72_f = None
        backbone_stage4_0_fuse_layers_2_3_0 = self.backbone_stage4_0_fuse_layers_2_3_0(
            add_62_f)
        backbone_stage4_0_fuse_layers_2_3_1 = self.backbone_stage4_0_fuse_layers_2_3_1(
            backbone_stage4_0_fuse_layers_2_3_0)
        backbone_stage4_0_fuse_layers_2_3_0 = None
        shape_30_f = backbone_stage4_0_fuse_layers_2_3_1.shape
        shape_30_f = None
        interpolate_15_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_2_3_1, [14, 14], None, 'bilinear',
            False)
        backbone_stage4_0_fuse_layers_2_3_1 = None
        shape_31_f = interpolate_15_f.shape
        eq_30_f = shape_31_f[2].__eq__(shape_31_f[2])
        eq_31_f = shape_31_f[3].__eq__(shape_31_f[3])
        shape_31_f = None
        add_74_f = self.float_functional_simple_106.add_relu(
            add_73_f, interpolate_15_f)
        add_73_f = None
        interpolate_15_f = None
        backbone_stage4_0_fuse_layers_3_0_0_0 = self.backbone_stage4_0_fuse_layers_3_0_0_0(
            add_56_f)
        add_56_f = None
        backbone_stage4_0_fuse_layers_3_0_0_1 = self.backbone_stage4_0_fuse_layers_3_0_0_1(
            backbone_stage4_0_fuse_layers_3_0_0_0)
        backbone_stage4_0_fuse_layers_3_0_0_0 = None
        backbone_stage4_0_fuse_layers_3_0_0_2 = self.backbone_stage4_0_fuse_layers_3_0_0_2(
            backbone_stage4_0_fuse_layers_3_0_0_1)
        backbone_stage4_0_fuse_layers_3_0_0_1 = None
        backbone_stage4_0_fuse_layers_3_0_1_0 = self.backbone_stage4_0_fuse_layers_3_0_1_0(
            backbone_stage4_0_fuse_layers_3_0_0_2)
        backbone_stage4_0_fuse_layers_3_0_0_2 = None
        backbone_stage4_0_fuse_layers_3_0_1_1 = self.backbone_stage4_0_fuse_layers_3_0_1_1(
            backbone_stage4_0_fuse_layers_3_0_1_0)
        backbone_stage4_0_fuse_layers_3_0_1_0 = None
        backbone_stage4_0_fuse_layers_3_0_1_2 = self.backbone_stage4_0_fuse_layers_3_0_1_2(
            backbone_stage4_0_fuse_layers_3_0_1_1)
        backbone_stage4_0_fuse_layers_3_0_1_1 = None
        backbone_stage4_0_fuse_layers_3_0_2_0 = self.backbone_stage4_0_fuse_layers_3_0_2_0(
            backbone_stage4_0_fuse_layers_3_0_1_2)
        backbone_stage4_0_fuse_layers_3_0_1_2 = None
        backbone_stage4_0_fuse_layers_3_0_2_1 = self.backbone_stage4_0_fuse_layers_3_0_2_1(
            backbone_stage4_0_fuse_layers_3_0_2_0)
        backbone_stage4_0_fuse_layers_3_0_2_0 = None
        add_75_f = self.float_functional_simple_107.add_scalar(
            backbone_stage4_0_fuse_layers_3_0_2_1, 0)
        backbone_stage4_0_fuse_layers_3_0_2_1 = None
        backbone_stage4_0_fuse_layers_3_1_0_0 = self.backbone_stage4_0_fuse_layers_3_1_0_0(
            add_58_f)
        add_58_f = None
        backbone_stage4_0_fuse_layers_3_1_0_1 = self.backbone_stage4_0_fuse_layers_3_1_0_1(
            backbone_stage4_0_fuse_layers_3_1_0_0)
        backbone_stage4_0_fuse_layers_3_1_0_0 = None
        backbone_stage4_0_fuse_layers_3_1_0_2 = self.backbone_stage4_0_fuse_layers_3_1_0_2(
            backbone_stage4_0_fuse_layers_3_1_0_1)
        backbone_stage4_0_fuse_layers_3_1_0_1 = None
        backbone_stage4_0_fuse_layers_3_1_1_0 = self.backbone_stage4_0_fuse_layers_3_1_1_0(
            backbone_stage4_0_fuse_layers_3_1_0_2)
        backbone_stage4_0_fuse_layers_3_1_0_2 = None
        backbone_stage4_0_fuse_layers_3_1_1_1 = self.backbone_stage4_0_fuse_layers_3_1_1_1(
            backbone_stage4_0_fuse_layers_3_1_1_0)
        backbone_stage4_0_fuse_layers_3_1_1_0 = None
        add_76_f = self.float_functional_simple_108.add(
            add_75_f, backbone_stage4_0_fuse_layers_3_1_1_1)
        add_75_f = None
        backbone_stage4_0_fuse_layers_3_1_1_1 = None
        backbone_stage4_0_fuse_layers_3_2_0_0 = self.backbone_stage4_0_fuse_layers_3_2_0_0(
            add_60_f)
        add_60_f = None
        backbone_stage4_0_fuse_layers_3_2_0_1 = self.backbone_stage4_0_fuse_layers_3_2_0_1(
            backbone_stage4_0_fuse_layers_3_2_0_0)
        backbone_stage4_0_fuse_layers_3_2_0_0 = None
        add_77_f = self.float_functional_simple_109.add(
            add_76_f, backbone_stage4_0_fuse_layers_3_2_0_1)
        add_76_f = None
        backbone_stage4_0_fuse_layers_3_2_0_1 = None
        add_78_f = self.float_functional_simple_110.add_relu(
            add_77_f, add_62_f)
        add_77_f = None
        add_62_f = None
        backbone_stage4_1_branches_0_0_conv1 = self.backbone_stage4_1_branches_0_0_conv1(
            add_66_f)
        backbone_stage4_1_branches_0_0_bn1 = self.backbone_stage4_1_branches_0_0_bn1(
            backbone_stage4_1_branches_0_0_conv1)
        backbone_stage4_1_branches_0_0_conv1 = None
        backbone_stage4_1_branches_0_0_relu = self.backbone_stage4_1_branches_0_0_relu(
            backbone_stage4_1_branches_0_0_bn1)
        backbone_stage4_1_branches_0_0_bn1 = None
        backbone_stage4_1_branches_0_0_conv2 = self.backbone_stage4_1_branches_0_0_conv2(
            backbone_stage4_1_branches_0_0_relu)
        backbone_stage4_1_branches_0_0_relu = None
        backbone_stage4_1_branches_0_0_bn2 = self.backbone_stage4_1_branches_0_0_bn2(
            backbone_stage4_1_branches_0_0_conv2)
        backbone_stage4_1_branches_0_0_conv2 = None
        add_79_f = self.float_functional_simple_111.add_relu(
            backbone_stage4_1_branches_0_0_bn2, add_66_f)
        backbone_stage4_1_branches_0_0_bn2 = None
        add_66_f = None
        backbone_stage4_1_branches_0_1_conv1 = self.backbone_stage4_1_branches_0_1_conv1(
            add_79_f)
        backbone_stage4_1_branches_0_1_bn1 = self.backbone_stage4_1_branches_0_1_bn1(
            backbone_stage4_1_branches_0_1_conv1)
        backbone_stage4_1_branches_0_1_conv1 = None
        backbone_stage4_1_branches_0_1_relu = self.backbone_stage4_1_branches_0_1_relu(
            backbone_stage4_1_branches_0_1_bn1)
        backbone_stage4_1_branches_0_1_bn1 = None
        backbone_stage4_1_branches_0_1_conv2 = self.backbone_stage4_1_branches_0_1_conv2(
            backbone_stage4_1_branches_0_1_relu)
        backbone_stage4_1_branches_0_1_relu = None
        backbone_stage4_1_branches_0_1_bn2 = self.backbone_stage4_1_branches_0_1_bn2(
            backbone_stage4_1_branches_0_1_conv2)
        backbone_stage4_1_branches_0_1_conv2 = None
        add_80_f = self.float_functional_simple_112.add_relu(
            backbone_stage4_1_branches_0_1_bn2, add_79_f)
        backbone_stage4_1_branches_0_1_bn2 = None
        add_79_f = None
        backbone_stage4_1_branches_1_0_conv1 = self.backbone_stage4_1_branches_1_0_conv1(
            add_70_f)
        backbone_stage4_1_branches_1_0_bn1 = self.backbone_stage4_1_branches_1_0_bn1(
            backbone_stage4_1_branches_1_0_conv1)
        backbone_stage4_1_branches_1_0_conv1 = None
        backbone_stage4_1_branches_1_0_relu = self.backbone_stage4_1_branches_1_0_relu(
            backbone_stage4_1_branches_1_0_bn1)
        backbone_stage4_1_branches_1_0_bn1 = None
        backbone_stage4_1_branches_1_0_conv2 = self.backbone_stage4_1_branches_1_0_conv2(
            backbone_stage4_1_branches_1_0_relu)
        backbone_stage4_1_branches_1_0_relu = None
        backbone_stage4_1_branches_1_0_bn2 = self.backbone_stage4_1_branches_1_0_bn2(
            backbone_stage4_1_branches_1_0_conv2)
        backbone_stage4_1_branches_1_0_conv2 = None
        add_81_f = self.float_functional_simple_113.add_relu(
            backbone_stage4_1_branches_1_0_bn2, add_70_f)
        backbone_stage4_1_branches_1_0_bn2 = None
        add_70_f = None
        backbone_stage4_1_branches_1_1_conv1 = self.backbone_stage4_1_branches_1_1_conv1(
            add_81_f)
        backbone_stage4_1_branches_1_1_bn1 = self.backbone_stage4_1_branches_1_1_bn1(
            backbone_stage4_1_branches_1_1_conv1)
        backbone_stage4_1_branches_1_1_conv1 = None
        backbone_stage4_1_branches_1_1_relu = self.backbone_stage4_1_branches_1_1_relu(
            backbone_stage4_1_branches_1_1_bn1)
        backbone_stage4_1_branches_1_1_bn1 = None
        backbone_stage4_1_branches_1_1_conv2 = self.backbone_stage4_1_branches_1_1_conv2(
            backbone_stage4_1_branches_1_1_relu)
        backbone_stage4_1_branches_1_1_relu = None
        backbone_stage4_1_branches_1_1_bn2 = self.backbone_stage4_1_branches_1_1_bn2(
            backbone_stage4_1_branches_1_1_conv2)
        backbone_stage4_1_branches_1_1_conv2 = None
        add_82_f = self.float_functional_simple_114.add_relu(
            backbone_stage4_1_branches_1_1_bn2, add_81_f)
        backbone_stage4_1_branches_1_1_bn2 = None
        add_81_f = None
        backbone_stage4_1_branches_2_0_conv1 = self.backbone_stage4_1_branches_2_0_conv1(
            add_74_f)
        backbone_stage4_1_branches_2_0_bn1 = self.backbone_stage4_1_branches_2_0_bn1(
            backbone_stage4_1_branches_2_0_conv1)
        backbone_stage4_1_branches_2_0_conv1 = None
        backbone_stage4_1_branches_2_0_relu = self.backbone_stage4_1_branches_2_0_relu(
            backbone_stage4_1_branches_2_0_bn1)
        backbone_stage4_1_branches_2_0_bn1 = None
        backbone_stage4_1_branches_2_0_conv2 = self.backbone_stage4_1_branches_2_0_conv2(
            backbone_stage4_1_branches_2_0_relu)
        backbone_stage4_1_branches_2_0_relu = None
        backbone_stage4_1_branches_2_0_bn2 = self.backbone_stage4_1_branches_2_0_bn2(
            backbone_stage4_1_branches_2_0_conv2)
        backbone_stage4_1_branches_2_0_conv2 = None
        add_83_f = self.float_functional_simple_115.add_relu(
            backbone_stage4_1_branches_2_0_bn2, add_74_f)
        backbone_stage4_1_branches_2_0_bn2 = None
        add_74_f = None
        backbone_stage4_1_branches_2_1_conv1 = self.backbone_stage4_1_branches_2_1_conv1(
            add_83_f)
        backbone_stage4_1_branches_2_1_bn1 = self.backbone_stage4_1_branches_2_1_bn1(
            backbone_stage4_1_branches_2_1_conv1)
        backbone_stage4_1_branches_2_1_conv1 = None
        backbone_stage4_1_branches_2_1_relu = self.backbone_stage4_1_branches_2_1_relu(
            backbone_stage4_1_branches_2_1_bn1)
        backbone_stage4_1_branches_2_1_bn1 = None
        backbone_stage4_1_branches_2_1_conv2 = self.backbone_stage4_1_branches_2_1_conv2(
            backbone_stage4_1_branches_2_1_relu)
        backbone_stage4_1_branches_2_1_relu = None
        backbone_stage4_1_branches_2_1_bn2 = self.backbone_stage4_1_branches_2_1_bn2(
            backbone_stage4_1_branches_2_1_conv2)
        backbone_stage4_1_branches_2_1_conv2 = None
        add_84_f = self.float_functional_simple_116.add_relu(
            backbone_stage4_1_branches_2_1_bn2, add_83_f)
        backbone_stage4_1_branches_2_1_bn2 = None
        add_83_f = None
        backbone_stage4_1_branches_3_0_conv1 = self.backbone_stage4_1_branches_3_0_conv1(
            add_78_f)
        backbone_stage4_1_branches_3_0_bn1 = self.backbone_stage4_1_branches_3_0_bn1(
            backbone_stage4_1_branches_3_0_conv1)
        backbone_stage4_1_branches_3_0_conv1 = None
        backbone_stage4_1_branches_3_0_relu = self.backbone_stage4_1_branches_3_0_relu(
            backbone_stage4_1_branches_3_0_bn1)
        backbone_stage4_1_branches_3_0_bn1 = None
        backbone_stage4_1_branches_3_0_conv2 = self.backbone_stage4_1_branches_3_0_conv2(
            backbone_stage4_1_branches_3_0_relu)
        backbone_stage4_1_branches_3_0_relu = None
        backbone_stage4_1_branches_3_0_bn2 = self.backbone_stage4_1_branches_3_0_bn2(
            backbone_stage4_1_branches_3_0_conv2)
        backbone_stage4_1_branches_3_0_conv2 = None
        add_85_f = self.float_functional_simple_117.add_relu(
            backbone_stage4_1_branches_3_0_bn2, add_78_f)
        backbone_stage4_1_branches_3_0_bn2 = None
        add_78_f = None
        backbone_stage4_1_branches_3_1_conv1 = self.backbone_stage4_1_branches_3_1_conv1(
            add_85_f)
        backbone_stage4_1_branches_3_1_bn1 = self.backbone_stage4_1_branches_3_1_bn1(
            backbone_stage4_1_branches_3_1_conv1)
        backbone_stage4_1_branches_3_1_conv1 = None
        backbone_stage4_1_branches_3_1_relu = self.backbone_stage4_1_branches_3_1_relu(
            backbone_stage4_1_branches_3_1_bn1)
        backbone_stage4_1_branches_3_1_bn1 = None
        backbone_stage4_1_branches_3_1_conv2 = self.backbone_stage4_1_branches_3_1_conv2(
            backbone_stage4_1_branches_3_1_relu)
        backbone_stage4_1_branches_3_1_relu = None
        backbone_stage4_1_branches_3_1_bn2 = self.backbone_stage4_1_branches_3_1_bn2(
            backbone_stage4_1_branches_3_1_conv2)
        backbone_stage4_1_branches_3_1_conv2 = None
        add_86_f = self.float_functional_simple_118.add_relu(
            backbone_stage4_1_branches_3_1_bn2, add_85_f)
        backbone_stage4_1_branches_3_1_bn2 = None
        add_85_f = None
        add_87_f = self.float_functional_simple_119.add_scalar(add_80_f, 0)
        backbone_stage4_1_fuse_layers_0_1_0 = self.backbone_stage4_1_fuse_layers_0_1_0(
            add_82_f)
        backbone_stage4_1_fuse_layers_0_1_1 = self.backbone_stage4_1_fuse_layers_0_1_1(
            backbone_stage4_1_fuse_layers_0_1_0)
        backbone_stage4_1_fuse_layers_0_1_0 = None
        shape_32_f = backbone_stage4_1_fuse_layers_0_1_1.shape
        shape_32_f = None
        interpolate_16_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_0_1_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage4_1_fuse_layers_0_1_1 = None
        shape_33_f = interpolate_16_f.shape
        eq_32_f = shape_33_f[2].__eq__(shape_33_f[2])
        eq_33_f = shape_33_f[3].__eq__(shape_33_f[3])
        shape_33_f = None
        add_88_f = self.float_functional_simple_122.add(
            add_87_f, interpolate_16_f)
        add_87_f = None
        interpolate_16_f = None
        backbone_stage4_1_fuse_layers_0_2_0 = self.backbone_stage4_1_fuse_layers_0_2_0(
            add_84_f)
        backbone_stage4_1_fuse_layers_0_2_1 = self.backbone_stage4_1_fuse_layers_0_2_1(
            backbone_stage4_1_fuse_layers_0_2_0)
        backbone_stage4_1_fuse_layers_0_2_0 = None
        shape_34_f = backbone_stage4_1_fuse_layers_0_2_1.shape
        shape_34_f = None
        interpolate_17_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_0_2_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage4_1_fuse_layers_0_2_1 = None
        shape_35_f = interpolate_17_f.shape
        eq_34_f = shape_35_f[2].__eq__(shape_35_f[2])
        eq_35_f = shape_35_f[3].__eq__(shape_35_f[3])
        shape_35_f = None
        add_89_f = self.float_functional_simple_125.add(
            add_88_f, interpolate_17_f)
        add_88_f = None
        interpolate_17_f = None
        backbone_stage4_1_fuse_layers_0_3_0 = self.backbone_stage4_1_fuse_layers_0_3_0(
            add_86_f)
        backbone_stage4_1_fuse_layers_0_3_1 = self.backbone_stage4_1_fuse_layers_0_3_1(
            backbone_stage4_1_fuse_layers_0_3_0)
        backbone_stage4_1_fuse_layers_0_3_0 = None
        shape_36_f = backbone_stage4_1_fuse_layers_0_3_1.shape
        shape_36_f = None
        interpolate_18_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_0_3_1, [56, 56], None, 'bilinear',
            False)
        backbone_stage4_1_fuse_layers_0_3_1 = None
        shape_37_f = interpolate_18_f.shape
        eq_36_f = shape_37_f[2].__eq__(shape_37_f[2])
        eq_37_f = shape_37_f[3].__eq__(shape_37_f[3])
        shape_37_f = None
        add_90_f = self.float_functional_simple_128.add_relu(
            add_89_f, interpolate_18_f)
        add_89_f = None
        interpolate_18_f = None
        backbone_stage4_1_fuse_layers_1_0_0_0 = self.backbone_stage4_1_fuse_layers_1_0_0_0(
            add_80_f)
        backbone_stage4_1_fuse_layers_1_0_0_1 = self.backbone_stage4_1_fuse_layers_1_0_0_1(
            backbone_stage4_1_fuse_layers_1_0_0_0)
        backbone_stage4_1_fuse_layers_1_0_0_0 = None
        add_91_f = self.float_functional_simple_129.add_scalar(
            backbone_stage4_1_fuse_layers_1_0_0_1, 0)
        backbone_stage4_1_fuse_layers_1_0_0_1 = None
        add_92_f = self.float_functional_simple_130.add(add_91_f, add_82_f)
        add_91_f = None
        backbone_stage4_1_fuse_layers_1_2_0 = self.backbone_stage4_1_fuse_layers_1_2_0(
            add_84_f)
        backbone_stage4_1_fuse_layers_1_2_1 = self.backbone_stage4_1_fuse_layers_1_2_1(
            backbone_stage4_1_fuse_layers_1_2_0)
        backbone_stage4_1_fuse_layers_1_2_0 = None
        shape_38_f = backbone_stage4_1_fuse_layers_1_2_1.shape
        shape_38_f = None
        interpolate_19_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_1_2_1, [28, 28], None, 'bilinear',
            False)
        backbone_stage4_1_fuse_layers_1_2_1 = None
        shape_39_f = interpolate_19_f.shape
        eq_38_f = shape_39_f[2].__eq__(shape_39_f[2])
        eq_39_f = shape_39_f[3].__eq__(shape_39_f[3])
        shape_39_f = None
        add_93_f = self.float_functional_simple_133.add(
            add_92_f, interpolate_19_f)
        add_92_f = None
        interpolate_19_f = None
        backbone_stage4_1_fuse_layers_1_3_0 = self.backbone_stage4_1_fuse_layers_1_3_0(
            add_86_f)
        backbone_stage4_1_fuse_layers_1_3_1 = self.backbone_stage4_1_fuse_layers_1_3_1(
            backbone_stage4_1_fuse_layers_1_3_0)
        backbone_stage4_1_fuse_layers_1_3_0 = None
        shape_40_f = backbone_stage4_1_fuse_layers_1_3_1.shape
        shape_40_f = None
        interpolate_20_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_1_3_1, [28, 28], None, 'bilinear',
            False)
        backbone_stage4_1_fuse_layers_1_3_1 = None
        shape_41_f = interpolate_20_f.shape
        eq_40_f = shape_41_f[2].__eq__(shape_41_f[2])
        eq_41_f = shape_41_f[3].__eq__(shape_41_f[3])
        shape_41_f = None
        add_94_f = self.float_functional_simple_136.add_relu(
            add_93_f, interpolate_20_f)
        add_93_f = None
        interpolate_20_f = None
        backbone_stage4_1_fuse_layers_2_0_0_0 = self.backbone_stage4_1_fuse_layers_2_0_0_0(
            add_80_f)
        backbone_stage4_1_fuse_layers_2_0_0_1 = self.backbone_stage4_1_fuse_layers_2_0_0_1(
            backbone_stage4_1_fuse_layers_2_0_0_0)
        backbone_stage4_1_fuse_layers_2_0_0_0 = None
        backbone_stage4_1_fuse_layers_2_0_0_2 = self.backbone_stage4_1_fuse_layers_2_0_0_2(
            backbone_stage4_1_fuse_layers_2_0_0_1)
        backbone_stage4_1_fuse_layers_2_0_0_1 = None
        backbone_stage4_1_fuse_layers_2_0_1_0 = self.backbone_stage4_1_fuse_layers_2_0_1_0(
            backbone_stage4_1_fuse_layers_2_0_0_2)
        backbone_stage4_1_fuse_layers_2_0_0_2 = None
        backbone_stage4_1_fuse_layers_2_0_1_1 = self.backbone_stage4_1_fuse_layers_2_0_1_1(
            backbone_stage4_1_fuse_layers_2_0_1_0)
        backbone_stage4_1_fuse_layers_2_0_1_0 = None
        add_95_f = self.float_functional_simple_137.add_scalar(
            backbone_stage4_1_fuse_layers_2_0_1_1, 0)
        backbone_stage4_1_fuse_layers_2_0_1_1 = None
        backbone_stage4_1_fuse_layers_2_1_0_0 = self.backbone_stage4_1_fuse_layers_2_1_0_0(
            add_82_f)
        backbone_stage4_1_fuse_layers_2_1_0_1 = self.backbone_stage4_1_fuse_layers_2_1_0_1(
            backbone_stage4_1_fuse_layers_2_1_0_0)
        backbone_stage4_1_fuse_layers_2_1_0_0 = None
        add_96_f = self.float_functional_simple_138.add(
            add_95_f, backbone_stage4_1_fuse_layers_2_1_0_1)
        add_95_f = None
        backbone_stage4_1_fuse_layers_2_1_0_1 = None
        add_97_f = self.float_functional_simple_139.add(add_96_f, add_84_f)
        add_96_f = None
        backbone_stage4_1_fuse_layers_2_3_0 = self.backbone_stage4_1_fuse_layers_2_3_0(
            add_86_f)
        backbone_stage4_1_fuse_layers_2_3_1 = self.backbone_stage4_1_fuse_layers_2_3_1(
            backbone_stage4_1_fuse_layers_2_3_0)
        backbone_stage4_1_fuse_layers_2_3_0 = None
        shape_42_f = backbone_stage4_1_fuse_layers_2_3_1.shape
        shape_42_f = None
        interpolate_21_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_2_3_1, [14, 14], None, 'bilinear',
            False)
        backbone_stage4_1_fuse_layers_2_3_1 = None
        shape_43_f = interpolate_21_f.shape
        eq_42_f = shape_43_f[2].__eq__(shape_43_f[2])
        eq_43_f = shape_43_f[3].__eq__(shape_43_f[3])
        shape_43_f = None
        add_98_f = self.float_functional_simple_142.add_relu(
            add_97_f, interpolate_21_f)
        add_97_f = None
        interpolate_21_f = None
        backbone_stage4_1_fuse_layers_3_0_0_0 = self.backbone_stage4_1_fuse_layers_3_0_0_0(
            add_80_f)
        add_80_f = None
        backbone_stage4_1_fuse_layers_3_0_0_1 = self.backbone_stage4_1_fuse_layers_3_0_0_1(
            backbone_stage4_1_fuse_layers_3_0_0_0)
        backbone_stage4_1_fuse_layers_3_0_0_0 = None
        backbone_stage4_1_fuse_layers_3_0_0_2 = self.backbone_stage4_1_fuse_layers_3_0_0_2(
            backbone_stage4_1_fuse_layers_3_0_0_1)
        backbone_stage4_1_fuse_layers_3_0_0_1 = None
        backbone_stage4_1_fuse_layers_3_0_1_0 = self.backbone_stage4_1_fuse_layers_3_0_1_0(
            backbone_stage4_1_fuse_layers_3_0_0_2)
        backbone_stage4_1_fuse_layers_3_0_0_2 = None
        backbone_stage4_1_fuse_layers_3_0_1_1 = self.backbone_stage4_1_fuse_layers_3_0_1_1(
            backbone_stage4_1_fuse_layers_3_0_1_0)
        backbone_stage4_1_fuse_layers_3_0_1_0 = None
        backbone_stage4_1_fuse_layers_3_0_1_2 = self.backbone_stage4_1_fuse_layers_3_0_1_2(
            backbone_stage4_1_fuse_layers_3_0_1_1)
        backbone_stage4_1_fuse_layers_3_0_1_1 = None
        backbone_stage4_1_fuse_layers_3_0_2_0 = self.backbone_stage4_1_fuse_layers_3_0_2_0(
            backbone_stage4_1_fuse_layers_3_0_1_2)
        backbone_stage4_1_fuse_layers_3_0_1_2 = None
        backbone_stage4_1_fuse_layers_3_0_2_1 = self.backbone_stage4_1_fuse_layers_3_0_2_1(
            backbone_stage4_1_fuse_layers_3_0_2_0)
        backbone_stage4_1_fuse_layers_3_0_2_0 = None
        add_99_f = self.float_functional_simple_143.add_scalar(
            backbone_stage4_1_fuse_layers_3_0_2_1, 0)
        backbone_stage4_1_fuse_layers_3_0_2_1 = None
        backbone_stage4_1_fuse_layers_3_1_0_0 = self.backbone_stage4_1_fuse_layers_3_1_0_0(
            add_82_f)
        add_82_f = None
        backbone_stage4_1_fuse_layers_3_1_0_1 = self.backbone_stage4_1_fuse_layers_3_1_0_1(
            backbone_stage4_1_fuse_layers_3_1_0_0)
        backbone_stage4_1_fuse_layers_3_1_0_0 = None
        backbone_stage4_1_fuse_layers_3_1_0_2 = self.backbone_stage4_1_fuse_layers_3_1_0_2(
            backbone_stage4_1_fuse_layers_3_1_0_1)
        backbone_stage4_1_fuse_layers_3_1_0_1 = None
        backbone_stage4_1_fuse_layers_3_1_1_0 = self.backbone_stage4_1_fuse_layers_3_1_1_0(
            backbone_stage4_1_fuse_layers_3_1_0_2)
        backbone_stage4_1_fuse_layers_3_1_0_2 = None
        backbone_stage4_1_fuse_layers_3_1_1_1 = self.backbone_stage4_1_fuse_layers_3_1_1_1(
            backbone_stage4_1_fuse_layers_3_1_1_0)
        backbone_stage4_1_fuse_layers_3_1_1_0 = None
        add_100_f = self.float_functional_simple_144.add(
            add_99_f, backbone_stage4_1_fuse_layers_3_1_1_1)
        add_99_f = None
        backbone_stage4_1_fuse_layers_3_1_1_1 = None
        backbone_stage4_1_fuse_layers_3_2_0_0 = self.backbone_stage4_1_fuse_layers_3_2_0_0(
            add_84_f)
        add_84_f = None
        backbone_stage4_1_fuse_layers_3_2_0_1 = self.backbone_stage4_1_fuse_layers_3_2_0_1(
            backbone_stage4_1_fuse_layers_3_2_0_0)
        backbone_stage4_1_fuse_layers_3_2_0_0 = None
        add_101_f = self.float_functional_simple_145.add(
            add_100_f, backbone_stage4_1_fuse_layers_3_2_0_1)
        add_100_f = None
        backbone_stage4_1_fuse_layers_3_2_0_1 = None
        add_102_f = self.float_functional_simple_146.add_relu(
            add_101_f, add_86_f)
        add_101_f = None
        add_86_f = None
        shape_44_f = add_90_f.shape
        interpolate_22_f = torch.nn.functional.interpolate(
            add_90_f, [shape_44_f[2], shape_44_f[3]], None, 'bilinear', False)
        shape_44_f = None
        shape_45_f = add_90_f.shape
        interpolate_23_f = torch.nn.functional.interpolate(
            add_94_f, [shape_45_f[2], shape_45_f[3]], None, 'bilinear', False)
        add_94_f = None
        shape_45_f = None
        shape_46_f = add_90_f.shape
        interpolate_24_f = torch.nn.functional.interpolate(
            add_98_f, [shape_46_f[2], shape_46_f[3]], None, 'bilinear', False)
        add_98_f = None
        shape_46_f = None
        shape_47_f = add_90_f.shape
        add_90_f = None
        interpolate_25_f = torch.nn.functional.interpolate(
            add_102_f, [shape_47_f[2], shape_47_f[3]], None, 'bilinear', False)
        add_102_f = None
        shape_47_f = None
        cat_0_f = self.float_functional_simple_147.cat([
            interpolate_22_f, interpolate_23_f, interpolate_24_f,
            interpolate_25_f
        ],
                                                       dim=1)
        interpolate_22_f = None
        interpolate_23_f = None
        interpolate_24_f = None
        interpolate_25_f = None
        decode_head_convs_0_depthwise_conv_conv = self.decode_head_convs_0_depthwise_conv_conv(
            cat_0_f)
        cat_0_f = None
        decode_head_convs_0_depthwise_conv_bn = self.decode_head_convs_0_depthwise_conv_bn(
            decode_head_convs_0_depthwise_conv_conv)
        decode_head_convs_0_depthwise_conv_conv = None
        decode_head_convs_0_pointwise_conv_conv = self.decode_head_convs_0_pointwise_conv_conv(
            decode_head_convs_0_depthwise_conv_bn)
        decode_head_convs_0_depthwise_conv_bn = None
        decode_head_convs_0_pointwise_conv_bn = self.decode_head_convs_0_pointwise_conv_bn(
            decode_head_convs_0_pointwise_conv_conv)
        decode_head_convs_0_pointwise_conv_conv = None
        decode_head_convs_0_pointwise_conv_activate = self.decode_head_convs_0_pointwise_conv_activate(
            decode_head_convs_0_pointwise_conv_bn)
        decode_head_convs_0_pointwise_conv_bn = None
        decode_head_convs_1_depthwise_conv_conv = self.decode_head_convs_1_depthwise_conv_conv(
            decode_head_convs_0_pointwise_conv_activate)
        decode_head_convs_0_pointwise_conv_activate = None
        decode_head_convs_1_depthwise_conv_bn = self.decode_head_convs_1_depthwise_conv_bn(
            decode_head_convs_1_depthwise_conv_conv)
        decode_head_convs_1_depthwise_conv_conv = None
        decode_head_convs_1_pointwise_conv_conv = self.decode_head_convs_1_pointwise_conv_conv(
            decode_head_convs_1_depthwise_conv_bn)
        decode_head_convs_1_depthwise_conv_bn = None
        decode_head_convs_1_pointwise_conv_bn = self.decode_head_convs_1_pointwise_conv_bn(
            decode_head_convs_1_pointwise_conv_conv)
        decode_head_convs_1_pointwise_conv_conv = None
        decode_head_convs_1_pointwise_conv_activate = self.decode_head_convs_1_pointwise_conv_activate(
            decode_head_convs_1_pointwise_conv_bn)
        decode_head_convs_1_pointwise_conv_bn = None
        decode_head_convs_2_depthwise_conv_conv = self.decode_head_convs_2_depthwise_conv_conv(
            decode_head_convs_1_pointwise_conv_activate)
        decode_head_convs_1_pointwise_conv_activate = None
        decode_head_convs_2_depthwise_conv_bn = self.decode_head_convs_2_depthwise_conv_bn(
            decode_head_convs_2_depthwise_conv_conv)
        decode_head_convs_2_depthwise_conv_conv = None
        decode_head_convs_2_pointwise_conv_conv = self.decode_head_convs_2_pointwise_conv_conv(
            decode_head_convs_2_depthwise_conv_bn)
        decode_head_convs_2_depthwise_conv_bn = None
        decode_head_convs_2_pointwise_conv_bn = self.decode_head_convs_2_pointwise_conv_bn(
            decode_head_convs_2_pointwise_conv_conv)
        decode_head_convs_2_pointwise_conv_conv = None
        decode_head_convs_2_pointwise_conv_activate = self.decode_head_convs_2_pointwise_conv_activate(
            decode_head_convs_2_pointwise_conv_bn)
        decode_head_convs_2_pointwise_conv_bn = None
        decode_head_conv_seg = self.decode_head_conv_seg(
            decode_head_convs_2_pointwise_conv_activate)
        # interpolate_26_f = torch.nn.functional.interpolate(
        #     decode_head_conv_seg, [224, 224], None, 'bilinear', False)

        # interpolate_26_f = torch.nn.functional.interpolate(
        #     decode_head_conv_seg, [224, 224], None, 'nearest')
        # shape_48_f = interpolate_26_f.shape
        # permute_0_f = torch.permute(interpolate_26_f, [0, 2, 3, 1])
        # reshape_0_f = permute_0_f.reshape(shape_48_f[0], shape_48_f[2],
        #                                   shape_48_f[3], 224, 6)
        # permute_1_f = torch.permute(reshape_0_f, [0, 4, 1, 2, 3])
        # shape_49_f = permute_1_f.shape
        # mul_44_f = shape_49_f[2].__mul__(shape_49_f[3])
        # reshape_1_f = permute_1_f.reshape(shape_49_f[0], shape_49_f[1],
        #                                   mul_44_f, shape_49_f[4])
        # fake_dequant_0 = self.fake_dequant_0(reshape_1_f)
        # return fake_dequant_0

        interpolate_26_f = self.fake_dequant_0(decode_head_conv_seg)
        return interpolate_26_f


if __name__ == "__main__":
    model = HR18s_FCN()
    model.load_state_dict(
        torch.load(
            'projects/pcd_seg/regen_hrw18_occupancy/encoderdecoder_occupancy_q.pth'
        ))

    model.eval()
    model.cpu()

    dummy_input_0 = torch.ones((2, 224, 224, 224), dtype=torch.float32)

    output = model(dummy_input_0)
    print(output)
