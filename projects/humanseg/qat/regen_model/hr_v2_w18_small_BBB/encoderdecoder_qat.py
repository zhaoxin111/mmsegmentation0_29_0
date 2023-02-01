import torch
import torch.nn
import torch.functional
import torch.nn.functional
import torch.quantization
import torch.nn.quantized


class EncoderDecoder_qat(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.fake_quant_0 = torch.quantization.QuantStub()
        self.backbone_conv1 = torch.nn.Conv2d(
            3,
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
        self.backbone_relu_1 = torch.nn.ReLU(inplace=True)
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
        self.backbone_layer1_0_relu_1 = torch.nn.ReLU(inplace=True)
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
        self.backbone_layer1_1_relu_1 = torch.nn.ReLU(inplace=True)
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
        self.decode_head_convs_0_depthwise_conv_activate = torch.nn.ReLU(
            inplace=True)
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
        self.decode_head_convs_1_depthwise_conv_activate = torch.nn.ReLU(
            inplace=True)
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
        self.decode_head_convs_2_depthwise_conv_activate = torch.nn.ReLU(
            inplace=True)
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
        self.decode_head_dropout = torch.nn.Dropout2d(p=0.1, inplace=False)
        self.decode_head_conv_seg = torch.nn.Conv2d(
            270, 2, kernel_size=(1, 1), stride=(1, 1))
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

    def forward(self, input_1_f):
        fake_quant_0 = self.fake_quant_0(input_1_f)
        backbone_conv1 = self.backbone_conv1(fake_quant_0)
        backbone_bn1 = self.backbone_bn1(backbone_conv1)
        backbone_relu = self.backbone_relu(backbone_bn1)
        backbone_conv2 = self.backbone_conv2(backbone_relu)
        backbone_bn2 = self.backbone_bn2(backbone_conv2)
        backbone_relu_1 = self.backbone_relu_1(backbone_bn2)
        backbone_layer1_0_conv1 = self.backbone_layer1_0_conv1(backbone_relu_1)
        backbone_layer1_0_bn1 = self.backbone_layer1_0_bn1(
            backbone_layer1_0_conv1)
        backbone_layer1_0_relu = self.backbone_layer1_0_relu(
            backbone_layer1_0_bn1)
        backbone_layer1_0_conv2 = self.backbone_layer1_0_conv2(
            backbone_layer1_0_relu)
        backbone_layer1_0_bn2 = self.backbone_layer1_0_bn2(
            backbone_layer1_0_conv2)
        backbone_layer1_0_relu_1 = self.backbone_layer1_0_relu_1(
            backbone_layer1_0_bn2)
        backbone_layer1_0_conv3 = self.backbone_layer1_0_conv3(
            backbone_layer1_0_relu_1)
        backbone_layer1_0_bn3 = self.backbone_layer1_0_bn3(
            backbone_layer1_0_conv3)
        backbone_layer1_0_downsample_0 = self.backbone_layer1_0_downsample_0(
            backbone_relu_1)
        backbone_layer1_0_downsample_1 = self.backbone_layer1_0_downsample_1(
            backbone_layer1_0_downsample_0)
        add_1_f = self.float_functional_simple_0.add_relu(
            backbone_layer1_0_bn3, backbone_layer1_0_downsample_1)
        backbone_layer1_1_conv1 = self.backbone_layer1_1_conv1(add_1_f)
        backbone_layer1_1_bn1 = self.backbone_layer1_1_bn1(
            backbone_layer1_1_conv1)
        backbone_layer1_1_relu = self.backbone_layer1_1_relu(
            backbone_layer1_1_bn1)
        backbone_layer1_1_conv2 = self.backbone_layer1_1_conv2(
            backbone_layer1_1_relu)
        backbone_layer1_1_bn2 = self.backbone_layer1_1_bn2(
            backbone_layer1_1_conv2)
        backbone_layer1_1_relu_1 = self.backbone_layer1_1_relu_1(
            backbone_layer1_1_bn2)
        backbone_layer1_1_conv3 = self.backbone_layer1_1_conv3(
            backbone_layer1_1_relu_1)
        backbone_layer1_1_bn3 = self.backbone_layer1_1_bn3(
            backbone_layer1_1_conv3)
        add_2_f = self.float_functional_simple_1.add_relu(
            backbone_layer1_1_bn3, add_1_f)
        backbone_transition1_0_0 = self.backbone_transition1_0_0(add_2_f)
        backbone_transition1_0_1 = self.backbone_transition1_0_1(
            backbone_transition1_0_0)
        backbone_transition1_0_2 = self.backbone_transition1_0_2(
            backbone_transition1_0_1)
        backbone_transition1_1_0_0 = self.backbone_transition1_1_0_0(add_2_f)
        backbone_transition1_1_0_1 = self.backbone_transition1_1_0_1(
            backbone_transition1_1_0_0)
        backbone_transition1_1_0_2 = self.backbone_transition1_1_0_2(
            backbone_transition1_1_0_1)
        backbone_stage2_0_branches_0_0_conv1 = self.backbone_stage2_0_branches_0_0_conv1(
            backbone_transition1_0_2)
        backbone_stage2_0_branches_0_0_bn1 = self.backbone_stage2_0_branches_0_0_bn1(
            backbone_stage2_0_branches_0_0_conv1)
        backbone_stage2_0_branches_0_0_relu = self.backbone_stage2_0_branches_0_0_relu(
            backbone_stage2_0_branches_0_0_bn1)
        backbone_stage2_0_branches_0_0_conv2 = self.backbone_stage2_0_branches_0_0_conv2(
            backbone_stage2_0_branches_0_0_relu)
        backbone_stage2_0_branches_0_0_bn2 = self.backbone_stage2_0_branches_0_0_bn2(
            backbone_stage2_0_branches_0_0_conv2)
        add_3_f = self.float_functional_simple_2.add_relu(
            backbone_stage2_0_branches_0_0_bn2, backbone_transition1_0_2)
        backbone_stage2_0_branches_0_1_conv1 = self.backbone_stage2_0_branches_0_1_conv1(
            add_3_f)
        backbone_stage2_0_branches_0_1_bn1 = self.backbone_stage2_0_branches_0_1_bn1(
            backbone_stage2_0_branches_0_1_conv1)
        backbone_stage2_0_branches_0_1_relu = self.backbone_stage2_0_branches_0_1_relu(
            backbone_stage2_0_branches_0_1_bn1)
        backbone_stage2_0_branches_0_1_conv2 = self.backbone_stage2_0_branches_0_1_conv2(
            backbone_stage2_0_branches_0_1_relu)
        backbone_stage2_0_branches_0_1_bn2 = self.backbone_stage2_0_branches_0_1_bn2(
            backbone_stage2_0_branches_0_1_conv2)
        add_4_f = self.float_functional_simple_3.add_relu(
            backbone_stage2_0_branches_0_1_bn2, add_3_f)
        backbone_stage2_0_branches_1_0_conv1 = self.backbone_stage2_0_branches_1_0_conv1(
            backbone_transition1_1_0_2)
        backbone_stage2_0_branches_1_0_bn1 = self.backbone_stage2_0_branches_1_0_bn1(
            backbone_stage2_0_branches_1_0_conv1)
        backbone_stage2_0_branches_1_0_relu = self.backbone_stage2_0_branches_1_0_relu(
            backbone_stage2_0_branches_1_0_bn1)
        backbone_stage2_0_branches_1_0_conv2 = self.backbone_stage2_0_branches_1_0_conv2(
            backbone_stage2_0_branches_1_0_relu)
        backbone_stage2_0_branches_1_0_bn2 = self.backbone_stage2_0_branches_1_0_bn2(
            backbone_stage2_0_branches_1_0_conv2)
        add_5_f = self.float_functional_simple_4.add_relu(
            backbone_stage2_0_branches_1_0_bn2, backbone_transition1_1_0_2)
        backbone_stage2_0_branches_1_1_conv1 = self.backbone_stage2_0_branches_1_1_conv1(
            add_5_f)
        backbone_stage2_0_branches_1_1_bn1 = self.backbone_stage2_0_branches_1_1_bn1(
            backbone_stage2_0_branches_1_1_conv1)
        backbone_stage2_0_branches_1_1_relu = self.backbone_stage2_0_branches_1_1_relu(
            backbone_stage2_0_branches_1_1_bn1)
        backbone_stage2_0_branches_1_1_conv2 = self.backbone_stage2_0_branches_1_1_conv2(
            backbone_stage2_0_branches_1_1_relu)
        backbone_stage2_0_branches_1_1_bn2 = self.backbone_stage2_0_branches_1_1_bn2(
            backbone_stage2_0_branches_1_1_conv2)
        add_6_f = self.float_functional_simple_5.add_relu(
            backbone_stage2_0_branches_1_1_bn2, add_5_f)
        add_7_f = self.float_functional_simple_6.add_scalar(add_4_f, 0)
        backbone_stage2_0_fuse_layers_0_1_0 = self.backbone_stage2_0_fuse_layers_0_1_0(
            add_6_f)
        backbone_stage2_0_fuse_layers_0_1_1 = self.backbone_stage2_0_fuse_layers_0_1_1(
            backbone_stage2_0_fuse_layers_0_1_0)
        shape_1_f = backbone_stage2_0_fuse_layers_0_1_1.shape
        interpolate_1_f = torch.nn.functional.interpolate(
            backbone_stage2_0_fuse_layers_0_1_1, [48, 48], None, 'bilinear',
            True)
        shape_2_f = interpolate_1_f.shape
        eq_1_f = shape_2_f[2].__eq__(shape_2_f[2])
        eq_2_f = shape_2_f[3].__eq__(shape_2_f[3])
        add_8_f = self.float_functional_simple_9.add_relu(
            add_7_f, interpolate_1_f)
        backbone_stage2_0_fuse_layers_1_0_0_0 = self.backbone_stage2_0_fuse_layers_1_0_0_0(
            add_4_f)
        backbone_stage2_0_fuse_layers_1_0_0_1 = self.backbone_stage2_0_fuse_layers_1_0_0_1(
            backbone_stage2_0_fuse_layers_1_0_0_0)
        add_9_f = self.float_functional_simple_10.add_scalar(
            backbone_stage2_0_fuse_layers_1_0_0_1, 0)
        add_10_f = self.float_functional_simple_11.add_relu(add_9_f, add_6_f)
        backbone_transition2_2_0_0 = self.backbone_transition2_2_0_0(add_10_f)
        backbone_transition2_2_0_1 = self.backbone_transition2_2_0_1(
            backbone_transition2_2_0_0)
        backbone_transition2_2_0_2 = self.backbone_transition2_2_0_2(
            backbone_transition2_2_0_1)
        backbone_stage3_0_branches_0_0_conv1 = self.backbone_stage3_0_branches_0_0_conv1(
            add_8_f)
        backbone_stage3_0_branches_0_0_bn1 = self.backbone_stage3_0_branches_0_0_bn1(
            backbone_stage3_0_branches_0_0_conv1)
        backbone_stage3_0_branches_0_0_relu = self.backbone_stage3_0_branches_0_0_relu(
            backbone_stage3_0_branches_0_0_bn1)
        backbone_stage3_0_branches_0_0_conv2 = self.backbone_stage3_0_branches_0_0_conv2(
            backbone_stage3_0_branches_0_0_relu)
        backbone_stage3_0_branches_0_0_bn2 = self.backbone_stage3_0_branches_0_0_bn2(
            backbone_stage3_0_branches_0_0_conv2)
        add_11_f = self.float_functional_simple_12.add_relu(
            backbone_stage3_0_branches_0_0_bn2, add_8_f)
        backbone_stage3_0_branches_0_1_conv1 = self.backbone_stage3_0_branches_0_1_conv1(
            add_11_f)
        backbone_stage3_0_branches_0_1_bn1 = self.backbone_stage3_0_branches_0_1_bn1(
            backbone_stage3_0_branches_0_1_conv1)
        backbone_stage3_0_branches_0_1_relu = self.backbone_stage3_0_branches_0_1_relu(
            backbone_stage3_0_branches_0_1_bn1)
        backbone_stage3_0_branches_0_1_conv2 = self.backbone_stage3_0_branches_0_1_conv2(
            backbone_stage3_0_branches_0_1_relu)
        backbone_stage3_0_branches_0_1_bn2 = self.backbone_stage3_0_branches_0_1_bn2(
            backbone_stage3_0_branches_0_1_conv2)
        add_12_f = self.float_functional_simple_13.add_relu(
            backbone_stage3_0_branches_0_1_bn2, add_11_f)
        backbone_stage3_0_branches_1_0_conv1 = self.backbone_stage3_0_branches_1_0_conv1(
            add_10_f)
        backbone_stage3_0_branches_1_0_bn1 = self.backbone_stage3_0_branches_1_0_bn1(
            backbone_stage3_0_branches_1_0_conv1)
        backbone_stage3_0_branches_1_0_relu = self.backbone_stage3_0_branches_1_0_relu(
            backbone_stage3_0_branches_1_0_bn1)
        backbone_stage3_0_branches_1_0_conv2 = self.backbone_stage3_0_branches_1_0_conv2(
            backbone_stage3_0_branches_1_0_relu)
        backbone_stage3_0_branches_1_0_bn2 = self.backbone_stage3_0_branches_1_0_bn2(
            backbone_stage3_0_branches_1_0_conv2)
        add_13_f = self.float_functional_simple_14.add_relu(
            backbone_stage3_0_branches_1_0_bn2, add_10_f)
        backbone_stage3_0_branches_1_1_conv1 = self.backbone_stage3_0_branches_1_1_conv1(
            add_13_f)
        backbone_stage3_0_branches_1_1_bn1 = self.backbone_stage3_0_branches_1_1_bn1(
            backbone_stage3_0_branches_1_1_conv1)
        backbone_stage3_0_branches_1_1_relu = self.backbone_stage3_0_branches_1_1_relu(
            backbone_stage3_0_branches_1_1_bn1)
        backbone_stage3_0_branches_1_1_conv2 = self.backbone_stage3_0_branches_1_1_conv2(
            backbone_stage3_0_branches_1_1_relu)
        backbone_stage3_0_branches_1_1_bn2 = self.backbone_stage3_0_branches_1_1_bn2(
            backbone_stage3_0_branches_1_1_conv2)
        add_14_f = self.float_functional_simple_15.add_relu(
            backbone_stage3_0_branches_1_1_bn2, add_13_f)
        backbone_stage3_0_branches_2_0_conv1 = self.backbone_stage3_0_branches_2_0_conv1(
            backbone_transition2_2_0_2)
        backbone_stage3_0_branches_2_0_bn1 = self.backbone_stage3_0_branches_2_0_bn1(
            backbone_stage3_0_branches_2_0_conv1)
        backbone_stage3_0_branches_2_0_relu = self.backbone_stage3_0_branches_2_0_relu(
            backbone_stage3_0_branches_2_0_bn1)
        backbone_stage3_0_branches_2_0_conv2 = self.backbone_stage3_0_branches_2_0_conv2(
            backbone_stage3_0_branches_2_0_relu)
        backbone_stage3_0_branches_2_0_bn2 = self.backbone_stage3_0_branches_2_0_bn2(
            backbone_stage3_0_branches_2_0_conv2)
        add_15_f = self.float_functional_simple_16.add_relu(
            backbone_stage3_0_branches_2_0_bn2, backbone_transition2_2_0_2)
        backbone_stage3_0_branches_2_1_conv1 = self.backbone_stage3_0_branches_2_1_conv1(
            add_15_f)
        backbone_stage3_0_branches_2_1_bn1 = self.backbone_stage3_0_branches_2_1_bn1(
            backbone_stage3_0_branches_2_1_conv1)
        backbone_stage3_0_branches_2_1_relu = self.backbone_stage3_0_branches_2_1_relu(
            backbone_stage3_0_branches_2_1_bn1)
        backbone_stage3_0_branches_2_1_conv2 = self.backbone_stage3_0_branches_2_1_conv2(
            backbone_stage3_0_branches_2_1_relu)
        backbone_stage3_0_branches_2_1_bn2 = self.backbone_stage3_0_branches_2_1_bn2(
            backbone_stage3_0_branches_2_1_conv2)
        add_16_f = self.float_functional_simple_17.add_relu(
            backbone_stage3_0_branches_2_1_bn2, add_15_f)
        add_17_f = self.float_functional_simple_18.add_scalar(add_12_f, 0)
        backbone_stage3_0_fuse_layers_0_1_0 = self.backbone_stage3_0_fuse_layers_0_1_0(
            add_14_f)
        backbone_stage3_0_fuse_layers_0_1_1 = self.backbone_stage3_0_fuse_layers_0_1_1(
            backbone_stage3_0_fuse_layers_0_1_0)
        shape_3_f = backbone_stage3_0_fuse_layers_0_1_1.shape
        interpolate_2_f = torch.nn.functional.interpolate(
            backbone_stage3_0_fuse_layers_0_1_1, [48, 48], None, 'bilinear',
            True)
        shape_4_f = interpolate_2_f.shape
        eq_3_f = shape_4_f[2].__eq__(shape_4_f[2])
        eq_4_f = shape_4_f[3].__eq__(shape_4_f[3])
        add_18_f = self.float_functional_simple_21.add(add_17_f,
                                                       interpolate_2_f)
        backbone_stage3_0_fuse_layers_0_2_0 = self.backbone_stage3_0_fuse_layers_0_2_0(
            add_16_f)
        backbone_stage3_0_fuse_layers_0_2_1 = self.backbone_stage3_0_fuse_layers_0_2_1(
            backbone_stage3_0_fuse_layers_0_2_0)
        shape_5_f = backbone_stage3_0_fuse_layers_0_2_1.shape
        interpolate_3_f = torch.nn.functional.interpolate(
            backbone_stage3_0_fuse_layers_0_2_1, [48, 48], None, 'bilinear',
            True)
        shape_6_f = interpolate_3_f.shape
        eq_5_f = shape_6_f[2].__eq__(shape_6_f[2])
        eq_6_f = shape_6_f[3].__eq__(shape_6_f[3])
        add_19_f = self.float_functional_simple_24.add_relu(
            add_18_f, interpolate_3_f)
        backbone_stage3_0_fuse_layers_1_0_0_0 = self.backbone_stage3_0_fuse_layers_1_0_0_0(
            add_12_f)
        backbone_stage3_0_fuse_layers_1_0_0_1 = self.backbone_stage3_0_fuse_layers_1_0_0_1(
            backbone_stage3_0_fuse_layers_1_0_0_0)
        add_20_f = self.float_functional_simple_25.add_scalar(
            backbone_stage3_0_fuse_layers_1_0_0_1, 0)
        add_21_f = self.float_functional_simple_26.add(add_20_f, add_14_f)
        backbone_stage3_0_fuse_layers_1_2_0 = self.backbone_stage3_0_fuse_layers_1_2_0(
            add_16_f)
        backbone_stage3_0_fuse_layers_1_2_1 = self.backbone_stage3_0_fuse_layers_1_2_1(
            backbone_stage3_0_fuse_layers_1_2_0)
        shape_7_f = backbone_stage3_0_fuse_layers_1_2_1.shape
        interpolate_4_f = torch.nn.functional.interpolate(
            backbone_stage3_0_fuse_layers_1_2_1, [24, 24], None, 'bilinear',
            True)
        shape_8_f = interpolate_4_f.shape
        eq_7_f = shape_8_f[2].__eq__(shape_8_f[2])
        eq_8_f = shape_8_f[3].__eq__(shape_8_f[3])
        add_22_f = self.float_functional_simple_29.add_relu(
            add_21_f, interpolate_4_f)
        backbone_stage3_0_fuse_layers_2_0_0_0 = self.backbone_stage3_0_fuse_layers_2_0_0_0(
            add_12_f)
        backbone_stage3_0_fuse_layers_2_0_0_1 = self.backbone_stage3_0_fuse_layers_2_0_0_1(
            backbone_stage3_0_fuse_layers_2_0_0_0)
        backbone_stage3_0_fuse_layers_2_0_0_2 = self.backbone_stage3_0_fuse_layers_2_0_0_2(
            backbone_stage3_0_fuse_layers_2_0_0_1)
        backbone_stage3_0_fuse_layers_2_0_1_0 = self.backbone_stage3_0_fuse_layers_2_0_1_0(
            backbone_stage3_0_fuse_layers_2_0_0_2)
        backbone_stage3_0_fuse_layers_2_0_1_1 = self.backbone_stage3_0_fuse_layers_2_0_1_1(
            backbone_stage3_0_fuse_layers_2_0_1_0)
        add_23_f = self.float_functional_simple_30.add_scalar(
            backbone_stage3_0_fuse_layers_2_0_1_1, 0)
        backbone_stage3_0_fuse_layers_2_1_0_0 = self.backbone_stage3_0_fuse_layers_2_1_0_0(
            add_14_f)
        backbone_stage3_0_fuse_layers_2_1_0_1 = self.backbone_stage3_0_fuse_layers_2_1_0_1(
            backbone_stage3_0_fuse_layers_2_1_0_0)
        add_24_f = self.float_functional_simple_31.add(
            add_23_f, backbone_stage3_0_fuse_layers_2_1_0_1)
        add_25_f = self.float_functional_simple_32.add_relu(add_24_f, add_16_f)
        backbone_stage3_1_branches_0_0_conv1 = self.backbone_stage3_1_branches_0_0_conv1(
            add_19_f)
        backbone_stage3_1_branches_0_0_bn1 = self.backbone_stage3_1_branches_0_0_bn1(
            backbone_stage3_1_branches_0_0_conv1)
        backbone_stage3_1_branches_0_0_relu = self.backbone_stage3_1_branches_0_0_relu(
            backbone_stage3_1_branches_0_0_bn1)
        backbone_stage3_1_branches_0_0_conv2 = self.backbone_stage3_1_branches_0_0_conv2(
            backbone_stage3_1_branches_0_0_relu)
        backbone_stage3_1_branches_0_0_bn2 = self.backbone_stage3_1_branches_0_0_bn2(
            backbone_stage3_1_branches_0_0_conv2)
        add_26_f = self.float_functional_simple_33.add_relu(
            backbone_stage3_1_branches_0_0_bn2, add_19_f)
        backbone_stage3_1_branches_0_1_conv1 = self.backbone_stage3_1_branches_0_1_conv1(
            add_26_f)
        backbone_stage3_1_branches_0_1_bn1 = self.backbone_stage3_1_branches_0_1_bn1(
            backbone_stage3_1_branches_0_1_conv1)
        backbone_stage3_1_branches_0_1_relu = self.backbone_stage3_1_branches_0_1_relu(
            backbone_stage3_1_branches_0_1_bn1)
        backbone_stage3_1_branches_0_1_conv2 = self.backbone_stage3_1_branches_0_1_conv2(
            backbone_stage3_1_branches_0_1_relu)
        backbone_stage3_1_branches_0_1_bn2 = self.backbone_stage3_1_branches_0_1_bn2(
            backbone_stage3_1_branches_0_1_conv2)
        add_27_f = self.float_functional_simple_34.add_relu(
            backbone_stage3_1_branches_0_1_bn2, add_26_f)
        backbone_stage3_1_branches_1_0_conv1 = self.backbone_stage3_1_branches_1_0_conv1(
            add_22_f)
        backbone_stage3_1_branches_1_0_bn1 = self.backbone_stage3_1_branches_1_0_bn1(
            backbone_stage3_1_branches_1_0_conv1)
        backbone_stage3_1_branches_1_0_relu = self.backbone_stage3_1_branches_1_0_relu(
            backbone_stage3_1_branches_1_0_bn1)
        backbone_stage3_1_branches_1_0_conv2 = self.backbone_stage3_1_branches_1_0_conv2(
            backbone_stage3_1_branches_1_0_relu)
        backbone_stage3_1_branches_1_0_bn2 = self.backbone_stage3_1_branches_1_0_bn2(
            backbone_stage3_1_branches_1_0_conv2)
        add_28_f = self.float_functional_simple_35.add_relu(
            backbone_stage3_1_branches_1_0_bn2, add_22_f)
        backbone_stage3_1_branches_1_1_conv1 = self.backbone_stage3_1_branches_1_1_conv1(
            add_28_f)
        backbone_stage3_1_branches_1_1_bn1 = self.backbone_stage3_1_branches_1_1_bn1(
            backbone_stage3_1_branches_1_1_conv1)
        backbone_stage3_1_branches_1_1_relu = self.backbone_stage3_1_branches_1_1_relu(
            backbone_stage3_1_branches_1_1_bn1)
        backbone_stage3_1_branches_1_1_conv2 = self.backbone_stage3_1_branches_1_1_conv2(
            backbone_stage3_1_branches_1_1_relu)
        backbone_stage3_1_branches_1_1_bn2 = self.backbone_stage3_1_branches_1_1_bn2(
            backbone_stage3_1_branches_1_1_conv2)
        add_29_f = self.float_functional_simple_36.add_relu(
            backbone_stage3_1_branches_1_1_bn2, add_28_f)
        backbone_stage3_1_branches_2_0_conv1 = self.backbone_stage3_1_branches_2_0_conv1(
            add_25_f)
        backbone_stage3_1_branches_2_0_bn1 = self.backbone_stage3_1_branches_2_0_bn1(
            backbone_stage3_1_branches_2_0_conv1)
        backbone_stage3_1_branches_2_0_relu = self.backbone_stage3_1_branches_2_0_relu(
            backbone_stage3_1_branches_2_0_bn1)
        backbone_stage3_1_branches_2_0_conv2 = self.backbone_stage3_1_branches_2_0_conv2(
            backbone_stage3_1_branches_2_0_relu)
        backbone_stage3_1_branches_2_0_bn2 = self.backbone_stage3_1_branches_2_0_bn2(
            backbone_stage3_1_branches_2_0_conv2)
        add_30_f = self.float_functional_simple_37.add_relu(
            backbone_stage3_1_branches_2_0_bn2, add_25_f)
        backbone_stage3_1_branches_2_1_conv1 = self.backbone_stage3_1_branches_2_1_conv1(
            add_30_f)
        backbone_stage3_1_branches_2_1_bn1 = self.backbone_stage3_1_branches_2_1_bn1(
            backbone_stage3_1_branches_2_1_conv1)
        backbone_stage3_1_branches_2_1_relu = self.backbone_stage3_1_branches_2_1_relu(
            backbone_stage3_1_branches_2_1_bn1)
        backbone_stage3_1_branches_2_1_conv2 = self.backbone_stage3_1_branches_2_1_conv2(
            backbone_stage3_1_branches_2_1_relu)
        backbone_stage3_1_branches_2_1_bn2 = self.backbone_stage3_1_branches_2_1_bn2(
            backbone_stage3_1_branches_2_1_conv2)
        add_31_f = self.float_functional_simple_38.add_relu(
            backbone_stage3_1_branches_2_1_bn2, add_30_f)
        add_32_f = self.float_functional_simple_39.add_scalar(add_27_f, 0)
        backbone_stage3_1_fuse_layers_0_1_0 = self.backbone_stage3_1_fuse_layers_0_1_0(
            add_29_f)
        backbone_stage3_1_fuse_layers_0_1_1 = self.backbone_stage3_1_fuse_layers_0_1_1(
            backbone_stage3_1_fuse_layers_0_1_0)
        shape_9_f = backbone_stage3_1_fuse_layers_0_1_1.shape
        interpolate_5_f = torch.nn.functional.interpolate(
            backbone_stage3_1_fuse_layers_0_1_1, [48, 48], None, 'bilinear',
            True)
        shape_10_f = interpolate_5_f.shape
        eq_9_f = shape_10_f[2].__eq__(shape_10_f[2])
        eq_10_f = shape_10_f[3].__eq__(shape_10_f[3])
        add_33_f = self.float_functional_simple_42.add(add_32_f,
                                                       interpolate_5_f)
        backbone_stage3_1_fuse_layers_0_2_0 = self.backbone_stage3_1_fuse_layers_0_2_0(
            add_31_f)
        backbone_stage3_1_fuse_layers_0_2_1 = self.backbone_stage3_1_fuse_layers_0_2_1(
            backbone_stage3_1_fuse_layers_0_2_0)
        shape_11_f = backbone_stage3_1_fuse_layers_0_2_1.shape
        interpolate_6_f = torch.nn.functional.interpolate(
            backbone_stage3_1_fuse_layers_0_2_1, [48, 48], None, 'bilinear',
            True)
        shape_12_f = interpolate_6_f.shape
        eq_11_f = shape_12_f[2].__eq__(shape_12_f[2])
        eq_12_f = shape_12_f[3].__eq__(shape_12_f[3])
        add_34_f = self.float_functional_simple_45.add_relu(
            add_33_f, interpolate_6_f)
        backbone_stage3_1_fuse_layers_1_0_0_0 = self.backbone_stage3_1_fuse_layers_1_0_0_0(
            add_27_f)
        backbone_stage3_1_fuse_layers_1_0_0_1 = self.backbone_stage3_1_fuse_layers_1_0_0_1(
            backbone_stage3_1_fuse_layers_1_0_0_0)
        add_35_f = self.float_functional_simple_46.add_scalar(
            backbone_stage3_1_fuse_layers_1_0_0_1, 0)
        add_36_f = self.float_functional_simple_47.add(add_35_f, add_29_f)
        backbone_stage3_1_fuse_layers_1_2_0 = self.backbone_stage3_1_fuse_layers_1_2_0(
            add_31_f)
        backbone_stage3_1_fuse_layers_1_2_1 = self.backbone_stage3_1_fuse_layers_1_2_1(
            backbone_stage3_1_fuse_layers_1_2_0)
        shape_13_f = backbone_stage3_1_fuse_layers_1_2_1.shape
        interpolate_7_f = torch.nn.functional.interpolate(
            backbone_stage3_1_fuse_layers_1_2_1, [24, 24], None, 'bilinear',
            True)
        shape_14_f = interpolate_7_f.shape
        eq_13_f = shape_14_f[2].__eq__(shape_14_f[2])
        eq_14_f = shape_14_f[3].__eq__(shape_14_f[3])
        add_37_f = self.float_functional_simple_50.add_relu(
            add_36_f, interpolate_7_f)
        backbone_stage3_1_fuse_layers_2_0_0_0 = self.backbone_stage3_1_fuse_layers_2_0_0_0(
            add_27_f)
        backbone_stage3_1_fuse_layers_2_0_0_1 = self.backbone_stage3_1_fuse_layers_2_0_0_1(
            backbone_stage3_1_fuse_layers_2_0_0_0)
        backbone_stage3_1_fuse_layers_2_0_0_2 = self.backbone_stage3_1_fuse_layers_2_0_0_2(
            backbone_stage3_1_fuse_layers_2_0_0_1)
        backbone_stage3_1_fuse_layers_2_0_1_0 = self.backbone_stage3_1_fuse_layers_2_0_1_0(
            backbone_stage3_1_fuse_layers_2_0_0_2)
        backbone_stage3_1_fuse_layers_2_0_1_1 = self.backbone_stage3_1_fuse_layers_2_0_1_1(
            backbone_stage3_1_fuse_layers_2_0_1_0)
        add_38_f = self.float_functional_simple_51.add_scalar(
            backbone_stage3_1_fuse_layers_2_0_1_1, 0)
        backbone_stage3_1_fuse_layers_2_1_0_0 = self.backbone_stage3_1_fuse_layers_2_1_0_0(
            add_29_f)
        backbone_stage3_1_fuse_layers_2_1_0_1 = self.backbone_stage3_1_fuse_layers_2_1_0_1(
            backbone_stage3_1_fuse_layers_2_1_0_0)
        add_39_f = self.float_functional_simple_52.add(
            add_38_f, backbone_stage3_1_fuse_layers_2_1_0_1)
        add_40_f = self.float_functional_simple_53.add_relu(add_39_f, add_31_f)
        backbone_stage3_2_branches_0_0_conv1 = self.backbone_stage3_2_branches_0_0_conv1(
            add_34_f)
        backbone_stage3_2_branches_0_0_bn1 = self.backbone_stage3_2_branches_0_0_bn1(
            backbone_stage3_2_branches_0_0_conv1)
        backbone_stage3_2_branches_0_0_relu = self.backbone_stage3_2_branches_0_0_relu(
            backbone_stage3_2_branches_0_0_bn1)
        backbone_stage3_2_branches_0_0_conv2 = self.backbone_stage3_2_branches_0_0_conv2(
            backbone_stage3_2_branches_0_0_relu)
        backbone_stage3_2_branches_0_0_bn2 = self.backbone_stage3_2_branches_0_0_bn2(
            backbone_stage3_2_branches_0_0_conv2)
        add_41_f = self.float_functional_simple_54.add_relu(
            backbone_stage3_2_branches_0_0_bn2, add_34_f)
        backbone_stage3_2_branches_0_1_conv1 = self.backbone_stage3_2_branches_0_1_conv1(
            add_41_f)
        backbone_stage3_2_branches_0_1_bn1 = self.backbone_stage3_2_branches_0_1_bn1(
            backbone_stage3_2_branches_0_1_conv1)
        backbone_stage3_2_branches_0_1_relu = self.backbone_stage3_2_branches_0_1_relu(
            backbone_stage3_2_branches_0_1_bn1)
        backbone_stage3_2_branches_0_1_conv2 = self.backbone_stage3_2_branches_0_1_conv2(
            backbone_stage3_2_branches_0_1_relu)
        backbone_stage3_2_branches_0_1_bn2 = self.backbone_stage3_2_branches_0_1_bn2(
            backbone_stage3_2_branches_0_1_conv2)
        add_42_f = self.float_functional_simple_55.add_relu(
            backbone_stage3_2_branches_0_1_bn2, add_41_f)
        backbone_stage3_2_branches_1_0_conv1 = self.backbone_stage3_2_branches_1_0_conv1(
            add_37_f)
        backbone_stage3_2_branches_1_0_bn1 = self.backbone_stage3_2_branches_1_0_bn1(
            backbone_stage3_2_branches_1_0_conv1)
        backbone_stage3_2_branches_1_0_relu = self.backbone_stage3_2_branches_1_0_relu(
            backbone_stage3_2_branches_1_0_bn1)
        backbone_stage3_2_branches_1_0_conv2 = self.backbone_stage3_2_branches_1_0_conv2(
            backbone_stage3_2_branches_1_0_relu)
        backbone_stage3_2_branches_1_0_bn2 = self.backbone_stage3_2_branches_1_0_bn2(
            backbone_stage3_2_branches_1_0_conv2)
        add_43_f = self.float_functional_simple_56.add_relu(
            backbone_stage3_2_branches_1_0_bn2, add_37_f)
        backbone_stage3_2_branches_1_1_conv1 = self.backbone_stage3_2_branches_1_1_conv1(
            add_43_f)
        backbone_stage3_2_branches_1_1_bn1 = self.backbone_stage3_2_branches_1_1_bn1(
            backbone_stage3_2_branches_1_1_conv1)
        backbone_stage3_2_branches_1_1_relu = self.backbone_stage3_2_branches_1_1_relu(
            backbone_stage3_2_branches_1_1_bn1)
        backbone_stage3_2_branches_1_1_conv2 = self.backbone_stage3_2_branches_1_1_conv2(
            backbone_stage3_2_branches_1_1_relu)
        backbone_stage3_2_branches_1_1_bn2 = self.backbone_stage3_2_branches_1_1_bn2(
            backbone_stage3_2_branches_1_1_conv2)
        add_44_f = self.float_functional_simple_57.add_relu(
            backbone_stage3_2_branches_1_1_bn2, add_43_f)
        backbone_stage3_2_branches_2_0_conv1 = self.backbone_stage3_2_branches_2_0_conv1(
            add_40_f)
        backbone_stage3_2_branches_2_0_bn1 = self.backbone_stage3_2_branches_2_0_bn1(
            backbone_stage3_2_branches_2_0_conv1)
        backbone_stage3_2_branches_2_0_relu = self.backbone_stage3_2_branches_2_0_relu(
            backbone_stage3_2_branches_2_0_bn1)
        backbone_stage3_2_branches_2_0_conv2 = self.backbone_stage3_2_branches_2_0_conv2(
            backbone_stage3_2_branches_2_0_relu)
        backbone_stage3_2_branches_2_0_bn2 = self.backbone_stage3_2_branches_2_0_bn2(
            backbone_stage3_2_branches_2_0_conv2)
        add_45_f = self.float_functional_simple_58.add_relu(
            backbone_stage3_2_branches_2_0_bn2, add_40_f)
        backbone_stage3_2_branches_2_1_conv1 = self.backbone_stage3_2_branches_2_1_conv1(
            add_45_f)
        backbone_stage3_2_branches_2_1_bn1 = self.backbone_stage3_2_branches_2_1_bn1(
            backbone_stage3_2_branches_2_1_conv1)
        backbone_stage3_2_branches_2_1_relu = self.backbone_stage3_2_branches_2_1_relu(
            backbone_stage3_2_branches_2_1_bn1)
        backbone_stage3_2_branches_2_1_conv2 = self.backbone_stage3_2_branches_2_1_conv2(
            backbone_stage3_2_branches_2_1_relu)
        backbone_stage3_2_branches_2_1_bn2 = self.backbone_stage3_2_branches_2_1_bn2(
            backbone_stage3_2_branches_2_1_conv2)
        add_46_f = self.float_functional_simple_59.add_relu(
            backbone_stage3_2_branches_2_1_bn2, add_45_f)
        add_47_f = self.float_functional_simple_60.add_scalar(add_42_f, 0)
        backbone_stage3_2_fuse_layers_0_1_0 = self.backbone_stage3_2_fuse_layers_0_1_0(
            add_44_f)
        backbone_stage3_2_fuse_layers_0_1_1 = self.backbone_stage3_2_fuse_layers_0_1_1(
            backbone_stage3_2_fuse_layers_0_1_0)
        shape_15_f = backbone_stage3_2_fuse_layers_0_1_1.shape
        interpolate_8_f = torch.nn.functional.interpolate(
            backbone_stage3_2_fuse_layers_0_1_1, [48, 48], None, 'bilinear',
            True)
        shape_16_f = interpolate_8_f.shape
        eq_15_f = shape_16_f[2].__eq__(shape_16_f[2])
        eq_16_f = shape_16_f[3].__eq__(shape_16_f[3])
        add_48_f = self.float_functional_simple_63.add(add_47_f,
                                                       interpolate_8_f)
        backbone_stage3_2_fuse_layers_0_2_0 = self.backbone_stage3_2_fuse_layers_0_2_0(
            add_46_f)
        backbone_stage3_2_fuse_layers_0_2_1 = self.backbone_stage3_2_fuse_layers_0_2_1(
            backbone_stage3_2_fuse_layers_0_2_0)
        shape_17_f = backbone_stage3_2_fuse_layers_0_2_1.shape
        interpolate_9_f = torch.nn.functional.interpolate(
            backbone_stage3_2_fuse_layers_0_2_1, [48, 48], None, 'bilinear',
            True)
        shape_18_f = interpolate_9_f.shape
        eq_17_f = shape_18_f[2].__eq__(shape_18_f[2])
        eq_18_f = shape_18_f[3].__eq__(shape_18_f[3])
        add_49_f = self.float_functional_simple_66.add_relu(
            add_48_f, interpolate_9_f)
        backbone_stage3_2_fuse_layers_1_0_0_0 = self.backbone_stage3_2_fuse_layers_1_0_0_0(
            add_42_f)
        backbone_stage3_2_fuse_layers_1_0_0_1 = self.backbone_stage3_2_fuse_layers_1_0_0_1(
            backbone_stage3_2_fuse_layers_1_0_0_0)
        add_50_f = self.float_functional_simple_67.add_scalar(
            backbone_stage3_2_fuse_layers_1_0_0_1, 0)
        add_51_f = self.float_functional_simple_68.add(add_50_f, add_44_f)
        backbone_stage3_2_fuse_layers_1_2_0 = self.backbone_stage3_2_fuse_layers_1_2_0(
            add_46_f)
        backbone_stage3_2_fuse_layers_1_2_1 = self.backbone_stage3_2_fuse_layers_1_2_1(
            backbone_stage3_2_fuse_layers_1_2_0)
        shape_19_f = backbone_stage3_2_fuse_layers_1_2_1.shape
        interpolate_10_f = torch.nn.functional.interpolate(
            backbone_stage3_2_fuse_layers_1_2_1, [24, 24], None, 'bilinear',
            True)
        shape_20_f = interpolate_10_f.shape
        eq_19_f = shape_20_f[2].__eq__(shape_20_f[2])
        eq_20_f = shape_20_f[3].__eq__(shape_20_f[3])
        add_52_f = self.float_functional_simple_71.add_relu(
            add_51_f, interpolate_10_f)
        backbone_stage3_2_fuse_layers_2_0_0_0 = self.backbone_stage3_2_fuse_layers_2_0_0_0(
            add_42_f)
        backbone_stage3_2_fuse_layers_2_0_0_1 = self.backbone_stage3_2_fuse_layers_2_0_0_1(
            backbone_stage3_2_fuse_layers_2_0_0_0)
        backbone_stage3_2_fuse_layers_2_0_0_2 = self.backbone_stage3_2_fuse_layers_2_0_0_2(
            backbone_stage3_2_fuse_layers_2_0_0_1)
        backbone_stage3_2_fuse_layers_2_0_1_0 = self.backbone_stage3_2_fuse_layers_2_0_1_0(
            backbone_stage3_2_fuse_layers_2_0_0_2)
        backbone_stage3_2_fuse_layers_2_0_1_1 = self.backbone_stage3_2_fuse_layers_2_0_1_1(
            backbone_stage3_2_fuse_layers_2_0_1_0)
        add_53_f = self.float_functional_simple_72.add_scalar(
            backbone_stage3_2_fuse_layers_2_0_1_1, 0)
        backbone_stage3_2_fuse_layers_2_1_0_0 = self.backbone_stage3_2_fuse_layers_2_1_0_0(
            add_44_f)
        backbone_stage3_2_fuse_layers_2_1_0_1 = self.backbone_stage3_2_fuse_layers_2_1_0_1(
            backbone_stage3_2_fuse_layers_2_1_0_0)
        add_54_f = self.float_functional_simple_73.add(
            add_53_f, backbone_stage3_2_fuse_layers_2_1_0_1)
        add_55_f = self.float_functional_simple_74.add_relu(add_54_f, add_46_f)
        backbone_transition3_3_0_0 = self.backbone_transition3_3_0_0(add_55_f)
        backbone_transition3_3_0_1 = self.backbone_transition3_3_0_1(
            backbone_transition3_3_0_0)
        backbone_transition3_3_0_2 = self.backbone_transition3_3_0_2(
            backbone_transition3_3_0_1)
        backbone_stage4_0_branches_0_0_conv1 = self.backbone_stage4_0_branches_0_0_conv1(
            add_49_f)
        backbone_stage4_0_branches_0_0_bn1 = self.backbone_stage4_0_branches_0_0_bn1(
            backbone_stage4_0_branches_0_0_conv1)
        backbone_stage4_0_branches_0_0_relu = self.backbone_stage4_0_branches_0_0_relu(
            backbone_stage4_0_branches_0_0_bn1)
        backbone_stage4_0_branches_0_0_conv2 = self.backbone_stage4_0_branches_0_0_conv2(
            backbone_stage4_0_branches_0_0_relu)
        backbone_stage4_0_branches_0_0_bn2 = self.backbone_stage4_0_branches_0_0_bn2(
            backbone_stage4_0_branches_0_0_conv2)
        add_56_f = self.float_functional_simple_75.add_relu(
            backbone_stage4_0_branches_0_0_bn2, add_49_f)
        backbone_stage4_0_branches_0_1_conv1 = self.backbone_stage4_0_branches_0_1_conv1(
            add_56_f)
        backbone_stage4_0_branches_0_1_bn1 = self.backbone_stage4_0_branches_0_1_bn1(
            backbone_stage4_0_branches_0_1_conv1)
        backbone_stage4_0_branches_0_1_relu = self.backbone_stage4_0_branches_0_1_relu(
            backbone_stage4_0_branches_0_1_bn1)
        backbone_stage4_0_branches_0_1_conv2 = self.backbone_stage4_0_branches_0_1_conv2(
            backbone_stage4_0_branches_0_1_relu)
        backbone_stage4_0_branches_0_1_bn2 = self.backbone_stage4_0_branches_0_1_bn2(
            backbone_stage4_0_branches_0_1_conv2)
        add_57_f = self.float_functional_simple_76.add_relu(
            backbone_stage4_0_branches_0_1_bn2, add_56_f)
        backbone_stage4_0_branches_1_0_conv1 = self.backbone_stage4_0_branches_1_0_conv1(
            add_52_f)
        backbone_stage4_0_branches_1_0_bn1 = self.backbone_stage4_0_branches_1_0_bn1(
            backbone_stage4_0_branches_1_0_conv1)
        backbone_stage4_0_branches_1_0_relu = self.backbone_stage4_0_branches_1_0_relu(
            backbone_stage4_0_branches_1_0_bn1)
        backbone_stage4_0_branches_1_0_conv2 = self.backbone_stage4_0_branches_1_0_conv2(
            backbone_stage4_0_branches_1_0_relu)
        backbone_stage4_0_branches_1_0_bn2 = self.backbone_stage4_0_branches_1_0_bn2(
            backbone_stage4_0_branches_1_0_conv2)
        add_58_f = self.float_functional_simple_77.add_relu(
            backbone_stage4_0_branches_1_0_bn2, add_52_f)
        backbone_stage4_0_branches_1_1_conv1 = self.backbone_stage4_0_branches_1_1_conv1(
            add_58_f)
        backbone_stage4_0_branches_1_1_bn1 = self.backbone_stage4_0_branches_1_1_bn1(
            backbone_stage4_0_branches_1_1_conv1)
        backbone_stage4_0_branches_1_1_relu = self.backbone_stage4_0_branches_1_1_relu(
            backbone_stage4_0_branches_1_1_bn1)
        backbone_stage4_0_branches_1_1_conv2 = self.backbone_stage4_0_branches_1_1_conv2(
            backbone_stage4_0_branches_1_1_relu)
        backbone_stage4_0_branches_1_1_bn2 = self.backbone_stage4_0_branches_1_1_bn2(
            backbone_stage4_0_branches_1_1_conv2)
        add_59_f = self.float_functional_simple_78.add_relu(
            backbone_stage4_0_branches_1_1_bn2, add_58_f)
        backbone_stage4_0_branches_2_0_conv1 = self.backbone_stage4_0_branches_2_0_conv1(
            add_55_f)
        backbone_stage4_0_branches_2_0_bn1 = self.backbone_stage4_0_branches_2_0_bn1(
            backbone_stage4_0_branches_2_0_conv1)
        backbone_stage4_0_branches_2_0_relu = self.backbone_stage4_0_branches_2_0_relu(
            backbone_stage4_0_branches_2_0_bn1)
        backbone_stage4_0_branches_2_0_conv2 = self.backbone_stage4_0_branches_2_0_conv2(
            backbone_stage4_0_branches_2_0_relu)
        backbone_stage4_0_branches_2_0_bn2 = self.backbone_stage4_0_branches_2_0_bn2(
            backbone_stage4_0_branches_2_0_conv2)
        add_60_f = self.float_functional_simple_79.add_relu(
            backbone_stage4_0_branches_2_0_bn2, add_55_f)
        backbone_stage4_0_branches_2_1_conv1 = self.backbone_stage4_0_branches_2_1_conv1(
            add_60_f)
        backbone_stage4_0_branches_2_1_bn1 = self.backbone_stage4_0_branches_2_1_bn1(
            backbone_stage4_0_branches_2_1_conv1)
        backbone_stage4_0_branches_2_1_relu = self.backbone_stage4_0_branches_2_1_relu(
            backbone_stage4_0_branches_2_1_bn1)
        backbone_stage4_0_branches_2_1_conv2 = self.backbone_stage4_0_branches_2_1_conv2(
            backbone_stage4_0_branches_2_1_relu)
        backbone_stage4_0_branches_2_1_bn2 = self.backbone_stage4_0_branches_2_1_bn2(
            backbone_stage4_0_branches_2_1_conv2)
        add_61_f = self.float_functional_simple_80.add_relu(
            backbone_stage4_0_branches_2_1_bn2, add_60_f)
        backbone_stage4_0_branches_3_0_conv1 = self.backbone_stage4_0_branches_3_0_conv1(
            backbone_transition3_3_0_2)
        backbone_stage4_0_branches_3_0_bn1 = self.backbone_stage4_0_branches_3_0_bn1(
            backbone_stage4_0_branches_3_0_conv1)
        backbone_stage4_0_branches_3_0_relu = self.backbone_stage4_0_branches_3_0_relu(
            backbone_stage4_0_branches_3_0_bn1)
        backbone_stage4_0_branches_3_0_conv2 = self.backbone_stage4_0_branches_3_0_conv2(
            backbone_stage4_0_branches_3_0_relu)
        backbone_stage4_0_branches_3_0_bn2 = self.backbone_stage4_0_branches_3_0_bn2(
            backbone_stage4_0_branches_3_0_conv2)
        add_62_f = self.float_functional_simple_81.add_relu(
            backbone_stage4_0_branches_3_0_bn2, backbone_transition3_3_0_2)
        backbone_stage4_0_branches_3_1_conv1 = self.backbone_stage4_0_branches_3_1_conv1(
            add_62_f)
        backbone_stage4_0_branches_3_1_bn1 = self.backbone_stage4_0_branches_3_1_bn1(
            backbone_stage4_0_branches_3_1_conv1)
        backbone_stage4_0_branches_3_1_relu = self.backbone_stage4_0_branches_3_1_relu(
            backbone_stage4_0_branches_3_1_bn1)
        backbone_stage4_0_branches_3_1_conv2 = self.backbone_stage4_0_branches_3_1_conv2(
            backbone_stage4_0_branches_3_1_relu)
        backbone_stage4_0_branches_3_1_bn2 = self.backbone_stage4_0_branches_3_1_bn2(
            backbone_stage4_0_branches_3_1_conv2)
        add_63_f = self.float_functional_simple_82.add_relu(
            backbone_stage4_0_branches_3_1_bn2, add_62_f)
        add_64_f = self.float_functional_simple_83.add_scalar(add_57_f, 0)
        backbone_stage4_0_fuse_layers_0_1_0 = self.backbone_stage4_0_fuse_layers_0_1_0(
            add_59_f)
        backbone_stage4_0_fuse_layers_0_1_1 = self.backbone_stage4_0_fuse_layers_0_1_1(
            backbone_stage4_0_fuse_layers_0_1_0)
        shape_21_f = backbone_stage4_0_fuse_layers_0_1_1.shape
        interpolate_11_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_0_1_1, [48, 48], None, 'bilinear',
            True)
        shape_22_f = interpolate_11_f.shape
        eq_21_f = shape_22_f[2].__eq__(shape_22_f[2])
        eq_22_f = shape_22_f[3].__eq__(shape_22_f[3])
        add_65_f = self.float_functional_simple_86.add(add_64_f,
                                                       interpolate_11_f)
        backbone_stage4_0_fuse_layers_0_2_0 = self.backbone_stage4_0_fuse_layers_0_2_0(
            add_61_f)
        backbone_stage4_0_fuse_layers_0_2_1 = self.backbone_stage4_0_fuse_layers_0_2_1(
            backbone_stage4_0_fuse_layers_0_2_0)
        shape_23_f = backbone_stage4_0_fuse_layers_0_2_1.shape
        interpolate_12_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_0_2_1, [48, 48], None, 'bilinear',
            True)
        shape_24_f = interpolate_12_f.shape
        eq_23_f = shape_24_f[2].__eq__(shape_24_f[2])
        eq_24_f = shape_24_f[3].__eq__(shape_24_f[3])
        add_66_f = self.float_functional_simple_89.add(add_65_f,
                                                       interpolate_12_f)
        backbone_stage4_0_fuse_layers_0_3_0 = self.backbone_stage4_0_fuse_layers_0_3_0(
            add_63_f)
        backbone_stage4_0_fuse_layers_0_3_1 = self.backbone_stage4_0_fuse_layers_0_3_1(
            backbone_stage4_0_fuse_layers_0_3_0)
        shape_25_f = backbone_stage4_0_fuse_layers_0_3_1.shape
        interpolate_13_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_0_3_1, [48, 48], None, 'bilinear',
            True)
        shape_26_f = interpolate_13_f.shape
        eq_25_f = shape_26_f[2].__eq__(shape_26_f[2])
        eq_26_f = shape_26_f[3].__eq__(shape_26_f[3])
        add_67_f = self.float_functional_simple_92.add_relu(
            add_66_f, interpolate_13_f)
        backbone_stage4_0_fuse_layers_1_0_0_0 = self.backbone_stage4_0_fuse_layers_1_0_0_0(
            add_57_f)
        backbone_stage4_0_fuse_layers_1_0_0_1 = self.backbone_stage4_0_fuse_layers_1_0_0_1(
            backbone_stage4_0_fuse_layers_1_0_0_0)
        add_68_f = self.float_functional_simple_93.add_scalar(
            backbone_stage4_0_fuse_layers_1_0_0_1, 0)
        add_69_f = self.float_functional_simple_94.add(add_68_f, add_59_f)
        backbone_stage4_0_fuse_layers_1_2_0 = self.backbone_stage4_0_fuse_layers_1_2_0(
            add_61_f)
        backbone_stage4_0_fuse_layers_1_2_1 = self.backbone_stage4_0_fuse_layers_1_2_1(
            backbone_stage4_0_fuse_layers_1_2_0)
        shape_27_f = backbone_stage4_0_fuse_layers_1_2_1.shape
        interpolate_14_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_1_2_1, [24, 24], None, 'bilinear',
            True)
        shape_28_f = interpolate_14_f.shape
        eq_27_f = shape_28_f[2].__eq__(shape_28_f[2])
        eq_28_f = shape_28_f[3].__eq__(shape_28_f[3])
        add_70_f = self.float_functional_simple_97.add(add_69_f,
                                                       interpolate_14_f)
        backbone_stage4_0_fuse_layers_1_3_0 = self.backbone_stage4_0_fuse_layers_1_3_0(
            add_63_f)
        backbone_stage4_0_fuse_layers_1_3_1 = self.backbone_stage4_0_fuse_layers_1_3_1(
            backbone_stage4_0_fuse_layers_1_3_0)
        shape_29_f = backbone_stage4_0_fuse_layers_1_3_1.shape
        interpolate_15_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_1_3_1, [24, 24], None, 'bilinear',
            True)
        shape_30_f = interpolate_15_f.shape
        eq_29_f = shape_30_f[2].__eq__(shape_30_f[2])
        eq_30_f = shape_30_f[3].__eq__(shape_30_f[3])
        add_71_f = self.float_functional_simple_100.add_relu(
            add_70_f, interpolate_15_f)
        backbone_stage4_0_fuse_layers_2_0_0_0 = self.backbone_stage4_0_fuse_layers_2_0_0_0(
            add_57_f)
        backbone_stage4_0_fuse_layers_2_0_0_1 = self.backbone_stage4_0_fuse_layers_2_0_0_1(
            backbone_stage4_0_fuse_layers_2_0_0_0)
        backbone_stage4_0_fuse_layers_2_0_0_2 = self.backbone_stage4_0_fuse_layers_2_0_0_2(
            backbone_stage4_0_fuse_layers_2_0_0_1)
        backbone_stage4_0_fuse_layers_2_0_1_0 = self.backbone_stage4_0_fuse_layers_2_0_1_0(
            backbone_stage4_0_fuse_layers_2_0_0_2)
        backbone_stage4_0_fuse_layers_2_0_1_1 = self.backbone_stage4_0_fuse_layers_2_0_1_1(
            backbone_stage4_0_fuse_layers_2_0_1_0)
        add_72_f = self.float_functional_simple_101.add_scalar(
            backbone_stage4_0_fuse_layers_2_0_1_1, 0)
        backbone_stage4_0_fuse_layers_2_1_0_0 = self.backbone_stage4_0_fuse_layers_2_1_0_0(
            add_59_f)
        backbone_stage4_0_fuse_layers_2_1_0_1 = self.backbone_stage4_0_fuse_layers_2_1_0_1(
            backbone_stage4_0_fuse_layers_2_1_0_0)
        add_73_f = self.float_functional_simple_102.add(
            add_72_f, backbone_stage4_0_fuse_layers_2_1_0_1)
        add_74_f = self.float_functional_simple_103.add(add_73_f, add_61_f)
        backbone_stage4_0_fuse_layers_2_3_0 = self.backbone_stage4_0_fuse_layers_2_3_0(
            add_63_f)
        backbone_stage4_0_fuse_layers_2_3_1 = self.backbone_stage4_0_fuse_layers_2_3_1(
            backbone_stage4_0_fuse_layers_2_3_0)
        shape_31_f = backbone_stage4_0_fuse_layers_2_3_1.shape
        interpolate_16_f = torch.nn.functional.interpolate(
            backbone_stage4_0_fuse_layers_2_3_1, [12, 12], None, 'bilinear',
            True)
        shape_32_f = interpolate_16_f.shape
        eq_31_f = shape_32_f[2].__eq__(shape_32_f[2])
        eq_32_f = shape_32_f[3].__eq__(shape_32_f[3])
        add_75_f = self.float_functional_simple_106.add_relu(
            add_74_f, interpolate_16_f)
        backbone_stage4_0_fuse_layers_3_0_0_0 = self.backbone_stage4_0_fuse_layers_3_0_0_0(
            add_57_f)
        backbone_stage4_0_fuse_layers_3_0_0_1 = self.backbone_stage4_0_fuse_layers_3_0_0_1(
            backbone_stage4_0_fuse_layers_3_0_0_0)
        backbone_stage4_0_fuse_layers_3_0_0_2 = self.backbone_stage4_0_fuse_layers_3_0_0_2(
            backbone_stage4_0_fuse_layers_3_0_0_1)
        backbone_stage4_0_fuse_layers_3_0_1_0 = self.backbone_stage4_0_fuse_layers_3_0_1_0(
            backbone_stage4_0_fuse_layers_3_0_0_2)
        backbone_stage4_0_fuse_layers_3_0_1_1 = self.backbone_stage4_0_fuse_layers_3_0_1_1(
            backbone_stage4_0_fuse_layers_3_0_1_0)
        backbone_stage4_0_fuse_layers_3_0_1_2 = self.backbone_stage4_0_fuse_layers_3_0_1_2(
            backbone_stage4_0_fuse_layers_3_0_1_1)
        backbone_stage4_0_fuse_layers_3_0_2_0 = self.backbone_stage4_0_fuse_layers_3_0_2_0(
            backbone_stage4_0_fuse_layers_3_0_1_2)
        backbone_stage4_0_fuse_layers_3_0_2_1 = self.backbone_stage4_0_fuse_layers_3_0_2_1(
            backbone_stage4_0_fuse_layers_3_0_2_0)
        add_76_f = self.float_functional_simple_107.add_scalar(
            backbone_stage4_0_fuse_layers_3_0_2_1, 0)
        backbone_stage4_0_fuse_layers_3_1_0_0 = self.backbone_stage4_0_fuse_layers_3_1_0_0(
            add_59_f)
        backbone_stage4_0_fuse_layers_3_1_0_1 = self.backbone_stage4_0_fuse_layers_3_1_0_1(
            backbone_stage4_0_fuse_layers_3_1_0_0)
        backbone_stage4_0_fuse_layers_3_1_0_2 = self.backbone_stage4_0_fuse_layers_3_1_0_2(
            backbone_stage4_0_fuse_layers_3_1_0_1)
        backbone_stage4_0_fuse_layers_3_1_1_0 = self.backbone_stage4_0_fuse_layers_3_1_1_0(
            backbone_stage4_0_fuse_layers_3_1_0_2)
        backbone_stage4_0_fuse_layers_3_1_1_1 = self.backbone_stage4_0_fuse_layers_3_1_1_1(
            backbone_stage4_0_fuse_layers_3_1_1_0)
        add_77_f = self.float_functional_simple_108.add(
            add_76_f, backbone_stage4_0_fuse_layers_3_1_1_1)
        backbone_stage4_0_fuse_layers_3_2_0_0 = self.backbone_stage4_0_fuse_layers_3_2_0_0(
            add_61_f)
        backbone_stage4_0_fuse_layers_3_2_0_1 = self.backbone_stage4_0_fuse_layers_3_2_0_1(
            backbone_stage4_0_fuse_layers_3_2_0_0)
        add_78_f = self.float_functional_simple_109.add(
            add_77_f, backbone_stage4_0_fuse_layers_3_2_0_1)
        add_79_f = self.float_functional_simple_110.add_relu(
            add_78_f, add_63_f)
        backbone_stage4_1_branches_0_0_conv1 = self.backbone_stage4_1_branches_0_0_conv1(
            add_67_f)
        backbone_stage4_1_branches_0_0_bn1 = self.backbone_stage4_1_branches_0_0_bn1(
            backbone_stage4_1_branches_0_0_conv1)
        backbone_stage4_1_branches_0_0_relu = self.backbone_stage4_1_branches_0_0_relu(
            backbone_stage4_1_branches_0_0_bn1)
        backbone_stage4_1_branches_0_0_conv2 = self.backbone_stage4_1_branches_0_0_conv2(
            backbone_stage4_1_branches_0_0_relu)
        backbone_stage4_1_branches_0_0_bn2 = self.backbone_stage4_1_branches_0_0_bn2(
            backbone_stage4_1_branches_0_0_conv2)
        add_80_f = self.float_functional_simple_111.add_relu(
            backbone_stage4_1_branches_0_0_bn2, add_67_f)
        backbone_stage4_1_branches_0_1_conv1 = self.backbone_stage4_1_branches_0_1_conv1(
            add_80_f)
        backbone_stage4_1_branches_0_1_bn1 = self.backbone_stage4_1_branches_0_1_bn1(
            backbone_stage4_1_branches_0_1_conv1)
        backbone_stage4_1_branches_0_1_relu = self.backbone_stage4_1_branches_0_1_relu(
            backbone_stage4_1_branches_0_1_bn1)
        backbone_stage4_1_branches_0_1_conv2 = self.backbone_stage4_1_branches_0_1_conv2(
            backbone_stage4_1_branches_0_1_relu)
        backbone_stage4_1_branches_0_1_bn2 = self.backbone_stage4_1_branches_0_1_bn2(
            backbone_stage4_1_branches_0_1_conv2)
        add_81_f = self.float_functional_simple_112.add_relu(
            backbone_stage4_1_branches_0_1_bn2, add_80_f)
        backbone_stage4_1_branches_1_0_conv1 = self.backbone_stage4_1_branches_1_0_conv1(
            add_71_f)
        backbone_stage4_1_branches_1_0_bn1 = self.backbone_stage4_1_branches_1_0_bn1(
            backbone_stage4_1_branches_1_0_conv1)
        backbone_stage4_1_branches_1_0_relu = self.backbone_stage4_1_branches_1_0_relu(
            backbone_stage4_1_branches_1_0_bn1)
        backbone_stage4_1_branches_1_0_conv2 = self.backbone_stage4_1_branches_1_0_conv2(
            backbone_stage4_1_branches_1_0_relu)
        backbone_stage4_1_branches_1_0_bn2 = self.backbone_stage4_1_branches_1_0_bn2(
            backbone_stage4_1_branches_1_0_conv2)
        add_82_f = self.float_functional_simple_113.add_relu(
            backbone_stage4_1_branches_1_0_bn2, add_71_f)
        backbone_stage4_1_branches_1_1_conv1 = self.backbone_stage4_1_branches_1_1_conv1(
            add_82_f)
        backbone_stage4_1_branches_1_1_bn1 = self.backbone_stage4_1_branches_1_1_bn1(
            backbone_stage4_1_branches_1_1_conv1)
        backbone_stage4_1_branches_1_1_relu = self.backbone_stage4_1_branches_1_1_relu(
            backbone_stage4_1_branches_1_1_bn1)
        backbone_stage4_1_branches_1_1_conv2 = self.backbone_stage4_1_branches_1_1_conv2(
            backbone_stage4_1_branches_1_1_relu)
        backbone_stage4_1_branches_1_1_bn2 = self.backbone_stage4_1_branches_1_1_bn2(
            backbone_stage4_1_branches_1_1_conv2)
        add_83_f = self.float_functional_simple_114.add_relu(
            backbone_stage4_1_branches_1_1_bn2, add_82_f)
        backbone_stage4_1_branches_2_0_conv1 = self.backbone_stage4_1_branches_2_0_conv1(
            add_75_f)
        backbone_stage4_1_branches_2_0_bn1 = self.backbone_stage4_1_branches_2_0_bn1(
            backbone_stage4_1_branches_2_0_conv1)
        backbone_stage4_1_branches_2_0_relu = self.backbone_stage4_1_branches_2_0_relu(
            backbone_stage4_1_branches_2_0_bn1)
        backbone_stage4_1_branches_2_0_conv2 = self.backbone_stage4_1_branches_2_0_conv2(
            backbone_stage4_1_branches_2_0_relu)
        backbone_stage4_1_branches_2_0_bn2 = self.backbone_stage4_1_branches_2_0_bn2(
            backbone_stage4_1_branches_2_0_conv2)
        add_84_f = self.float_functional_simple_115.add_relu(
            backbone_stage4_1_branches_2_0_bn2, add_75_f)
        backbone_stage4_1_branches_2_1_conv1 = self.backbone_stage4_1_branches_2_1_conv1(
            add_84_f)
        backbone_stage4_1_branches_2_1_bn1 = self.backbone_stage4_1_branches_2_1_bn1(
            backbone_stage4_1_branches_2_1_conv1)
        backbone_stage4_1_branches_2_1_relu = self.backbone_stage4_1_branches_2_1_relu(
            backbone_stage4_1_branches_2_1_bn1)
        backbone_stage4_1_branches_2_1_conv2 = self.backbone_stage4_1_branches_2_1_conv2(
            backbone_stage4_1_branches_2_1_relu)
        backbone_stage4_1_branches_2_1_bn2 = self.backbone_stage4_1_branches_2_1_bn2(
            backbone_stage4_1_branches_2_1_conv2)
        add_85_f = self.float_functional_simple_116.add_relu(
            backbone_stage4_1_branches_2_1_bn2, add_84_f)
        backbone_stage4_1_branches_3_0_conv1 = self.backbone_stage4_1_branches_3_0_conv1(
            add_79_f)
        backbone_stage4_1_branches_3_0_bn1 = self.backbone_stage4_1_branches_3_0_bn1(
            backbone_stage4_1_branches_3_0_conv1)
        backbone_stage4_1_branches_3_0_relu = self.backbone_stage4_1_branches_3_0_relu(
            backbone_stage4_1_branches_3_0_bn1)
        backbone_stage4_1_branches_3_0_conv2 = self.backbone_stage4_1_branches_3_0_conv2(
            backbone_stage4_1_branches_3_0_relu)
        backbone_stage4_1_branches_3_0_bn2 = self.backbone_stage4_1_branches_3_0_bn2(
            backbone_stage4_1_branches_3_0_conv2)
        add_86_f = self.float_functional_simple_117.add_relu(
            backbone_stage4_1_branches_3_0_bn2, add_79_f)
        backbone_stage4_1_branches_3_1_conv1 = self.backbone_stage4_1_branches_3_1_conv1(
            add_86_f)
        backbone_stage4_1_branches_3_1_bn1 = self.backbone_stage4_1_branches_3_1_bn1(
            backbone_stage4_1_branches_3_1_conv1)
        backbone_stage4_1_branches_3_1_relu = self.backbone_stage4_1_branches_3_1_relu(
            backbone_stage4_1_branches_3_1_bn1)
        backbone_stage4_1_branches_3_1_conv2 = self.backbone_stage4_1_branches_3_1_conv2(
            backbone_stage4_1_branches_3_1_relu)
        backbone_stage4_1_branches_3_1_bn2 = self.backbone_stage4_1_branches_3_1_bn2(
            backbone_stage4_1_branches_3_1_conv2)
        add_87_f = self.float_functional_simple_118.add_relu(
            backbone_stage4_1_branches_3_1_bn2, add_86_f)
        add_88_f = self.float_functional_simple_119.add_scalar(add_81_f, 0)
        backbone_stage4_1_fuse_layers_0_1_0 = self.backbone_stage4_1_fuse_layers_0_1_0(
            add_83_f)
        backbone_stage4_1_fuse_layers_0_1_1 = self.backbone_stage4_1_fuse_layers_0_1_1(
            backbone_stage4_1_fuse_layers_0_1_0)
        shape_33_f = backbone_stage4_1_fuse_layers_0_1_1.shape
        interpolate_17_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_0_1_1, [48, 48], None, 'bilinear',
            True)
        shape_34_f = interpolate_17_f.shape
        eq_33_f = shape_34_f[2].__eq__(shape_34_f[2])
        eq_34_f = shape_34_f[3].__eq__(shape_34_f[3])
        add_89_f = self.float_functional_simple_122.add(
            add_88_f, interpolate_17_f)
        backbone_stage4_1_fuse_layers_0_2_0 = self.backbone_stage4_1_fuse_layers_0_2_0(
            add_85_f)
        backbone_stage4_1_fuse_layers_0_2_1 = self.backbone_stage4_1_fuse_layers_0_2_1(
            backbone_stage4_1_fuse_layers_0_2_0)
        shape_35_f = backbone_stage4_1_fuse_layers_0_2_1.shape
        interpolate_18_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_0_2_1, [48, 48], None, 'bilinear',
            True)
        shape_36_f = interpolate_18_f.shape
        eq_35_f = shape_36_f[2].__eq__(shape_36_f[2])
        eq_36_f = shape_36_f[3].__eq__(shape_36_f[3])
        add_90_f = self.float_functional_simple_125.add(
            add_89_f, interpolate_18_f)
        backbone_stage4_1_fuse_layers_0_3_0 = self.backbone_stage4_1_fuse_layers_0_3_0(
            add_87_f)
        backbone_stage4_1_fuse_layers_0_3_1 = self.backbone_stage4_1_fuse_layers_0_3_1(
            backbone_stage4_1_fuse_layers_0_3_0)
        shape_37_f = backbone_stage4_1_fuse_layers_0_3_1.shape
        interpolate_19_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_0_3_1, [48, 48], None, 'bilinear',
            True)
        shape_38_f = interpolate_19_f.shape
        eq_37_f = shape_38_f[2].__eq__(shape_38_f[2])
        eq_38_f = shape_38_f[3].__eq__(shape_38_f[3])
        add_91_f = self.float_functional_simple_128.add_relu(
            add_90_f, interpolate_19_f)
        backbone_stage4_1_fuse_layers_1_0_0_0 = self.backbone_stage4_1_fuse_layers_1_0_0_0(
            add_81_f)
        backbone_stage4_1_fuse_layers_1_0_0_1 = self.backbone_stage4_1_fuse_layers_1_0_0_1(
            backbone_stage4_1_fuse_layers_1_0_0_0)
        add_92_f = self.float_functional_simple_129.add_scalar(
            backbone_stage4_1_fuse_layers_1_0_0_1, 0)
        add_93_f = self.float_functional_simple_130.add(add_92_f, add_83_f)
        backbone_stage4_1_fuse_layers_1_2_0 = self.backbone_stage4_1_fuse_layers_1_2_0(
            add_85_f)
        backbone_stage4_1_fuse_layers_1_2_1 = self.backbone_stage4_1_fuse_layers_1_2_1(
            backbone_stage4_1_fuse_layers_1_2_0)
        shape_39_f = backbone_stage4_1_fuse_layers_1_2_1.shape
        interpolate_20_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_1_2_1, [24, 24], None, 'bilinear',
            True)
        shape_40_f = interpolate_20_f.shape
        eq_39_f = shape_40_f[2].__eq__(shape_40_f[2])
        eq_40_f = shape_40_f[3].__eq__(shape_40_f[3])
        add_94_f = self.float_functional_simple_133.add(
            add_93_f, interpolate_20_f)
        backbone_stage4_1_fuse_layers_1_3_0 = self.backbone_stage4_1_fuse_layers_1_3_0(
            add_87_f)
        backbone_stage4_1_fuse_layers_1_3_1 = self.backbone_stage4_1_fuse_layers_1_3_1(
            backbone_stage4_1_fuse_layers_1_3_0)
        shape_41_f = backbone_stage4_1_fuse_layers_1_3_1.shape
        interpolate_21_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_1_3_1, [24, 24], None, 'bilinear',
            True)
        shape_42_f = interpolate_21_f.shape
        eq_41_f = shape_42_f[2].__eq__(shape_42_f[2])
        eq_42_f = shape_42_f[3].__eq__(shape_42_f[3])
        add_95_f = self.float_functional_simple_136.add_relu(
            add_94_f, interpolate_21_f)
        backbone_stage4_1_fuse_layers_2_0_0_0 = self.backbone_stage4_1_fuse_layers_2_0_0_0(
            add_81_f)
        backbone_stage4_1_fuse_layers_2_0_0_1 = self.backbone_stage4_1_fuse_layers_2_0_0_1(
            backbone_stage4_1_fuse_layers_2_0_0_0)
        backbone_stage4_1_fuse_layers_2_0_0_2 = self.backbone_stage4_1_fuse_layers_2_0_0_2(
            backbone_stage4_1_fuse_layers_2_0_0_1)
        backbone_stage4_1_fuse_layers_2_0_1_0 = self.backbone_stage4_1_fuse_layers_2_0_1_0(
            backbone_stage4_1_fuse_layers_2_0_0_2)
        backbone_stage4_1_fuse_layers_2_0_1_1 = self.backbone_stage4_1_fuse_layers_2_0_1_1(
            backbone_stage4_1_fuse_layers_2_0_1_0)
        add_96_f = self.float_functional_simple_137.add_scalar(
            backbone_stage4_1_fuse_layers_2_0_1_1, 0)
        backbone_stage4_1_fuse_layers_2_1_0_0 = self.backbone_stage4_1_fuse_layers_2_1_0_0(
            add_83_f)
        backbone_stage4_1_fuse_layers_2_1_0_1 = self.backbone_stage4_1_fuse_layers_2_1_0_1(
            backbone_stage4_1_fuse_layers_2_1_0_0)
        add_97_f = self.float_functional_simple_138.add(
            add_96_f, backbone_stage4_1_fuse_layers_2_1_0_1)
        add_98_f = self.float_functional_simple_139.add(add_97_f, add_85_f)
        backbone_stage4_1_fuse_layers_2_3_0 = self.backbone_stage4_1_fuse_layers_2_3_0(
            add_87_f)
        backbone_stage4_1_fuse_layers_2_3_1 = self.backbone_stage4_1_fuse_layers_2_3_1(
            backbone_stage4_1_fuse_layers_2_3_0)
        shape_43_f = backbone_stage4_1_fuse_layers_2_3_1.shape
        interpolate_22_f = torch.nn.functional.interpolate(
            backbone_stage4_1_fuse_layers_2_3_1, [12, 12], None, 'bilinear',
            True)
        shape_44_f = interpolate_22_f.shape
        eq_43_f = shape_44_f[2].__eq__(shape_44_f[2])
        eq_44_f = shape_44_f[3].__eq__(shape_44_f[3])
        add_99_f = self.float_functional_simple_142.add_relu(
            add_98_f, interpolate_22_f)
        backbone_stage4_1_fuse_layers_3_0_0_0 = self.backbone_stage4_1_fuse_layers_3_0_0_0(
            add_81_f)
        backbone_stage4_1_fuse_layers_3_0_0_1 = self.backbone_stage4_1_fuse_layers_3_0_0_1(
            backbone_stage4_1_fuse_layers_3_0_0_0)
        backbone_stage4_1_fuse_layers_3_0_0_2 = self.backbone_stage4_1_fuse_layers_3_0_0_2(
            backbone_stage4_1_fuse_layers_3_0_0_1)
        backbone_stage4_1_fuse_layers_3_0_1_0 = self.backbone_stage4_1_fuse_layers_3_0_1_0(
            backbone_stage4_1_fuse_layers_3_0_0_2)
        backbone_stage4_1_fuse_layers_3_0_1_1 = self.backbone_stage4_1_fuse_layers_3_0_1_1(
            backbone_stage4_1_fuse_layers_3_0_1_0)
        backbone_stage4_1_fuse_layers_3_0_1_2 = self.backbone_stage4_1_fuse_layers_3_0_1_2(
            backbone_stage4_1_fuse_layers_3_0_1_1)
        backbone_stage4_1_fuse_layers_3_0_2_0 = self.backbone_stage4_1_fuse_layers_3_0_2_0(
            backbone_stage4_1_fuse_layers_3_0_1_2)
        backbone_stage4_1_fuse_layers_3_0_2_1 = self.backbone_stage4_1_fuse_layers_3_0_2_1(
            backbone_stage4_1_fuse_layers_3_0_2_0)
        add_100_f = self.float_functional_simple_143.add_scalar(
            backbone_stage4_1_fuse_layers_3_0_2_1, 0)
        backbone_stage4_1_fuse_layers_3_1_0_0 = self.backbone_stage4_1_fuse_layers_3_1_0_0(
            add_83_f)
        backbone_stage4_1_fuse_layers_3_1_0_1 = self.backbone_stage4_1_fuse_layers_3_1_0_1(
            backbone_stage4_1_fuse_layers_3_1_0_0)
        backbone_stage4_1_fuse_layers_3_1_0_2 = self.backbone_stage4_1_fuse_layers_3_1_0_2(
            backbone_stage4_1_fuse_layers_3_1_0_1)
        backbone_stage4_1_fuse_layers_3_1_1_0 = self.backbone_stage4_1_fuse_layers_3_1_1_0(
            backbone_stage4_1_fuse_layers_3_1_0_2)
        backbone_stage4_1_fuse_layers_3_1_1_1 = self.backbone_stage4_1_fuse_layers_3_1_1_1(
            backbone_stage4_1_fuse_layers_3_1_1_0)
        add_101_f = self.float_functional_simple_144.add(
            add_100_f, backbone_stage4_1_fuse_layers_3_1_1_1)
        backbone_stage4_1_fuse_layers_3_2_0_0 = self.backbone_stage4_1_fuse_layers_3_2_0_0(
            add_85_f)
        backbone_stage4_1_fuse_layers_3_2_0_1 = self.backbone_stage4_1_fuse_layers_3_2_0_1(
            backbone_stage4_1_fuse_layers_3_2_0_0)
        add_102_f = self.float_functional_simple_145.add(
            add_101_f, backbone_stage4_1_fuse_layers_3_2_0_1)
        add_103_f = self.float_functional_simple_146.add_relu(
            add_102_f, add_87_f)
        shape_45_f = add_91_f.shape
        interpolate_23_f = torch.nn.functional.interpolate(
            add_91_f, [shape_45_f[2], shape_45_f[3]], None, 'bilinear', True)
        shape_46_f = add_91_f.shape
        interpolate_24_f = torch.nn.functional.interpolate(
            add_95_f, [shape_46_f[2], shape_46_f[3]], None, 'bilinear', True)
        shape_47_f = add_91_f.shape
        interpolate_25_f = torch.nn.functional.interpolate(
            add_99_f, [shape_47_f[2], shape_47_f[3]], None, 'bilinear', True)
        shape_48_f = add_91_f.shape
        interpolate_26_f = torch.nn.functional.interpolate(
            add_103_f, [shape_48_f[2], shape_48_f[3]], None, 'bilinear', True)
        cat_1_f = self.float_functional_simple_147.cat([
            interpolate_23_f, interpolate_24_f, interpolate_25_f,
            interpolate_26_f
        ],
                                                       dim=1)
        decode_head_convs_0_depthwise_conv_conv = self.decode_head_convs_0_depthwise_conv_conv(
            cat_1_f)
        decode_head_convs_0_depthwise_conv_bn = self.decode_head_convs_0_depthwise_conv_bn(
            decode_head_convs_0_depthwise_conv_conv)
        decode_head_convs_0_depthwise_conv_activate = self.decode_head_convs_0_depthwise_conv_activate(
            decode_head_convs_0_depthwise_conv_bn)
        decode_head_convs_0_pointwise_conv_conv = self.decode_head_convs_0_pointwise_conv_conv(
            decode_head_convs_0_depthwise_conv_activate)
        decode_head_convs_0_pointwise_conv_bn = self.decode_head_convs_0_pointwise_conv_bn(
            decode_head_convs_0_pointwise_conv_conv)
        decode_head_convs_0_pointwise_conv_activate = self.decode_head_convs_0_pointwise_conv_activate(
            decode_head_convs_0_pointwise_conv_bn)
        decode_head_convs_1_depthwise_conv_conv = self.decode_head_convs_1_depthwise_conv_conv(
            decode_head_convs_0_pointwise_conv_activate)
        decode_head_convs_1_depthwise_conv_bn = self.decode_head_convs_1_depthwise_conv_bn(
            decode_head_convs_1_depthwise_conv_conv)
        decode_head_convs_1_depthwise_conv_activate = self.decode_head_convs_1_depthwise_conv_activate(
            decode_head_convs_1_depthwise_conv_bn)
        decode_head_convs_1_pointwise_conv_conv = self.decode_head_convs_1_pointwise_conv_conv(
            decode_head_convs_1_depthwise_conv_activate)
        decode_head_convs_1_pointwise_conv_bn = self.decode_head_convs_1_pointwise_conv_bn(
            decode_head_convs_1_pointwise_conv_conv)
        decode_head_convs_1_pointwise_conv_activate = self.decode_head_convs_1_pointwise_conv_activate(
            decode_head_convs_1_pointwise_conv_bn)
        decode_head_convs_2_depthwise_conv_conv = self.decode_head_convs_2_depthwise_conv_conv(
            decode_head_convs_1_pointwise_conv_activate)
        decode_head_convs_2_depthwise_conv_bn = self.decode_head_convs_2_depthwise_conv_bn(
            decode_head_convs_2_depthwise_conv_conv)
        decode_head_convs_2_depthwise_conv_activate = self.decode_head_convs_2_depthwise_conv_activate(
            decode_head_convs_2_depthwise_conv_bn)
        decode_head_convs_2_pointwise_conv_conv = self.decode_head_convs_2_pointwise_conv_conv(
            decode_head_convs_2_depthwise_conv_activate)
        decode_head_convs_2_pointwise_conv_bn = self.decode_head_convs_2_pointwise_conv_bn(
            decode_head_convs_2_pointwise_conv_conv)
        decode_head_convs_2_pointwise_conv_activate = self.decode_head_convs_2_pointwise_conv_activate(
            decode_head_convs_2_pointwise_conv_bn)
        decode_head_dropout = self.decode_head_dropout(
            decode_head_convs_2_pointwise_conv_activate)
        decode_head_conv_seg = self.decode_head_conv_seg(decode_head_dropout)
        shape_49_f = fake_quant_0.shape
        interpolate_27_f = torch.nn.functional.interpolate(
            decode_head_conv_seg, [shape_49_f[2], shape_49_f[3]], None,
            'bilinear', True)
        fake_dequant_0 = self.fake_dequant_0(interpolate_27_f)
        return fake_dequant_0


if __name__ == "__main__":
    model = EncoderDecoder_qat()
    model.load_state_dict(
        torch.load(
            'projects/humanseg/qat/regen_model/hr_v2_w18_small_BBB/encoderdecoder_qat.pth'
        ))

    model.eval()
    model.cpu()

    dummy_input_0 = torch.ones((2, 3, 192, 192), dtype=torch.float32)

    output = model(dummy_input_0)
    print(output)
