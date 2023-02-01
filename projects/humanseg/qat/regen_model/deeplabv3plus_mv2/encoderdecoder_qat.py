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
        self.backbone_conv1_conv = torch.nn.Conv2d(
            3,
            32,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_conv1_bn = torch.nn.BatchNorm2d(
            32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_conv1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_0 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_0 = torch.quantization.QuantStub()
        self.backbone_layer1_0_conv_0_conv = torch.nn.Conv2d(
            32,
            32,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=32,
            bias=False)
        self.backbone_layer1_0_conv_0_bn = torch.nn.BatchNorm2d(
            32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer1_0_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_1 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_1 = torch.quantization.QuantStub()
        self.backbone_layer1_0_conv_1_conv = torch.nn.Conv2d(
            32, 16, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer1_0_conv_1_bn = torch.nn.BatchNorm2d(
            16, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer2_0_conv_0_conv = torch.nn.Conv2d(
            16, 96, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer2_0_conv_0_bn = torch.nn.BatchNorm2d(
            96, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer2_0_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_2 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_2 = torch.quantization.QuantStub()
        self.backbone_layer2_0_conv_1_conv = torch.nn.Conv2d(
            96,
            96,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            groups=96,
            bias=False)
        self.backbone_layer2_0_conv_1_bn = torch.nn.BatchNorm2d(
            96, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer2_0_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_3 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_3 = torch.quantization.QuantStub()
        self.backbone_layer2_0_conv_2_conv = torch.nn.Conv2d(
            96, 24, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer2_0_conv_2_bn = torch.nn.BatchNorm2d(
            24, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer2_1_conv_0_conv = torch.nn.Conv2d(
            24, 144, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer2_1_conv_0_bn = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer2_1_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_4 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_4 = torch.quantization.QuantStub()
        self.backbone_layer2_1_conv_1_conv = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=144,
            bias=False)
        self.backbone_layer2_1_conv_1_bn = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer2_1_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_5 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_5 = torch.quantization.QuantStub()
        self.backbone_layer2_1_conv_2_conv = torch.nn.Conv2d(
            144, 24, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer2_1_conv_2_bn = torch.nn.BatchNorm2d(
            24, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer3_0_conv_0_conv = torch.nn.Conv2d(
            24, 144, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer3_0_conv_0_bn = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer3_0_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_6 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_6 = torch.quantization.QuantStub()
        self.backbone_layer3_0_conv_1_conv = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            groups=144,
            bias=False)
        self.backbone_layer3_0_conv_1_bn = torch.nn.BatchNorm2d(
            144,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer3_0_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_7 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_7 = torch.quantization.QuantStub()
        self.backbone_layer3_0_conv_2_conv = torch.nn.Conv2d(
            144, 32, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer3_0_conv_2_bn = torch.nn.BatchNorm2d(
            32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer3_1_conv_0_conv = torch.nn.Conv2d(
            32, 192, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer3_1_conv_0_bn = torch.nn.BatchNorm2d(
            192,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer3_1_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_8 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_8 = torch.quantization.QuantStub()
        self.backbone_layer3_1_conv_1_conv = torch.nn.Conv2d(
            192,
            192,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=192,
            bias=False)
        self.backbone_layer3_1_conv_1_bn = torch.nn.BatchNorm2d(
            192,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer3_1_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_9 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_9 = torch.quantization.QuantStub()
        self.backbone_layer3_1_conv_2_conv = torch.nn.Conv2d(
            192, 32, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer3_1_conv_2_bn = torch.nn.BatchNorm2d(
            32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer3_2_conv_0_conv = torch.nn.Conv2d(
            32, 192, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer3_2_conv_0_bn = torch.nn.BatchNorm2d(
            192,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer3_2_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_10 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_10 = torch.quantization.QuantStub()
        self.backbone_layer3_2_conv_1_conv = torch.nn.Conv2d(
            192,
            192,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=192,
            bias=False)
        self.backbone_layer3_2_conv_1_bn = torch.nn.BatchNorm2d(
            192,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer3_2_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_11 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_11 = torch.quantization.QuantStub()
        self.backbone_layer3_2_conv_2_conv = torch.nn.Conv2d(
            192, 32, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer3_2_conv_2_bn = torch.nn.BatchNorm2d(
            32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer4_0_conv_0_conv = torch.nn.Conv2d(
            32, 192, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer4_0_conv_0_bn = torch.nn.BatchNorm2d(
            192,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer4_0_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_12 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_12 = torch.quantization.QuantStub()
        self.backbone_layer4_0_conv_1_conv = torch.nn.Conv2d(
            192,
            192,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(2, 2),
            dilation=(2, 2),
            groups=192,
            bias=False)
        self.backbone_layer4_0_conv_1_bn = torch.nn.BatchNorm2d(
            192,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer4_0_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_13 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_13 = torch.quantization.QuantStub()
        self.backbone_layer4_0_conv_2_conv = torch.nn.Conv2d(
            192, 64, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer4_0_conv_2_bn = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer4_1_conv_0_conv = torch.nn.Conv2d(
            64, 384, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer4_1_conv_0_bn = torch.nn.BatchNorm2d(
            384,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer4_1_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_14 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_14 = torch.quantization.QuantStub()
        self.backbone_layer4_1_conv_1_conv = torch.nn.Conv2d(
            384,
            384,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=384,
            bias=False)
        self.backbone_layer4_1_conv_1_bn = torch.nn.BatchNorm2d(
            384,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer4_1_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_15 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_15 = torch.quantization.QuantStub()
        self.backbone_layer4_1_conv_2_conv = torch.nn.Conv2d(
            384, 64, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer4_1_conv_2_bn = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer4_2_conv_0_conv = torch.nn.Conv2d(
            64, 384, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer4_2_conv_0_bn = torch.nn.BatchNorm2d(
            384,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer4_2_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_16 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_16 = torch.quantization.QuantStub()
        self.backbone_layer4_2_conv_1_conv = torch.nn.Conv2d(
            384,
            384,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=384,
            bias=False)
        self.backbone_layer4_2_conv_1_bn = torch.nn.BatchNorm2d(
            384,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer4_2_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_17 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_17 = torch.quantization.QuantStub()
        self.backbone_layer4_2_conv_2_conv = torch.nn.Conv2d(
            384, 64, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer4_2_conv_2_bn = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer4_3_conv_0_conv = torch.nn.Conv2d(
            64, 384, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer4_3_conv_0_bn = torch.nn.BatchNorm2d(
            384,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer4_3_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_18 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_18 = torch.quantization.QuantStub()
        self.backbone_layer4_3_conv_1_conv = torch.nn.Conv2d(
            384,
            384,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=384,
            bias=False)
        self.backbone_layer4_3_conv_1_bn = torch.nn.BatchNorm2d(
            384,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer4_3_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_19 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_19 = torch.quantization.QuantStub()
        self.backbone_layer4_3_conv_2_conv = torch.nn.Conv2d(
            384, 64, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer4_3_conv_2_bn = torch.nn.BatchNorm2d(
            64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer5_0_conv_0_conv = torch.nn.Conv2d(
            64, 384, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer5_0_conv_0_bn = torch.nn.BatchNorm2d(
            384,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer5_0_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_20 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_20 = torch.quantization.QuantStub()
        self.backbone_layer5_0_conv_1_conv = torch.nn.Conv2d(
            384,
            384,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(2, 2),
            dilation=(2, 2),
            groups=384,
            bias=False)
        self.backbone_layer5_0_conv_1_bn = torch.nn.BatchNorm2d(
            384,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer5_0_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_21 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_21 = torch.quantization.QuantStub()
        self.backbone_layer5_0_conv_2_conv = torch.nn.Conv2d(
            384, 96, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer5_0_conv_2_bn = torch.nn.BatchNorm2d(
            96, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer5_1_conv_0_conv = torch.nn.Conv2d(
            96, 576, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer5_1_conv_0_bn = torch.nn.BatchNorm2d(
            576,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer5_1_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_22 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_22 = torch.quantization.QuantStub()
        self.backbone_layer5_1_conv_1_conv = torch.nn.Conv2d(
            576,
            576,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=576,
            bias=False)
        self.backbone_layer5_1_conv_1_bn = torch.nn.BatchNorm2d(
            576,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer5_1_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_23 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_23 = torch.quantization.QuantStub()
        self.backbone_layer5_1_conv_2_conv = torch.nn.Conv2d(
            576, 96, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer5_1_conv_2_bn = torch.nn.BatchNorm2d(
            96, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer5_2_conv_0_conv = torch.nn.Conv2d(
            96, 576, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer5_2_conv_0_bn = torch.nn.BatchNorm2d(
            576,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer5_2_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_24 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_24 = torch.quantization.QuantStub()
        self.backbone_layer5_2_conv_1_conv = torch.nn.Conv2d(
            576,
            576,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=576,
            bias=False)
        self.backbone_layer5_2_conv_1_bn = torch.nn.BatchNorm2d(
            576,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer5_2_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_25 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_25 = torch.quantization.QuantStub()
        self.backbone_layer5_2_conv_2_conv = torch.nn.Conv2d(
            576, 96, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer5_2_conv_2_bn = torch.nn.BatchNorm2d(
            96, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_layer6_0_conv_0_conv = torch.nn.Conv2d(
            96, 576, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer6_0_conv_0_bn = torch.nn.BatchNorm2d(
            576,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer6_0_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_26 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_26 = torch.quantization.QuantStub()
        self.backbone_layer6_0_conv_1_conv = torch.nn.Conv2d(
            576,
            576,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(4, 4),
            dilation=(4, 4),
            groups=576,
            bias=False)
        self.backbone_layer6_0_conv_1_bn = torch.nn.BatchNorm2d(
            576,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer6_0_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_27 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_27 = torch.quantization.QuantStub()
        self.backbone_layer6_0_conv_2_conv = torch.nn.Conv2d(
            576, 160, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer6_0_conv_2_bn = torch.nn.BatchNorm2d(
            160,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer6_1_conv_0_conv = torch.nn.Conv2d(
            160, 960, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer6_1_conv_0_bn = torch.nn.BatchNorm2d(
            960,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer6_1_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_28 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_28 = torch.quantization.QuantStub()
        self.backbone_layer6_1_conv_1_conv = torch.nn.Conv2d(
            960,
            960,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=960,
            bias=False)
        self.backbone_layer6_1_conv_1_bn = torch.nn.BatchNorm2d(
            960,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer6_1_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_29 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_29 = torch.quantization.QuantStub()
        self.backbone_layer6_1_conv_2_conv = torch.nn.Conv2d(
            960, 160, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer6_1_conv_2_bn = torch.nn.BatchNorm2d(
            160,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer6_2_conv_0_conv = torch.nn.Conv2d(
            160, 960, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer6_2_conv_0_bn = torch.nn.BatchNorm2d(
            960,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer6_2_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_30 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_30 = torch.quantization.QuantStub()
        self.backbone_layer6_2_conv_1_conv = torch.nn.Conv2d(
            960,
            960,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=960,
            bias=False)
        self.backbone_layer6_2_conv_1_bn = torch.nn.BatchNorm2d(
            960,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer6_2_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_31 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_31 = torch.quantization.QuantStub()
        self.backbone_layer6_2_conv_2_conv = torch.nn.Conv2d(
            960, 160, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer6_2_conv_2_bn = torch.nn.BatchNorm2d(
            160,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer7_0_conv_0_conv = torch.nn.Conv2d(
            160, 960, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer7_0_conv_0_bn = torch.nn.BatchNorm2d(
            960,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer7_0_conv_0_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_32 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_32 = torch.quantization.QuantStub()
        self.backbone_layer7_0_conv_1_conv = torch.nn.Conv2d(
            960,
            960,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(4, 4),
            dilation=(4, 4),
            groups=960,
            bias=False)
        self.backbone_layer7_0_conv_1_bn = torch.nn.BatchNorm2d(
            960,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.backbone_layer7_0_conv_1_activate = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_33 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_33 = torch.quantization.QuantStub()
        self.backbone_layer7_0_conv_2_conv = torch.nn.Conv2d(
            960, 320, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_layer7_0_conv_2_bn = torch.nn.BatchNorm2d(
            320,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_image_pool_0 = torch.nn.AdaptiveAvgPool2d(
            output_size=1)
        self.decode_head_image_pool_1_conv = torch.nn.Conv2d(
            320, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_image_pool_1_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_image_pool_1_activate = torch.nn.ReLU(inplace=True)
        self.decode_head_aspp_modules_0_conv = torch.nn.Conv2d(
            320, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_aspp_modules_0_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_aspp_modules_0_activate = torch.nn.ReLU(inplace=True)
        self.decode_head_aspp_modules_1_depthwise_conv_conv = torch.nn.Conv2d(
            320,
            320,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(4, 4),
            dilation=(4, 4),
            groups=320,
            bias=False)
        self.decode_head_aspp_modules_1_depthwise_conv_bn = torch.nn.BatchNorm2d(
            320,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_aspp_modules_1_depthwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_aspp_modules_1_pointwise_conv_conv = torch.nn.Conv2d(
            320, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_aspp_modules_1_pointwise_conv_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_aspp_modules_1_pointwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_aspp_modules_2_depthwise_conv_conv = torch.nn.Conv2d(
            320,
            320,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(8, 8),
            dilation=(8, 8),
            groups=320,
            bias=False)
        self.decode_head_aspp_modules_2_depthwise_conv_bn = torch.nn.BatchNorm2d(
            320,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_aspp_modules_2_depthwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_aspp_modules_2_pointwise_conv_conv = torch.nn.Conv2d(
            320, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_aspp_modules_2_pointwise_conv_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_aspp_modules_2_pointwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_bottleneck_conv = torch.nn.Conv2d(
            512,
            128,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False)
        self.decode_head_bottleneck_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_bottleneck_activate = torch.nn.ReLU(inplace=True)
        self.decode_head_c1_bottleneck_conv = torch.nn.Conv2d(
            24, 48, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_c1_bottleneck_bn = torch.nn.BatchNorm2d(
            48, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.decode_head_c1_bottleneck_activate = torch.nn.ReLU(inplace=True)
        self.decode_head_sep_bottleneck_0_depthwise_conv_conv = torch.nn.Conv2d(
            176,
            176,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=176,
            bias=False)
        self.decode_head_sep_bottleneck_0_depthwise_conv_bn = torch.nn.BatchNorm2d(
            176,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_sep_bottleneck_0_depthwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_sep_bottleneck_0_pointwise_conv_conv = torch.nn.Conv2d(
            176, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_sep_bottleneck_0_pointwise_conv_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_sep_bottleneck_0_pointwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_sep_bottleneck_1_depthwise_conv_conv = torch.nn.Conv2d(
            128,
            128,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=128,
            bias=False)
        self.decode_head_sep_bottleneck_1_depthwise_conv_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_sep_bottleneck_1_depthwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_sep_bottleneck_1_pointwise_conv_conv = torch.nn.Conv2d(
            128, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_sep_bottleneck_1_pointwise_conv_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_sep_bottleneck_1_pointwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_dropout = torch.nn.Dropout2d(p=0.1, inplace=False)
        self.decode_head_conv_seg = torch.nn.Conv2d(
            128, 2, kernel_size=(1, 1), stride=(1, 1))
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

    def forward(self, input_1_f):
        fake_quant_0 = self.fake_quant_0(input_1_f)
        backbone_conv1_conv = self.backbone_conv1_conv(fake_quant_0)
        backbone_conv1_bn = self.backbone_conv1_bn(backbone_conv1_conv)
        backbone_conv1_activate = self.backbone_conv1_activate(
            backbone_conv1_bn)
        fake_activ_dequant_0 = self.fake_activ_dequant_0(
            backbone_conv1_activate)
        fake_activ_quant_0 = self.fake_activ_quant_0(fake_activ_dequant_0)
        backbone_layer1_0_conv_0_conv = self.backbone_layer1_0_conv_0_conv(
            fake_activ_quant_0)
        backbone_layer1_0_conv_0_bn = self.backbone_layer1_0_conv_0_bn(
            backbone_layer1_0_conv_0_conv)
        backbone_layer1_0_conv_0_activate = self.backbone_layer1_0_conv_0_activate(
            backbone_layer1_0_conv_0_bn)
        fake_activ_dequant_1 = self.fake_activ_dequant_1(
            backbone_layer1_0_conv_0_activate)
        fake_activ_quant_1 = self.fake_activ_quant_1(fake_activ_dequant_1)
        backbone_layer1_0_conv_1_conv = self.backbone_layer1_0_conv_1_conv(
            fake_activ_quant_1)
        backbone_layer1_0_conv_1_bn = self.backbone_layer1_0_conv_1_bn(
            backbone_layer1_0_conv_1_conv)
        backbone_layer2_0_conv_0_conv = self.backbone_layer2_0_conv_0_conv(
            backbone_layer1_0_conv_1_bn)
        backbone_layer2_0_conv_0_bn = self.backbone_layer2_0_conv_0_bn(
            backbone_layer2_0_conv_0_conv)
        backbone_layer2_0_conv_0_activate = self.backbone_layer2_0_conv_0_activate(
            backbone_layer2_0_conv_0_bn)
        fake_activ_dequant_2 = self.fake_activ_dequant_2(
            backbone_layer2_0_conv_0_activate)
        fake_activ_quant_2 = self.fake_activ_quant_2(fake_activ_dequant_2)
        backbone_layer2_0_conv_1_conv = self.backbone_layer2_0_conv_1_conv(
            fake_activ_quant_2)
        backbone_layer2_0_conv_1_bn = self.backbone_layer2_0_conv_1_bn(
            backbone_layer2_0_conv_1_conv)
        backbone_layer2_0_conv_1_activate = self.backbone_layer2_0_conv_1_activate(
            backbone_layer2_0_conv_1_bn)
        fake_activ_dequant_3 = self.fake_activ_dequant_3(
            backbone_layer2_0_conv_1_activate)
        fake_activ_quant_3 = self.fake_activ_quant_3(fake_activ_dequant_3)
        backbone_layer2_0_conv_2_conv = self.backbone_layer2_0_conv_2_conv(
            fake_activ_quant_3)
        backbone_layer2_0_conv_2_bn = self.backbone_layer2_0_conv_2_bn(
            backbone_layer2_0_conv_2_conv)
        backbone_layer2_1_conv_0_conv = self.backbone_layer2_1_conv_0_conv(
            backbone_layer2_0_conv_2_bn)
        backbone_layer2_1_conv_0_bn = self.backbone_layer2_1_conv_0_bn(
            backbone_layer2_1_conv_0_conv)
        backbone_layer2_1_conv_0_activate = self.backbone_layer2_1_conv_0_activate(
            backbone_layer2_1_conv_0_bn)
        fake_activ_dequant_4 = self.fake_activ_dequant_4(
            backbone_layer2_1_conv_0_activate)
        fake_activ_quant_4 = self.fake_activ_quant_4(fake_activ_dequant_4)
        backbone_layer2_1_conv_1_conv = self.backbone_layer2_1_conv_1_conv(
            fake_activ_quant_4)
        backbone_layer2_1_conv_1_bn = self.backbone_layer2_1_conv_1_bn(
            backbone_layer2_1_conv_1_conv)
        backbone_layer2_1_conv_1_activate = self.backbone_layer2_1_conv_1_activate(
            backbone_layer2_1_conv_1_bn)
        fake_activ_dequant_5 = self.fake_activ_dequant_5(
            backbone_layer2_1_conv_1_activate)
        fake_activ_quant_5 = self.fake_activ_quant_5(fake_activ_dequant_5)
        backbone_layer2_1_conv_2_conv = self.backbone_layer2_1_conv_2_conv(
            fake_activ_quant_5)
        backbone_layer2_1_conv_2_bn = self.backbone_layer2_1_conv_2_bn(
            backbone_layer2_1_conv_2_conv)
        add_1_f = self.float_functional_simple_0.add(
            backbone_layer2_0_conv_2_bn, backbone_layer2_1_conv_2_bn)
        backbone_layer3_0_conv_0_conv = self.backbone_layer3_0_conv_0_conv(
            add_1_f)
        backbone_layer3_0_conv_0_bn = self.backbone_layer3_0_conv_0_bn(
            backbone_layer3_0_conv_0_conv)
        backbone_layer3_0_conv_0_activate = self.backbone_layer3_0_conv_0_activate(
            backbone_layer3_0_conv_0_bn)
        fake_activ_dequant_6 = self.fake_activ_dequant_6(
            backbone_layer3_0_conv_0_activate)
        fake_activ_quant_6 = self.fake_activ_quant_6(fake_activ_dequant_6)
        backbone_layer3_0_conv_1_conv = self.backbone_layer3_0_conv_1_conv(
            fake_activ_quant_6)
        backbone_layer3_0_conv_1_bn = self.backbone_layer3_0_conv_1_bn(
            backbone_layer3_0_conv_1_conv)
        backbone_layer3_0_conv_1_activate = self.backbone_layer3_0_conv_1_activate(
            backbone_layer3_0_conv_1_bn)
        fake_activ_dequant_7 = self.fake_activ_dequant_7(
            backbone_layer3_0_conv_1_activate)
        fake_activ_quant_7 = self.fake_activ_quant_7(fake_activ_dequant_7)
        backbone_layer3_0_conv_2_conv = self.backbone_layer3_0_conv_2_conv(
            fake_activ_quant_7)
        backbone_layer3_0_conv_2_bn = self.backbone_layer3_0_conv_2_bn(
            backbone_layer3_0_conv_2_conv)
        backbone_layer3_1_conv_0_conv = self.backbone_layer3_1_conv_0_conv(
            backbone_layer3_0_conv_2_bn)
        backbone_layer3_1_conv_0_bn = self.backbone_layer3_1_conv_0_bn(
            backbone_layer3_1_conv_0_conv)
        backbone_layer3_1_conv_0_activate = self.backbone_layer3_1_conv_0_activate(
            backbone_layer3_1_conv_0_bn)
        fake_activ_dequant_8 = self.fake_activ_dequant_8(
            backbone_layer3_1_conv_0_activate)
        fake_activ_quant_8 = self.fake_activ_quant_8(fake_activ_dequant_8)
        backbone_layer3_1_conv_1_conv = self.backbone_layer3_1_conv_1_conv(
            fake_activ_quant_8)
        backbone_layer3_1_conv_1_bn = self.backbone_layer3_1_conv_1_bn(
            backbone_layer3_1_conv_1_conv)
        backbone_layer3_1_conv_1_activate = self.backbone_layer3_1_conv_1_activate(
            backbone_layer3_1_conv_1_bn)
        fake_activ_dequant_9 = self.fake_activ_dequant_9(
            backbone_layer3_1_conv_1_activate)
        fake_activ_quant_9 = self.fake_activ_quant_9(fake_activ_dequant_9)
        backbone_layer3_1_conv_2_conv = self.backbone_layer3_1_conv_2_conv(
            fake_activ_quant_9)
        backbone_layer3_1_conv_2_bn = self.backbone_layer3_1_conv_2_bn(
            backbone_layer3_1_conv_2_conv)
        add_2_f = self.float_functional_simple_1.add(
            backbone_layer3_0_conv_2_bn, backbone_layer3_1_conv_2_bn)
        backbone_layer3_2_conv_0_conv = self.backbone_layer3_2_conv_0_conv(
            add_2_f)
        backbone_layer3_2_conv_0_bn = self.backbone_layer3_2_conv_0_bn(
            backbone_layer3_2_conv_0_conv)
        backbone_layer3_2_conv_0_activate = self.backbone_layer3_2_conv_0_activate(
            backbone_layer3_2_conv_0_bn)
        fake_activ_dequant_10 = self.fake_activ_dequant_10(
            backbone_layer3_2_conv_0_activate)
        fake_activ_quant_10 = self.fake_activ_quant_10(fake_activ_dequant_10)
        backbone_layer3_2_conv_1_conv = self.backbone_layer3_2_conv_1_conv(
            fake_activ_quant_10)
        backbone_layer3_2_conv_1_bn = self.backbone_layer3_2_conv_1_bn(
            backbone_layer3_2_conv_1_conv)
        backbone_layer3_2_conv_1_activate = self.backbone_layer3_2_conv_1_activate(
            backbone_layer3_2_conv_1_bn)
        fake_activ_dequant_11 = self.fake_activ_dequant_11(
            backbone_layer3_2_conv_1_activate)
        fake_activ_quant_11 = self.fake_activ_quant_11(fake_activ_dequant_11)
        backbone_layer3_2_conv_2_conv = self.backbone_layer3_2_conv_2_conv(
            fake_activ_quant_11)
        backbone_layer3_2_conv_2_bn = self.backbone_layer3_2_conv_2_bn(
            backbone_layer3_2_conv_2_conv)
        add_3_f = self.float_functional_simple_2.add(
            add_2_f, backbone_layer3_2_conv_2_bn)
        backbone_layer4_0_conv_0_conv = self.backbone_layer4_0_conv_0_conv(
            add_3_f)
        backbone_layer4_0_conv_0_bn = self.backbone_layer4_0_conv_0_bn(
            backbone_layer4_0_conv_0_conv)
        backbone_layer4_0_conv_0_activate = self.backbone_layer4_0_conv_0_activate(
            backbone_layer4_0_conv_0_bn)
        fake_activ_dequant_12 = self.fake_activ_dequant_12(
            backbone_layer4_0_conv_0_activate)
        fake_activ_quant_12 = self.fake_activ_quant_12(fake_activ_dequant_12)
        backbone_layer4_0_conv_1_conv = self.backbone_layer4_0_conv_1_conv(
            fake_activ_quant_12)
        backbone_layer4_0_conv_1_bn = self.backbone_layer4_0_conv_1_bn(
            backbone_layer4_0_conv_1_conv)
        backbone_layer4_0_conv_1_activate = self.backbone_layer4_0_conv_1_activate(
            backbone_layer4_0_conv_1_bn)
        fake_activ_dequant_13 = self.fake_activ_dequant_13(
            backbone_layer4_0_conv_1_activate)
        fake_activ_quant_13 = self.fake_activ_quant_13(fake_activ_dequant_13)
        backbone_layer4_0_conv_2_conv = self.backbone_layer4_0_conv_2_conv(
            fake_activ_quant_13)
        backbone_layer4_0_conv_2_bn = self.backbone_layer4_0_conv_2_bn(
            backbone_layer4_0_conv_2_conv)
        backbone_layer4_1_conv_0_conv = self.backbone_layer4_1_conv_0_conv(
            backbone_layer4_0_conv_2_bn)
        backbone_layer4_1_conv_0_bn = self.backbone_layer4_1_conv_0_bn(
            backbone_layer4_1_conv_0_conv)
        backbone_layer4_1_conv_0_activate = self.backbone_layer4_1_conv_0_activate(
            backbone_layer4_1_conv_0_bn)
        fake_activ_dequant_14 = self.fake_activ_dequant_14(
            backbone_layer4_1_conv_0_activate)
        fake_activ_quant_14 = self.fake_activ_quant_14(fake_activ_dequant_14)
        backbone_layer4_1_conv_1_conv = self.backbone_layer4_1_conv_1_conv(
            fake_activ_quant_14)
        backbone_layer4_1_conv_1_bn = self.backbone_layer4_1_conv_1_bn(
            backbone_layer4_1_conv_1_conv)
        backbone_layer4_1_conv_1_activate = self.backbone_layer4_1_conv_1_activate(
            backbone_layer4_1_conv_1_bn)
        fake_activ_dequant_15 = self.fake_activ_dequant_15(
            backbone_layer4_1_conv_1_activate)
        fake_activ_quant_15 = self.fake_activ_quant_15(fake_activ_dequant_15)
        backbone_layer4_1_conv_2_conv = self.backbone_layer4_1_conv_2_conv(
            fake_activ_quant_15)
        backbone_layer4_1_conv_2_bn = self.backbone_layer4_1_conv_2_bn(
            backbone_layer4_1_conv_2_conv)
        add_4_f = self.float_functional_simple_3.add(
            backbone_layer4_0_conv_2_bn, backbone_layer4_1_conv_2_bn)
        backbone_layer4_2_conv_0_conv = self.backbone_layer4_2_conv_0_conv(
            add_4_f)
        backbone_layer4_2_conv_0_bn = self.backbone_layer4_2_conv_0_bn(
            backbone_layer4_2_conv_0_conv)
        backbone_layer4_2_conv_0_activate = self.backbone_layer4_2_conv_0_activate(
            backbone_layer4_2_conv_0_bn)
        fake_activ_dequant_16 = self.fake_activ_dequant_16(
            backbone_layer4_2_conv_0_activate)
        fake_activ_quant_16 = self.fake_activ_quant_16(fake_activ_dequant_16)
        backbone_layer4_2_conv_1_conv = self.backbone_layer4_2_conv_1_conv(
            fake_activ_quant_16)
        backbone_layer4_2_conv_1_bn = self.backbone_layer4_2_conv_1_bn(
            backbone_layer4_2_conv_1_conv)
        backbone_layer4_2_conv_1_activate = self.backbone_layer4_2_conv_1_activate(
            backbone_layer4_2_conv_1_bn)
        fake_activ_dequant_17 = self.fake_activ_dequant_17(
            backbone_layer4_2_conv_1_activate)
        fake_activ_quant_17 = self.fake_activ_quant_17(fake_activ_dequant_17)
        backbone_layer4_2_conv_2_conv = self.backbone_layer4_2_conv_2_conv(
            fake_activ_quant_17)
        backbone_layer4_2_conv_2_bn = self.backbone_layer4_2_conv_2_bn(
            backbone_layer4_2_conv_2_conv)
        add_5_f = self.float_functional_simple_4.add(
            add_4_f, backbone_layer4_2_conv_2_bn)
        backbone_layer4_3_conv_0_conv = self.backbone_layer4_3_conv_0_conv(
            add_5_f)
        backbone_layer4_3_conv_0_bn = self.backbone_layer4_3_conv_0_bn(
            backbone_layer4_3_conv_0_conv)
        backbone_layer4_3_conv_0_activate = self.backbone_layer4_3_conv_0_activate(
            backbone_layer4_3_conv_0_bn)
        fake_activ_dequant_18 = self.fake_activ_dequant_18(
            backbone_layer4_3_conv_0_activate)
        fake_activ_quant_18 = self.fake_activ_quant_18(fake_activ_dequant_18)
        backbone_layer4_3_conv_1_conv = self.backbone_layer4_3_conv_1_conv(
            fake_activ_quant_18)
        backbone_layer4_3_conv_1_bn = self.backbone_layer4_3_conv_1_bn(
            backbone_layer4_3_conv_1_conv)
        backbone_layer4_3_conv_1_activate = self.backbone_layer4_3_conv_1_activate(
            backbone_layer4_3_conv_1_bn)
        fake_activ_dequant_19 = self.fake_activ_dequant_19(
            backbone_layer4_3_conv_1_activate)
        fake_activ_quant_19 = self.fake_activ_quant_19(fake_activ_dequant_19)
        backbone_layer4_3_conv_2_conv = self.backbone_layer4_3_conv_2_conv(
            fake_activ_quant_19)
        backbone_layer4_3_conv_2_bn = self.backbone_layer4_3_conv_2_bn(
            backbone_layer4_3_conv_2_conv)
        add_6_f = self.float_functional_simple_5.add(
            add_5_f, backbone_layer4_3_conv_2_bn)
        backbone_layer5_0_conv_0_conv = self.backbone_layer5_0_conv_0_conv(
            add_6_f)
        backbone_layer5_0_conv_0_bn = self.backbone_layer5_0_conv_0_bn(
            backbone_layer5_0_conv_0_conv)
        backbone_layer5_0_conv_0_activate = self.backbone_layer5_0_conv_0_activate(
            backbone_layer5_0_conv_0_bn)
        fake_activ_dequant_20 = self.fake_activ_dequant_20(
            backbone_layer5_0_conv_0_activate)
        fake_activ_quant_20 = self.fake_activ_quant_20(fake_activ_dequant_20)
        backbone_layer5_0_conv_1_conv = self.backbone_layer5_0_conv_1_conv(
            fake_activ_quant_20)
        backbone_layer5_0_conv_1_bn = self.backbone_layer5_0_conv_1_bn(
            backbone_layer5_0_conv_1_conv)
        backbone_layer5_0_conv_1_activate = self.backbone_layer5_0_conv_1_activate(
            backbone_layer5_0_conv_1_bn)
        fake_activ_dequant_21 = self.fake_activ_dequant_21(
            backbone_layer5_0_conv_1_activate)
        fake_activ_quant_21 = self.fake_activ_quant_21(fake_activ_dequant_21)
        backbone_layer5_0_conv_2_conv = self.backbone_layer5_0_conv_2_conv(
            fake_activ_quant_21)
        backbone_layer5_0_conv_2_bn = self.backbone_layer5_0_conv_2_bn(
            backbone_layer5_0_conv_2_conv)
        backbone_layer5_1_conv_0_conv = self.backbone_layer5_1_conv_0_conv(
            backbone_layer5_0_conv_2_bn)
        backbone_layer5_1_conv_0_bn = self.backbone_layer5_1_conv_0_bn(
            backbone_layer5_1_conv_0_conv)
        backbone_layer5_1_conv_0_activate = self.backbone_layer5_1_conv_0_activate(
            backbone_layer5_1_conv_0_bn)
        fake_activ_dequant_22 = self.fake_activ_dequant_22(
            backbone_layer5_1_conv_0_activate)
        fake_activ_quant_22 = self.fake_activ_quant_22(fake_activ_dequant_22)
        backbone_layer5_1_conv_1_conv = self.backbone_layer5_1_conv_1_conv(
            fake_activ_quant_22)
        backbone_layer5_1_conv_1_bn = self.backbone_layer5_1_conv_1_bn(
            backbone_layer5_1_conv_1_conv)
        backbone_layer5_1_conv_1_activate = self.backbone_layer5_1_conv_1_activate(
            backbone_layer5_1_conv_1_bn)
        fake_activ_dequant_23 = self.fake_activ_dequant_23(
            backbone_layer5_1_conv_1_activate)
        fake_activ_quant_23 = self.fake_activ_quant_23(fake_activ_dequant_23)
        backbone_layer5_1_conv_2_conv = self.backbone_layer5_1_conv_2_conv(
            fake_activ_quant_23)
        backbone_layer5_1_conv_2_bn = self.backbone_layer5_1_conv_2_bn(
            backbone_layer5_1_conv_2_conv)
        add_7_f = self.float_functional_simple_6.add(
            backbone_layer5_0_conv_2_bn, backbone_layer5_1_conv_2_bn)
        backbone_layer5_2_conv_0_conv = self.backbone_layer5_2_conv_0_conv(
            add_7_f)
        backbone_layer5_2_conv_0_bn = self.backbone_layer5_2_conv_0_bn(
            backbone_layer5_2_conv_0_conv)
        backbone_layer5_2_conv_0_activate = self.backbone_layer5_2_conv_0_activate(
            backbone_layer5_2_conv_0_bn)
        fake_activ_dequant_24 = self.fake_activ_dequant_24(
            backbone_layer5_2_conv_0_activate)
        fake_activ_quant_24 = self.fake_activ_quant_24(fake_activ_dequant_24)
        backbone_layer5_2_conv_1_conv = self.backbone_layer5_2_conv_1_conv(
            fake_activ_quant_24)
        backbone_layer5_2_conv_1_bn = self.backbone_layer5_2_conv_1_bn(
            backbone_layer5_2_conv_1_conv)
        backbone_layer5_2_conv_1_activate = self.backbone_layer5_2_conv_1_activate(
            backbone_layer5_2_conv_1_bn)
        fake_activ_dequant_25 = self.fake_activ_dequant_25(
            backbone_layer5_2_conv_1_activate)
        fake_activ_quant_25 = self.fake_activ_quant_25(fake_activ_dequant_25)
        backbone_layer5_2_conv_2_conv = self.backbone_layer5_2_conv_2_conv(
            fake_activ_quant_25)
        backbone_layer5_2_conv_2_bn = self.backbone_layer5_2_conv_2_bn(
            backbone_layer5_2_conv_2_conv)
        add_8_f = self.float_functional_simple_7.add(
            add_7_f, backbone_layer5_2_conv_2_bn)
        backbone_layer6_0_conv_0_conv = self.backbone_layer6_0_conv_0_conv(
            add_8_f)
        backbone_layer6_0_conv_0_bn = self.backbone_layer6_0_conv_0_bn(
            backbone_layer6_0_conv_0_conv)
        backbone_layer6_0_conv_0_activate = self.backbone_layer6_0_conv_0_activate(
            backbone_layer6_0_conv_0_bn)
        fake_activ_dequant_26 = self.fake_activ_dequant_26(
            backbone_layer6_0_conv_0_activate)
        fake_activ_quant_26 = self.fake_activ_quant_26(fake_activ_dequant_26)
        backbone_layer6_0_conv_1_conv = self.backbone_layer6_0_conv_1_conv(
            fake_activ_quant_26)
        backbone_layer6_0_conv_1_bn = self.backbone_layer6_0_conv_1_bn(
            backbone_layer6_0_conv_1_conv)
        backbone_layer6_0_conv_1_activate = self.backbone_layer6_0_conv_1_activate(
            backbone_layer6_0_conv_1_bn)
        fake_activ_dequant_27 = self.fake_activ_dequant_27(
            backbone_layer6_0_conv_1_activate)
        fake_activ_quant_27 = self.fake_activ_quant_27(fake_activ_dequant_27)
        backbone_layer6_0_conv_2_conv = self.backbone_layer6_0_conv_2_conv(
            fake_activ_quant_27)
        backbone_layer6_0_conv_2_bn = self.backbone_layer6_0_conv_2_bn(
            backbone_layer6_0_conv_2_conv)
        backbone_layer6_1_conv_0_conv = self.backbone_layer6_1_conv_0_conv(
            backbone_layer6_0_conv_2_bn)
        backbone_layer6_1_conv_0_bn = self.backbone_layer6_1_conv_0_bn(
            backbone_layer6_1_conv_0_conv)
        backbone_layer6_1_conv_0_activate = self.backbone_layer6_1_conv_0_activate(
            backbone_layer6_1_conv_0_bn)
        fake_activ_dequant_28 = self.fake_activ_dequant_28(
            backbone_layer6_1_conv_0_activate)
        fake_activ_quant_28 = self.fake_activ_quant_28(fake_activ_dequant_28)
        backbone_layer6_1_conv_1_conv = self.backbone_layer6_1_conv_1_conv(
            fake_activ_quant_28)
        backbone_layer6_1_conv_1_bn = self.backbone_layer6_1_conv_1_bn(
            backbone_layer6_1_conv_1_conv)
        backbone_layer6_1_conv_1_activate = self.backbone_layer6_1_conv_1_activate(
            backbone_layer6_1_conv_1_bn)
        fake_activ_dequant_29 = self.fake_activ_dequant_29(
            backbone_layer6_1_conv_1_activate)
        fake_activ_quant_29 = self.fake_activ_quant_29(fake_activ_dequant_29)
        backbone_layer6_1_conv_2_conv = self.backbone_layer6_1_conv_2_conv(
            fake_activ_quant_29)
        backbone_layer6_1_conv_2_bn = self.backbone_layer6_1_conv_2_bn(
            backbone_layer6_1_conv_2_conv)
        add_9_f = self.float_functional_simple_8.add(
            backbone_layer6_0_conv_2_bn, backbone_layer6_1_conv_2_bn)
        backbone_layer6_2_conv_0_conv = self.backbone_layer6_2_conv_0_conv(
            add_9_f)
        backbone_layer6_2_conv_0_bn = self.backbone_layer6_2_conv_0_bn(
            backbone_layer6_2_conv_0_conv)
        backbone_layer6_2_conv_0_activate = self.backbone_layer6_2_conv_0_activate(
            backbone_layer6_2_conv_0_bn)
        fake_activ_dequant_30 = self.fake_activ_dequant_30(
            backbone_layer6_2_conv_0_activate)
        fake_activ_quant_30 = self.fake_activ_quant_30(fake_activ_dequant_30)
        backbone_layer6_2_conv_1_conv = self.backbone_layer6_2_conv_1_conv(
            fake_activ_quant_30)
        backbone_layer6_2_conv_1_bn = self.backbone_layer6_2_conv_1_bn(
            backbone_layer6_2_conv_1_conv)
        backbone_layer6_2_conv_1_activate = self.backbone_layer6_2_conv_1_activate(
            backbone_layer6_2_conv_1_bn)
        fake_activ_dequant_31 = self.fake_activ_dequant_31(
            backbone_layer6_2_conv_1_activate)
        fake_activ_quant_31 = self.fake_activ_quant_31(fake_activ_dequant_31)
        backbone_layer6_2_conv_2_conv = self.backbone_layer6_2_conv_2_conv(
            fake_activ_quant_31)
        backbone_layer6_2_conv_2_bn = self.backbone_layer6_2_conv_2_bn(
            backbone_layer6_2_conv_2_conv)
        add_10_f = self.float_functional_simple_9.add(
            add_9_f, backbone_layer6_2_conv_2_bn)
        backbone_layer7_0_conv_0_conv = self.backbone_layer7_0_conv_0_conv(
            add_10_f)
        backbone_layer7_0_conv_0_bn = self.backbone_layer7_0_conv_0_bn(
            backbone_layer7_0_conv_0_conv)
        backbone_layer7_0_conv_0_activate = self.backbone_layer7_0_conv_0_activate(
            backbone_layer7_0_conv_0_bn)
        fake_activ_dequant_32 = self.fake_activ_dequant_32(
            backbone_layer7_0_conv_0_activate)
        fake_activ_quant_32 = self.fake_activ_quant_32(fake_activ_dequant_32)
        backbone_layer7_0_conv_1_conv = self.backbone_layer7_0_conv_1_conv(
            fake_activ_quant_32)
        backbone_layer7_0_conv_1_bn = self.backbone_layer7_0_conv_1_bn(
            backbone_layer7_0_conv_1_conv)
        backbone_layer7_0_conv_1_activate = self.backbone_layer7_0_conv_1_activate(
            backbone_layer7_0_conv_1_bn)
        fake_activ_dequant_33 = self.fake_activ_dequant_33(
            backbone_layer7_0_conv_1_activate)
        fake_activ_quant_33 = self.fake_activ_quant_33(fake_activ_dequant_33)
        backbone_layer7_0_conv_2_conv = self.backbone_layer7_0_conv_2_conv(
            fake_activ_quant_33)
        backbone_layer7_0_conv_2_bn = self.backbone_layer7_0_conv_2_bn(
            backbone_layer7_0_conv_2_conv)
        decode_head_image_pool_0 = self.decode_head_image_pool_0(
            backbone_layer7_0_conv_2_bn)
        decode_head_image_pool_1_conv = self.decode_head_image_pool_1_conv(
            decode_head_image_pool_0)
        # decode_head_image_pool_1_bn = self.decode_head_image_pool_1_bn(
        #     decode_head_image_pool_1_conv)
        decode_head_image_pool_1_activate = self.decode_head_image_pool_1_activate(
            decode_head_image_pool_1_conv)
        size_1_f = backbone_layer7_0_conv_2_bn.size()
        interpolate_1_f = torch.nn.functional.interpolate(
            decode_head_image_pool_1_activate, [size_1_f[2], size_1_f[3]],
            None, 'nearest')
        decode_head_aspp_modules_0_conv = self.decode_head_aspp_modules_0_conv(
            backbone_layer7_0_conv_2_bn)
        decode_head_aspp_modules_0_bn = self.decode_head_aspp_modules_0_bn(
            decode_head_aspp_modules_0_conv)
        decode_head_aspp_modules_0_activate = self.decode_head_aspp_modules_0_activate(
            decode_head_aspp_modules_0_bn)
        decode_head_aspp_modules_1_depthwise_conv_conv = self.decode_head_aspp_modules_1_depthwise_conv_conv(
            backbone_layer7_0_conv_2_bn)
        decode_head_aspp_modules_1_depthwise_conv_bn = self.decode_head_aspp_modules_1_depthwise_conv_bn(
            decode_head_aspp_modules_1_depthwise_conv_conv)
        decode_head_aspp_modules_1_depthwise_conv_activate = self.decode_head_aspp_modules_1_depthwise_conv_activate(
            decode_head_aspp_modules_1_depthwise_conv_bn)
        decode_head_aspp_modules_1_pointwise_conv_conv = self.decode_head_aspp_modules_1_pointwise_conv_conv(
            decode_head_aspp_modules_1_depthwise_conv_activate)
        decode_head_aspp_modules_1_pointwise_conv_bn = self.decode_head_aspp_modules_1_pointwise_conv_bn(
            decode_head_aspp_modules_1_pointwise_conv_conv)
        decode_head_aspp_modules_1_pointwise_conv_activate = self.decode_head_aspp_modules_1_pointwise_conv_activate(
            decode_head_aspp_modules_1_pointwise_conv_bn)
        decode_head_aspp_modules_2_depthwise_conv_conv = self.decode_head_aspp_modules_2_depthwise_conv_conv(
            backbone_layer7_0_conv_2_bn)
        decode_head_aspp_modules_2_depthwise_conv_bn = self.decode_head_aspp_modules_2_depthwise_conv_bn(
            decode_head_aspp_modules_2_depthwise_conv_conv)
        decode_head_aspp_modules_2_depthwise_conv_activate = self.decode_head_aspp_modules_2_depthwise_conv_activate(
            decode_head_aspp_modules_2_depthwise_conv_bn)
        decode_head_aspp_modules_2_pointwise_conv_conv = self.decode_head_aspp_modules_2_pointwise_conv_conv(
            decode_head_aspp_modules_2_depthwise_conv_activate)
        decode_head_aspp_modules_2_pointwise_conv_bn = self.decode_head_aspp_modules_2_pointwise_conv_bn(
            decode_head_aspp_modules_2_pointwise_conv_conv)
        decode_head_aspp_modules_2_pointwise_conv_activate = self.decode_head_aspp_modules_2_pointwise_conv_activate(
            decode_head_aspp_modules_2_pointwise_conv_bn)
        cat_1_f = self.float_functional_simple_10.cat([
            interpolate_1_f, decode_head_aspp_modules_0_activate,
            decode_head_aspp_modules_1_pointwise_conv_activate,
            decode_head_aspp_modules_2_pointwise_conv_activate
        ],
                                                      dim=1)
        decode_head_bottleneck_conv = self.decode_head_bottleneck_conv(cat_1_f)
        decode_head_bottleneck_bn = self.decode_head_bottleneck_bn(
            decode_head_bottleneck_conv)
        decode_head_bottleneck_activate = self.decode_head_bottleneck_activate(
            decode_head_bottleneck_bn)
        decode_head_c1_bottleneck_conv = self.decode_head_c1_bottleneck_conv(
            add_1_f)
        decode_head_c1_bottleneck_bn = self.decode_head_c1_bottleneck_bn(
            decode_head_c1_bottleneck_conv)
        decode_head_c1_bottleneck_activate = self.decode_head_c1_bottleneck_activate(
            decode_head_c1_bottleneck_bn)
        shape_1_f = decode_head_c1_bottleneck_activate.shape
        interpolate_2_f = torch.nn.functional.interpolate(
            decode_head_bottleneck_activate, [shape_1_f[2], shape_1_f[3]],
            None, 'nearest')
        cat_2_f = self.float_functional_simple_11.cat(
            [interpolate_2_f, decode_head_c1_bottleneck_activate], dim=1)
        decode_head_sep_bottleneck_0_depthwise_conv_conv = self.decode_head_sep_bottleneck_0_depthwise_conv_conv(
            cat_2_f)
        decode_head_sep_bottleneck_0_depthwise_conv_bn = self.decode_head_sep_bottleneck_0_depthwise_conv_bn(
            decode_head_sep_bottleneck_0_depthwise_conv_conv)
        decode_head_sep_bottleneck_0_depthwise_conv_activate = self.decode_head_sep_bottleneck_0_depthwise_conv_activate(
            decode_head_sep_bottleneck_0_depthwise_conv_bn)
        decode_head_sep_bottleneck_0_pointwise_conv_conv = self.decode_head_sep_bottleneck_0_pointwise_conv_conv(
            decode_head_sep_bottleneck_0_depthwise_conv_activate)
        decode_head_sep_bottleneck_0_pointwise_conv_bn = self.decode_head_sep_bottleneck_0_pointwise_conv_bn(
            decode_head_sep_bottleneck_0_pointwise_conv_conv)
        decode_head_sep_bottleneck_0_pointwise_conv_activate = self.decode_head_sep_bottleneck_0_pointwise_conv_activate(
            decode_head_sep_bottleneck_0_pointwise_conv_bn)
        decode_head_sep_bottleneck_1_depthwise_conv_conv = self.decode_head_sep_bottleneck_1_depthwise_conv_conv(
            decode_head_sep_bottleneck_0_pointwise_conv_activate)
        decode_head_sep_bottleneck_1_depthwise_conv_bn = self.decode_head_sep_bottleneck_1_depthwise_conv_bn(
            decode_head_sep_bottleneck_1_depthwise_conv_conv)
        decode_head_sep_bottleneck_1_depthwise_conv_activate = self.decode_head_sep_bottleneck_1_depthwise_conv_activate(
            decode_head_sep_bottleneck_1_depthwise_conv_bn)
        decode_head_sep_bottleneck_1_pointwise_conv_conv = self.decode_head_sep_bottleneck_1_pointwise_conv_conv(
            decode_head_sep_bottleneck_1_depthwise_conv_activate)
        decode_head_sep_bottleneck_1_pointwise_conv_bn = self.decode_head_sep_bottleneck_1_pointwise_conv_bn(
            decode_head_sep_bottleneck_1_pointwise_conv_conv)
        decode_head_sep_bottleneck_1_pointwise_conv_activate = self.decode_head_sep_bottleneck_1_pointwise_conv_activate(
            decode_head_sep_bottleneck_1_pointwise_conv_bn)
        decode_head_dropout = self.decode_head_dropout(
            decode_head_sep_bottleneck_1_pointwise_conv_activate)
        decode_head_conv_seg = self.decode_head_conv_seg(decode_head_dropout)
        # shape_2_f = fake_quant_0.shape
        # interpolate_3_f = torch.nn.functional.interpolate(
        #     decode_head_conv_seg, [shape_2_f[2], shape_2_f[3]], None,
        #     'nearest', False)
        fake_dequant_0 = self.fake_dequant_0(decode_head_conv_seg)
        return fake_dequant_0


if __name__ == "__main__":
    model = EncoderDecoder_qat()
    model.load_state_dict(
        torch.load(
            'projects/humanseg/qat/regen_model/deeplabv3plus_mv2/encoderdecoder_qat.pth'
        ))

    model.eval()
    model.cpu()

    dummy_input_0 = torch.ones((2, 3, 192, 192), dtype=torch.float32)

    output = model(dummy_input_0)
    print(output)
