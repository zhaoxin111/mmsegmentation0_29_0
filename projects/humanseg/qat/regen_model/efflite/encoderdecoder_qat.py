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
        self.backbone_stem_0 = torch.nn.Conv2d(
            3,
            32,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            bias=False)
        self.backbone_stem_1 = torch.nn.BatchNorm2d(
            32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.backbone_stem_2 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_0 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_0 = torch.quantization.QuantStub()
        self.backbone_blocks_0_0__depthwise_conv = torch.nn.Conv2d(
            32,
            32,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=32,
            bias=False)
        self.backbone_blocks_0_0__bn1 = torch.nn.BatchNorm2d(
            32,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_0_0__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_1 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_1 = torch.quantization.QuantStub()
        self.backbone_blocks_0_0__project_conv = torch.nn.Conv2d(
            32, 16, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_0_0__bn2 = torch.nn.BatchNorm2d(
            16,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_0__expand_conv = torch.nn.Conv2d(
            16, 96, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_1_0__bn0 = torch.nn.BatchNorm2d(
            96,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_0__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_2 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_2 = torch.quantization.QuantStub()
        self.backbone_blocks_1_0__depthwise_conv = torch.nn.Conv2d(
            96,
            96,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            groups=96,
            bias=False)
        self.backbone_blocks_1_0__bn1 = torch.nn.BatchNorm2d(
            96,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_0__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_3 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_3 = torch.quantization.QuantStub()
        self.backbone_blocks_1_0__project_conv = torch.nn.Conv2d(
            96, 24, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_1_0__bn2 = torch.nn.BatchNorm2d(
            24,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_1__expand_conv = torch.nn.Conv2d(
            24, 144, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_1_1__bn0 = torch.nn.BatchNorm2d(
            144,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_1__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_4 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_4 = torch.quantization.QuantStub()
        self.backbone_blocks_1_1__depthwise_conv = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=144,
            bias=False)
        self.backbone_blocks_1_1__bn1 = torch.nn.BatchNorm2d(
            144,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_1__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_5 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_5 = torch.quantization.QuantStub()
        self.backbone_blocks_1_1__project_conv = torch.nn.Conv2d(
            144, 24, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_1_1__bn2 = torch.nn.BatchNorm2d(
            24,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_1_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_1_2__expand_conv = torch.nn.Conv2d(
            24, 144, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_1_2__bn0 = torch.nn.BatchNorm2d(
            144,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_2__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_6 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_6 = torch.quantization.QuantStub()
        self.backbone_blocks_1_2__depthwise_conv = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=144,
            bias=False)
        self.backbone_blocks_1_2__bn1 = torch.nn.BatchNorm2d(
            144,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_2__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_7 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_7 = torch.quantization.QuantStub()
        self.backbone_blocks_1_2__project_conv = torch.nn.Conv2d(
            144, 24, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_1_2__bn2 = torch.nn.BatchNorm2d(
            24,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_1_2_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_2_0__expand_conv = torch.nn.Conv2d(
            24, 144, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_2_0__bn0 = torch.nn.BatchNorm2d(
            144,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_2_0__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_8 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_8 = torch.quantization.QuantStub()
        self.backbone_blocks_2_0__depthwise_conv = torch.nn.Conv2d(
            144,
            144,
            kernel_size=(5, 5),
            stride=(2, 2),
            padding=(2, 2),
            groups=144,
            bias=False)
        self.backbone_blocks_2_0__bn1 = torch.nn.BatchNorm2d(
            144,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_2_0__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_9 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_9 = torch.quantization.QuantStub()
        self.backbone_blocks_2_0__project_conv = torch.nn.Conv2d(
            144, 40, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_2_0__bn2 = torch.nn.BatchNorm2d(
            40,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_2_1__expand_conv = torch.nn.Conv2d(
            40, 240, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_2_1__bn0 = torch.nn.BatchNorm2d(
            240,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_2_1__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_10 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_10 = torch.quantization.QuantStub()
        self.backbone_blocks_2_1__depthwise_conv = torch.nn.Conv2d(
            240,
            240,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=240,
            bias=False)
        self.backbone_blocks_2_1__bn1 = torch.nn.BatchNorm2d(
            240,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_2_1__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_11 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_11 = torch.quantization.QuantStub()
        self.backbone_blocks_2_1__project_conv = torch.nn.Conv2d(
            240, 40, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_2_1__bn2 = torch.nn.BatchNorm2d(
            40,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_2_1_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_2_2__expand_conv = torch.nn.Conv2d(
            40, 240, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_2_2__bn0 = torch.nn.BatchNorm2d(
            240,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_2_2__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_12 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_12 = torch.quantization.QuantStub()
        self.backbone_blocks_2_2__depthwise_conv = torch.nn.Conv2d(
            240,
            240,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=240,
            bias=False)
        self.backbone_blocks_2_2__bn1 = torch.nn.BatchNorm2d(
            240,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_2_2__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_13 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_13 = torch.quantization.QuantStub()
        self.backbone_blocks_2_2__project_conv = torch.nn.Conv2d(
            240, 40, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_2_2__bn2 = torch.nn.BatchNorm2d(
            40,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_2_2_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_3_0__expand_conv = torch.nn.Conv2d(
            40, 240, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_3_0__bn0 = torch.nn.BatchNorm2d(
            240,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_0__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_14 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_14 = torch.quantization.QuantStub()
        self.backbone_blocks_3_0__depthwise_conv = torch.nn.Conv2d(
            240,
            240,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            groups=240,
            bias=False)
        self.backbone_blocks_3_0__bn1 = torch.nn.BatchNorm2d(
            240,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_0__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_15 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_15 = torch.quantization.QuantStub()
        self.backbone_blocks_3_0__project_conv = torch.nn.Conv2d(
            240, 80, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_3_0__bn2 = torch.nn.BatchNorm2d(
            80,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_1__expand_conv = torch.nn.Conv2d(
            80, 480, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_3_1__bn0 = torch.nn.BatchNorm2d(
            480,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_1__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_16 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_16 = torch.quantization.QuantStub()
        self.backbone_blocks_3_1__depthwise_conv = torch.nn.Conv2d(
            480,
            480,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=480,
            bias=False)
        self.backbone_blocks_3_1__bn1 = torch.nn.BatchNorm2d(
            480,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_1__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_17 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_17 = torch.quantization.QuantStub()
        self.backbone_blocks_3_1__project_conv = torch.nn.Conv2d(
            480, 80, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_3_1__bn2 = torch.nn.BatchNorm2d(
            80,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_1_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_3_2__expand_conv = torch.nn.Conv2d(
            80, 480, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_3_2__bn0 = torch.nn.BatchNorm2d(
            480,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_2__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_18 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_18 = torch.quantization.QuantStub()
        self.backbone_blocks_3_2__depthwise_conv = torch.nn.Conv2d(
            480,
            480,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=480,
            bias=False)
        self.backbone_blocks_3_2__bn1 = torch.nn.BatchNorm2d(
            480,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_2__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_19 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_19 = torch.quantization.QuantStub()
        self.backbone_blocks_3_2__project_conv = torch.nn.Conv2d(
            480, 80, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_3_2__bn2 = torch.nn.BatchNorm2d(
            80,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_2_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_3_3__expand_conv = torch.nn.Conv2d(
            80, 480, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_3_3__bn0 = torch.nn.BatchNorm2d(
            480,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_3__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_20 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_20 = torch.quantization.QuantStub()
        self.backbone_blocks_3_3__depthwise_conv = torch.nn.Conv2d(
            480,
            480,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=480,
            bias=False)
        self.backbone_blocks_3_3__bn1 = torch.nn.BatchNorm2d(
            480,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_3__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_21 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_21 = torch.quantization.QuantStub()
        self.backbone_blocks_3_3__project_conv = torch.nn.Conv2d(
            480, 80, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_3_3__bn2 = torch.nn.BatchNorm2d(
            80,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_3_3_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_4_0__expand_conv = torch.nn.Conv2d(
            80, 480, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_4_0__bn0 = torch.nn.BatchNorm2d(
            480,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_0__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_22 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_22 = torch.quantization.QuantStub()
        self.backbone_blocks_4_0__depthwise_conv = torch.nn.Conv2d(
            480,
            480,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=480,
            bias=False)
        self.backbone_blocks_4_0__bn1 = torch.nn.BatchNorm2d(
            480,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_0__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_23 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_23 = torch.quantization.QuantStub()
        self.backbone_blocks_4_0__project_conv = torch.nn.Conv2d(
            480, 112, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_4_0__bn2 = torch.nn.BatchNorm2d(
            112,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_1__expand_conv = torch.nn.Conv2d(
            112, 672, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_4_1__bn0 = torch.nn.BatchNorm2d(
            672,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_1__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_24 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_24 = torch.quantization.QuantStub()
        self.backbone_blocks_4_1__depthwise_conv = torch.nn.Conv2d(
            672,
            672,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=672,
            bias=False)
        self.backbone_blocks_4_1__bn1 = torch.nn.BatchNorm2d(
            672,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_1__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_25 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_25 = torch.quantization.QuantStub()
        self.backbone_blocks_4_1__project_conv = torch.nn.Conv2d(
            672, 112, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_4_1__bn2 = torch.nn.BatchNorm2d(
            112,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_1_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_4_2__expand_conv = torch.nn.Conv2d(
            112, 672, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_4_2__bn0 = torch.nn.BatchNorm2d(
            672,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_2__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_26 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_26 = torch.quantization.QuantStub()
        self.backbone_blocks_4_2__depthwise_conv = torch.nn.Conv2d(
            672,
            672,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=672,
            bias=False)
        self.backbone_blocks_4_2__bn1 = torch.nn.BatchNorm2d(
            672,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_2__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_27 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_27 = torch.quantization.QuantStub()
        self.backbone_blocks_4_2__project_conv = torch.nn.Conv2d(
            672, 112, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_4_2__bn2 = torch.nn.BatchNorm2d(
            112,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_2_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_4_3__expand_conv = torch.nn.Conv2d(
            112, 672, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_4_3__bn0 = torch.nn.BatchNorm2d(
            672,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_3__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_28 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_28 = torch.quantization.QuantStub()
        self.backbone_blocks_4_3__depthwise_conv = torch.nn.Conv2d(
            672,
            672,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=672,
            bias=False)
        self.backbone_blocks_4_3__bn1 = torch.nn.BatchNorm2d(
            672,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_3__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_29 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_29 = torch.quantization.QuantStub()
        self.backbone_blocks_4_3__project_conv = torch.nn.Conv2d(
            672, 112, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_4_3__bn2 = torch.nn.BatchNorm2d(
            112,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_4_3_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_5_0__expand_conv = torch.nn.Conv2d(
            112, 672, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_0__bn0 = torch.nn.BatchNorm2d(
            672,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_0__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_30 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_30 = torch.quantization.QuantStub()
        self.backbone_blocks_5_0__depthwise_conv = torch.nn.Conv2d(
            672,
            672,
            kernel_size=(5, 5),
            stride=(2, 2),
            padding=(2, 2),
            groups=672,
            bias=False)
        self.backbone_blocks_5_0__bn1 = torch.nn.BatchNorm2d(
            672,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_0__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_31 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_31 = torch.quantization.QuantStub()
        self.backbone_blocks_5_0__project_conv = torch.nn.Conv2d(
            672, 192, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_0__bn2 = torch.nn.BatchNorm2d(
            192,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_1__expand_conv = torch.nn.Conv2d(
            192, 1152, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_1__bn0 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_1__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_32 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_32 = torch.quantization.QuantStub()
        self.backbone_blocks_5_1__depthwise_conv = torch.nn.Conv2d(
            1152,
            1152,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=1152,
            bias=False)
        self.backbone_blocks_5_1__bn1 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_1__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_33 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_33 = torch.quantization.QuantStub()
        self.backbone_blocks_5_1__project_conv = torch.nn.Conv2d(
            1152, 192, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_1__bn2 = torch.nn.BatchNorm2d(
            192,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_1_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_5_2__expand_conv = torch.nn.Conv2d(
            192, 1152, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_2__bn0 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_2__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_34 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_34 = torch.quantization.QuantStub()
        self.backbone_blocks_5_2__depthwise_conv = torch.nn.Conv2d(
            1152,
            1152,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=1152,
            bias=False)
        self.backbone_blocks_5_2__bn1 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_2__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_35 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_35 = torch.quantization.QuantStub()
        self.backbone_blocks_5_2__project_conv = torch.nn.Conv2d(
            1152, 192, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_2__bn2 = torch.nn.BatchNorm2d(
            192,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_2_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_5_3__expand_conv = torch.nn.Conv2d(
            192, 1152, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_3__bn0 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_3__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_36 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_36 = torch.quantization.QuantStub()
        self.backbone_blocks_5_3__depthwise_conv = torch.nn.Conv2d(
            1152,
            1152,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=1152,
            bias=False)
        self.backbone_blocks_5_3__bn1 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_3__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_37 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_37 = torch.quantization.QuantStub()
        self.backbone_blocks_5_3__project_conv = torch.nn.Conv2d(
            1152, 192, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_3__bn2 = torch.nn.BatchNorm2d(
            192,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_3_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_5_4__expand_conv = torch.nn.Conv2d(
            192, 1152, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_4__bn0 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_4__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_38 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_38 = torch.quantization.QuantStub()
        self.backbone_blocks_5_4__depthwise_conv = torch.nn.Conv2d(
            1152,
            1152,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=1152,
            bias=False)
        self.backbone_blocks_5_4__bn1 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_4__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_39 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_39 = torch.quantization.QuantStub()
        self.backbone_blocks_5_4__project_conv = torch.nn.Conv2d(
            1152, 192, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_5_4__bn2 = torch.nn.BatchNorm2d(
            192,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_5_4_dropout = torch.nn.Dropout(
            p=0.2, inplace=False)
        self.backbone_blocks_6_0__expand_conv = torch.nn.Conv2d(
            192, 1152, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_6_0__bn0 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_6_0__relu = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_40 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_40 = torch.quantization.QuantStub()
        self.backbone_blocks_6_0__depthwise_conv = torch.nn.Conv2d(
            1152,
            1152,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=1152,
            bias=False)
        self.backbone_blocks_6_0__bn1 = torch.nn.BatchNorm2d(
            1152,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.backbone_blocks_6_0__relu_1 = torch.nn.ReLU6(inplace=True)
        self.fake_activ_dequant_41 = torch.quantization.DeQuantStub()
        self.fake_activ_quant_41 = torch.quantization.QuantStub()
        self.backbone_blocks_6_0__project_conv = torch.nn.Conv2d(
            1152, 320, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.backbone_blocks_6_0__bn2 = torch.nn.BatchNorm2d(
            320,
            eps=0.001,
            momentum=0.01,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_0_depthwise_conv_conv = torch.nn.Conv2d(
            496,
            496,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=496,
            bias=False)
        self.decode_head_convs_0_depthwise_conv_bn = torch.nn.BatchNorm2d(
            496,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_0_depthwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_convs_0_pointwise_conv_conv = torch.nn.Conv2d(
            496, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_convs_0_pointwise_conv_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_0_pointwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_convs_1_depthwise_conv_conv = torch.nn.Conv2d(
            128,
            128,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            groups=128,
            bias=False)
        self.decode_head_convs_1_depthwise_conv_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_1_depthwise_conv_activate = torch.nn.ReLU(
            inplace=True)
        self.decode_head_convs_1_pointwise_conv_conv = torch.nn.Conv2d(
            128, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.decode_head_convs_1_pointwise_conv_bn = torch.nn.BatchNorm2d(
            128,
            eps=1e-05,
            momentum=0.1,
            affine=True,
            track_running_stats=True)
        self.decode_head_convs_1_pointwise_conv_activate = torch.nn.ReLU(
            inplace=True)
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
        self.float_functional_simple_12 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_13 = torch.nn.quantized.FloatFunctional()
        self.float_functional_simple_14 = torch.nn.quantized.FloatFunctional()

    def forward(self, input_1_f):
        fake_quant_0 = self.fake_quant_0(input_1_f)
        backbone_stem_0 = self.backbone_stem_0(fake_quant_0)
        backbone_stem_1 = self.backbone_stem_1(backbone_stem_0)
        backbone_stem_2 = self.backbone_stem_2(backbone_stem_1)
        fake_activ_dequant_0 = self.fake_activ_dequant_0(backbone_stem_2)
        fake_activ_quant_0 = self.fake_activ_quant_0(fake_activ_dequant_0)
        backbone_blocks_0_0__depthwise_conv = self.backbone_blocks_0_0__depthwise_conv(
            fake_activ_quant_0)
        backbone_blocks_0_0__bn1 = self.backbone_blocks_0_0__bn1(
            backbone_blocks_0_0__depthwise_conv)
        backbone_blocks_0_0__relu = self.backbone_blocks_0_0__relu(
            backbone_blocks_0_0__bn1)
        fake_activ_dequant_1 = self.fake_activ_dequant_1(
            backbone_blocks_0_0__relu)
        fake_activ_quant_1 = self.fake_activ_quant_1(fake_activ_dequant_1)
        backbone_blocks_0_0__project_conv = self.backbone_blocks_0_0__project_conv(
            fake_activ_quant_1)
        backbone_blocks_0_0__bn2 = self.backbone_blocks_0_0__bn2(
            backbone_blocks_0_0__project_conv)
        backbone_blocks_1_0__expand_conv = self.backbone_blocks_1_0__expand_conv(
            backbone_blocks_0_0__bn2)
        backbone_blocks_1_0__bn0 = self.backbone_blocks_1_0__bn0(
            backbone_blocks_1_0__expand_conv)
        backbone_blocks_1_0__relu = self.backbone_blocks_1_0__relu(
            backbone_blocks_1_0__bn0)
        fake_activ_dequant_2 = self.fake_activ_dequant_2(
            backbone_blocks_1_0__relu)
        fake_activ_quant_2 = self.fake_activ_quant_2(fake_activ_dequant_2)
        backbone_blocks_1_0__depthwise_conv = self.backbone_blocks_1_0__depthwise_conv(
            fake_activ_quant_2)
        backbone_blocks_1_0__bn1 = self.backbone_blocks_1_0__bn1(
            backbone_blocks_1_0__depthwise_conv)
        backbone_blocks_1_0__relu_1 = self.backbone_blocks_1_0__relu_1(
            backbone_blocks_1_0__bn1)
        fake_activ_dequant_3 = self.fake_activ_dequant_3(
            backbone_blocks_1_0__relu_1)
        fake_activ_quant_3 = self.fake_activ_quant_3(fake_activ_dequant_3)
        backbone_blocks_1_0__project_conv = self.backbone_blocks_1_0__project_conv(
            fake_activ_quant_3)
        backbone_blocks_1_0__bn2 = self.backbone_blocks_1_0__bn2(
            backbone_blocks_1_0__project_conv)
        backbone_blocks_1_1__expand_conv = self.backbone_blocks_1_1__expand_conv(
            backbone_blocks_1_0__bn2)
        backbone_blocks_1_1__bn0 = self.backbone_blocks_1_1__bn0(
            backbone_blocks_1_1__expand_conv)
        backbone_blocks_1_1__relu = self.backbone_blocks_1_1__relu(
            backbone_blocks_1_1__bn0)
        fake_activ_dequant_4 = self.fake_activ_dequant_4(
            backbone_blocks_1_1__relu)
        fake_activ_quant_4 = self.fake_activ_quant_4(fake_activ_dequant_4)
        backbone_blocks_1_1__depthwise_conv = self.backbone_blocks_1_1__depthwise_conv(
            fake_activ_quant_4)
        backbone_blocks_1_1__bn1 = self.backbone_blocks_1_1__bn1(
            backbone_blocks_1_1__depthwise_conv)
        backbone_blocks_1_1__relu_1 = self.backbone_blocks_1_1__relu_1(
            backbone_blocks_1_1__bn1)
        fake_activ_dequant_5 = self.fake_activ_dequant_5(
            backbone_blocks_1_1__relu_1)
        fake_activ_quant_5 = self.fake_activ_quant_5(fake_activ_dequant_5)
        backbone_blocks_1_1__project_conv = self.backbone_blocks_1_1__project_conv(
            fake_activ_quant_5)
        backbone_blocks_1_1__bn2 = self.backbone_blocks_1_1__bn2(
            backbone_blocks_1_1__project_conv)
        backbone_blocks_1_1_dropout = self.backbone_blocks_1_1_dropout(
            backbone_blocks_1_1__bn2)
        add_1_f = self.float_functional_simple_0.add(
            backbone_blocks_1_1_dropout, backbone_blocks_1_0__bn2)
        backbone_blocks_1_2__expand_conv = self.backbone_blocks_1_2__expand_conv(
            add_1_f)
        backbone_blocks_1_2__bn0 = self.backbone_blocks_1_2__bn0(
            backbone_blocks_1_2__expand_conv)
        backbone_blocks_1_2__relu = self.backbone_blocks_1_2__relu(
            backbone_blocks_1_2__bn0)
        fake_activ_dequant_6 = self.fake_activ_dequant_6(
            backbone_blocks_1_2__relu)
        fake_activ_quant_6 = self.fake_activ_quant_6(fake_activ_dequant_6)
        backbone_blocks_1_2__depthwise_conv = self.backbone_blocks_1_2__depthwise_conv(
            fake_activ_quant_6)
        backbone_blocks_1_2__bn1 = self.backbone_blocks_1_2__bn1(
            backbone_blocks_1_2__depthwise_conv)
        backbone_blocks_1_2__relu_1 = self.backbone_blocks_1_2__relu_1(
            backbone_blocks_1_2__bn1)
        fake_activ_dequant_7 = self.fake_activ_dequant_7(
            backbone_blocks_1_2__relu_1)
        fake_activ_quant_7 = self.fake_activ_quant_7(fake_activ_dequant_7)
        backbone_blocks_1_2__project_conv = self.backbone_blocks_1_2__project_conv(
            fake_activ_quant_7)
        backbone_blocks_1_2__bn2 = self.backbone_blocks_1_2__bn2(
            backbone_blocks_1_2__project_conv)
        backbone_blocks_1_2_dropout = self.backbone_blocks_1_2_dropout(
            backbone_blocks_1_2__bn2)
        add_2_f = self.float_functional_simple_1.add(
            backbone_blocks_1_2_dropout, add_1_f)
        backbone_blocks_2_0__expand_conv = self.backbone_blocks_2_0__expand_conv(
            add_2_f)
        backbone_blocks_2_0__bn0 = self.backbone_blocks_2_0__bn0(
            backbone_blocks_2_0__expand_conv)
        backbone_blocks_2_0__relu = self.backbone_blocks_2_0__relu(
            backbone_blocks_2_0__bn0)
        fake_activ_dequant_8 = self.fake_activ_dequant_8(
            backbone_blocks_2_0__relu)
        fake_activ_quant_8 = self.fake_activ_quant_8(fake_activ_dequant_8)
        backbone_blocks_2_0__depthwise_conv = self.backbone_blocks_2_0__depthwise_conv(
            fake_activ_quant_8)
        backbone_blocks_2_0__bn1 = self.backbone_blocks_2_0__bn1(
            backbone_blocks_2_0__depthwise_conv)
        backbone_blocks_2_0__relu_1 = self.backbone_blocks_2_0__relu_1(
            backbone_blocks_2_0__bn1)
        fake_activ_dequant_9 = self.fake_activ_dequant_9(
            backbone_blocks_2_0__relu_1)
        fake_activ_quant_9 = self.fake_activ_quant_9(fake_activ_dequant_9)
        backbone_blocks_2_0__project_conv = self.backbone_blocks_2_0__project_conv(
            fake_activ_quant_9)
        backbone_blocks_2_0__bn2 = self.backbone_blocks_2_0__bn2(
            backbone_blocks_2_0__project_conv)
        backbone_blocks_2_1__expand_conv = self.backbone_blocks_2_1__expand_conv(
            backbone_blocks_2_0__bn2)
        backbone_blocks_2_1__bn0 = self.backbone_blocks_2_1__bn0(
            backbone_blocks_2_1__expand_conv)
        backbone_blocks_2_1__relu = self.backbone_blocks_2_1__relu(
            backbone_blocks_2_1__bn0)
        fake_activ_dequant_10 = self.fake_activ_dequant_10(
            backbone_blocks_2_1__relu)
        fake_activ_quant_10 = self.fake_activ_quant_10(fake_activ_dequant_10)
        backbone_blocks_2_1__depthwise_conv = self.backbone_blocks_2_1__depthwise_conv(
            fake_activ_quant_10)
        backbone_blocks_2_1__bn1 = self.backbone_blocks_2_1__bn1(
            backbone_blocks_2_1__depthwise_conv)
        backbone_blocks_2_1__relu_1 = self.backbone_blocks_2_1__relu_1(
            backbone_blocks_2_1__bn1)
        fake_activ_dequant_11 = self.fake_activ_dequant_11(
            backbone_blocks_2_1__relu_1)
        fake_activ_quant_11 = self.fake_activ_quant_11(fake_activ_dequant_11)
        backbone_blocks_2_1__project_conv = self.backbone_blocks_2_1__project_conv(
            fake_activ_quant_11)
        backbone_blocks_2_1__bn2 = self.backbone_blocks_2_1__bn2(
            backbone_blocks_2_1__project_conv)
        backbone_blocks_2_1_dropout = self.backbone_blocks_2_1_dropout(
            backbone_blocks_2_1__bn2)
        add_3_f = self.float_functional_simple_2.add(
            backbone_blocks_2_1_dropout, backbone_blocks_2_0__bn2)
        backbone_blocks_2_2__expand_conv = self.backbone_blocks_2_2__expand_conv(
            add_3_f)
        backbone_blocks_2_2__bn0 = self.backbone_blocks_2_2__bn0(
            backbone_blocks_2_2__expand_conv)
        backbone_blocks_2_2__relu = self.backbone_blocks_2_2__relu(
            backbone_blocks_2_2__bn0)
        fake_activ_dequant_12 = self.fake_activ_dequant_12(
            backbone_blocks_2_2__relu)
        fake_activ_quant_12 = self.fake_activ_quant_12(fake_activ_dequant_12)
        backbone_blocks_2_2__depthwise_conv = self.backbone_blocks_2_2__depthwise_conv(
            fake_activ_quant_12)
        backbone_blocks_2_2__bn1 = self.backbone_blocks_2_2__bn1(
            backbone_blocks_2_2__depthwise_conv)
        backbone_blocks_2_2__relu_1 = self.backbone_blocks_2_2__relu_1(
            backbone_blocks_2_2__bn1)
        fake_activ_dequant_13 = self.fake_activ_dequant_13(
            backbone_blocks_2_2__relu_1)
        fake_activ_quant_13 = self.fake_activ_quant_13(fake_activ_dequant_13)
        backbone_blocks_2_2__project_conv = self.backbone_blocks_2_2__project_conv(
            fake_activ_quant_13)
        backbone_blocks_2_2__bn2 = self.backbone_blocks_2_2__bn2(
            backbone_blocks_2_2__project_conv)
        backbone_blocks_2_2_dropout = self.backbone_blocks_2_2_dropout(
            backbone_blocks_2_2__bn2)
        add_4_f = self.float_functional_simple_3.add(
            backbone_blocks_2_2_dropout, add_3_f)
        backbone_blocks_3_0__expand_conv = self.backbone_blocks_3_0__expand_conv(
            add_4_f)
        backbone_blocks_3_0__bn0 = self.backbone_blocks_3_0__bn0(
            backbone_blocks_3_0__expand_conv)
        backbone_blocks_3_0__relu = self.backbone_blocks_3_0__relu(
            backbone_blocks_3_0__bn0)
        fake_activ_dequant_14 = self.fake_activ_dequant_14(
            backbone_blocks_3_0__relu)
        fake_activ_quant_14 = self.fake_activ_quant_14(fake_activ_dequant_14)
        backbone_blocks_3_0__depthwise_conv = self.backbone_blocks_3_0__depthwise_conv(
            fake_activ_quant_14)
        backbone_blocks_3_0__bn1 = self.backbone_blocks_3_0__bn1(
            backbone_blocks_3_0__depthwise_conv)
        backbone_blocks_3_0__relu_1 = self.backbone_blocks_3_0__relu_1(
            backbone_blocks_3_0__bn1)
        fake_activ_dequant_15 = self.fake_activ_dequant_15(
            backbone_blocks_3_0__relu_1)
        fake_activ_quant_15 = self.fake_activ_quant_15(fake_activ_dequant_15)
        backbone_blocks_3_0__project_conv = self.backbone_blocks_3_0__project_conv(
            fake_activ_quant_15)
        backbone_blocks_3_0__bn2 = self.backbone_blocks_3_0__bn2(
            backbone_blocks_3_0__project_conv)
        backbone_blocks_3_1__expand_conv = self.backbone_blocks_3_1__expand_conv(
            backbone_blocks_3_0__bn2)
        backbone_blocks_3_1__bn0 = self.backbone_blocks_3_1__bn0(
            backbone_blocks_3_1__expand_conv)
        backbone_blocks_3_1__relu = self.backbone_blocks_3_1__relu(
            backbone_blocks_3_1__bn0)
        fake_activ_dequant_16 = self.fake_activ_dequant_16(
            backbone_blocks_3_1__relu)
        fake_activ_quant_16 = self.fake_activ_quant_16(fake_activ_dequant_16)
        backbone_blocks_3_1__depthwise_conv = self.backbone_blocks_3_1__depthwise_conv(
            fake_activ_quant_16)
        backbone_blocks_3_1__bn1 = self.backbone_blocks_3_1__bn1(
            backbone_blocks_3_1__depthwise_conv)
        backbone_blocks_3_1__relu_1 = self.backbone_blocks_3_1__relu_1(
            backbone_blocks_3_1__bn1)
        fake_activ_dequant_17 = self.fake_activ_dequant_17(
            backbone_blocks_3_1__relu_1)
        fake_activ_quant_17 = self.fake_activ_quant_17(fake_activ_dequant_17)
        backbone_blocks_3_1__project_conv = self.backbone_blocks_3_1__project_conv(
            fake_activ_quant_17)
        backbone_blocks_3_1__bn2 = self.backbone_blocks_3_1__bn2(
            backbone_blocks_3_1__project_conv)
        backbone_blocks_3_1_dropout = self.backbone_blocks_3_1_dropout(
            backbone_blocks_3_1__bn2)
        add_5_f = self.float_functional_simple_4.add(
            backbone_blocks_3_1_dropout, backbone_blocks_3_0__bn2)
        backbone_blocks_3_2__expand_conv = self.backbone_blocks_3_2__expand_conv(
            add_5_f)
        backbone_blocks_3_2__bn0 = self.backbone_blocks_3_2__bn0(
            backbone_blocks_3_2__expand_conv)
        backbone_blocks_3_2__relu = self.backbone_blocks_3_2__relu(
            backbone_blocks_3_2__bn0)
        fake_activ_dequant_18 = self.fake_activ_dequant_18(
            backbone_blocks_3_2__relu)
        fake_activ_quant_18 = self.fake_activ_quant_18(fake_activ_dequant_18)
        backbone_blocks_3_2__depthwise_conv = self.backbone_blocks_3_2__depthwise_conv(
            fake_activ_quant_18)
        backbone_blocks_3_2__bn1 = self.backbone_blocks_3_2__bn1(
            backbone_blocks_3_2__depthwise_conv)
        backbone_blocks_3_2__relu_1 = self.backbone_blocks_3_2__relu_1(
            backbone_blocks_3_2__bn1)
        fake_activ_dequant_19 = self.fake_activ_dequant_19(
            backbone_blocks_3_2__relu_1)
        fake_activ_quant_19 = self.fake_activ_quant_19(fake_activ_dequant_19)
        backbone_blocks_3_2__project_conv = self.backbone_blocks_3_2__project_conv(
            fake_activ_quant_19)
        backbone_blocks_3_2__bn2 = self.backbone_blocks_3_2__bn2(
            backbone_blocks_3_2__project_conv)
        backbone_blocks_3_2_dropout = self.backbone_blocks_3_2_dropout(
            backbone_blocks_3_2__bn2)
        add_6_f = self.float_functional_simple_5.add(
            backbone_blocks_3_2_dropout, add_5_f)
        backbone_blocks_3_3__expand_conv = self.backbone_blocks_3_3__expand_conv(
            add_6_f)
        backbone_blocks_3_3__bn0 = self.backbone_blocks_3_3__bn0(
            backbone_blocks_3_3__expand_conv)
        backbone_blocks_3_3__relu = self.backbone_blocks_3_3__relu(
            backbone_blocks_3_3__bn0)
        fake_activ_dequant_20 = self.fake_activ_dequant_20(
            backbone_blocks_3_3__relu)
        fake_activ_quant_20 = self.fake_activ_quant_20(fake_activ_dequant_20)
        backbone_blocks_3_3__depthwise_conv = self.backbone_blocks_3_3__depthwise_conv(
            fake_activ_quant_20)
        backbone_blocks_3_3__bn1 = self.backbone_blocks_3_3__bn1(
            backbone_blocks_3_3__depthwise_conv)
        backbone_blocks_3_3__relu_1 = self.backbone_blocks_3_3__relu_1(
            backbone_blocks_3_3__bn1)
        fake_activ_dequant_21 = self.fake_activ_dequant_21(
            backbone_blocks_3_3__relu_1)
        fake_activ_quant_21 = self.fake_activ_quant_21(fake_activ_dequant_21)
        backbone_blocks_3_3__project_conv = self.backbone_blocks_3_3__project_conv(
            fake_activ_quant_21)
        backbone_blocks_3_3__bn2 = self.backbone_blocks_3_3__bn2(
            backbone_blocks_3_3__project_conv)
        backbone_blocks_3_3_dropout = self.backbone_blocks_3_3_dropout(
            backbone_blocks_3_3__bn2)
        add_7_f = self.float_functional_simple_6.add(
            backbone_blocks_3_3_dropout, add_6_f)
        backbone_blocks_4_0__expand_conv = self.backbone_blocks_4_0__expand_conv(
            add_7_f)
        backbone_blocks_4_0__bn0 = self.backbone_blocks_4_0__bn0(
            backbone_blocks_4_0__expand_conv)
        backbone_blocks_4_0__relu = self.backbone_blocks_4_0__relu(
            backbone_blocks_4_0__bn0)
        fake_activ_dequant_22 = self.fake_activ_dequant_22(
            backbone_blocks_4_0__relu)
        fake_activ_quant_22 = self.fake_activ_quant_22(fake_activ_dequant_22)
        backbone_blocks_4_0__depthwise_conv = self.backbone_blocks_4_0__depthwise_conv(
            fake_activ_quant_22)
        backbone_blocks_4_0__bn1 = self.backbone_blocks_4_0__bn1(
            backbone_blocks_4_0__depthwise_conv)
        backbone_blocks_4_0__relu_1 = self.backbone_blocks_4_0__relu_1(
            backbone_blocks_4_0__bn1)
        fake_activ_dequant_23 = self.fake_activ_dequant_23(
            backbone_blocks_4_0__relu_1)
        fake_activ_quant_23 = self.fake_activ_quant_23(fake_activ_dequant_23)
        backbone_blocks_4_0__project_conv = self.backbone_blocks_4_0__project_conv(
            fake_activ_quant_23)
        backbone_blocks_4_0__bn2 = self.backbone_blocks_4_0__bn2(
            backbone_blocks_4_0__project_conv)
        backbone_blocks_4_1__expand_conv = self.backbone_blocks_4_1__expand_conv(
            backbone_blocks_4_0__bn2)
        backbone_blocks_4_1__bn0 = self.backbone_blocks_4_1__bn0(
            backbone_blocks_4_1__expand_conv)
        backbone_blocks_4_1__relu = self.backbone_blocks_4_1__relu(
            backbone_blocks_4_1__bn0)
        fake_activ_dequant_24 = self.fake_activ_dequant_24(
            backbone_blocks_4_1__relu)
        fake_activ_quant_24 = self.fake_activ_quant_24(fake_activ_dequant_24)
        backbone_blocks_4_1__depthwise_conv = self.backbone_blocks_4_1__depthwise_conv(
            fake_activ_quant_24)
        backbone_blocks_4_1__bn1 = self.backbone_blocks_4_1__bn1(
            backbone_blocks_4_1__depthwise_conv)
        backbone_blocks_4_1__relu_1 = self.backbone_blocks_4_1__relu_1(
            backbone_blocks_4_1__bn1)
        fake_activ_dequant_25 = self.fake_activ_dequant_25(
            backbone_blocks_4_1__relu_1)
        fake_activ_quant_25 = self.fake_activ_quant_25(fake_activ_dequant_25)
        backbone_blocks_4_1__project_conv = self.backbone_blocks_4_1__project_conv(
            fake_activ_quant_25)
        backbone_blocks_4_1__bn2 = self.backbone_blocks_4_1__bn2(
            backbone_blocks_4_1__project_conv)
        backbone_blocks_4_1_dropout = self.backbone_blocks_4_1_dropout(
            backbone_blocks_4_1__bn2)
        add_8_f = self.float_functional_simple_7.add(
            backbone_blocks_4_1_dropout, backbone_blocks_4_0__bn2)
        backbone_blocks_4_2__expand_conv = self.backbone_blocks_4_2__expand_conv(
            add_8_f)
        backbone_blocks_4_2__bn0 = self.backbone_blocks_4_2__bn0(
            backbone_blocks_4_2__expand_conv)
        backbone_blocks_4_2__relu = self.backbone_blocks_4_2__relu(
            backbone_blocks_4_2__bn0)
        fake_activ_dequant_26 = self.fake_activ_dequant_26(
            backbone_blocks_4_2__relu)
        fake_activ_quant_26 = self.fake_activ_quant_26(fake_activ_dequant_26)
        backbone_blocks_4_2__depthwise_conv = self.backbone_blocks_4_2__depthwise_conv(
            fake_activ_quant_26)
        backbone_blocks_4_2__bn1 = self.backbone_blocks_4_2__bn1(
            backbone_blocks_4_2__depthwise_conv)
        backbone_blocks_4_2__relu_1 = self.backbone_blocks_4_2__relu_1(
            backbone_blocks_4_2__bn1)
        fake_activ_dequant_27 = self.fake_activ_dequant_27(
            backbone_blocks_4_2__relu_1)
        fake_activ_quant_27 = self.fake_activ_quant_27(fake_activ_dequant_27)
        backbone_blocks_4_2__project_conv = self.backbone_blocks_4_2__project_conv(
            fake_activ_quant_27)
        backbone_blocks_4_2__bn2 = self.backbone_blocks_4_2__bn2(
            backbone_blocks_4_2__project_conv)
        backbone_blocks_4_2_dropout = self.backbone_blocks_4_2_dropout(
            backbone_blocks_4_2__bn2)
        add_9_f = self.float_functional_simple_8.add(
            backbone_blocks_4_2_dropout, add_8_f)
        backbone_blocks_4_3__expand_conv = self.backbone_blocks_4_3__expand_conv(
            add_9_f)
        backbone_blocks_4_3__bn0 = self.backbone_blocks_4_3__bn0(
            backbone_blocks_4_3__expand_conv)
        backbone_blocks_4_3__relu = self.backbone_blocks_4_3__relu(
            backbone_blocks_4_3__bn0)
        fake_activ_dequant_28 = self.fake_activ_dequant_28(
            backbone_blocks_4_3__relu)
        fake_activ_quant_28 = self.fake_activ_quant_28(fake_activ_dequant_28)
        backbone_blocks_4_3__depthwise_conv = self.backbone_blocks_4_3__depthwise_conv(
            fake_activ_quant_28)
        backbone_blocks_4_3__bn1 = self.backbone_blocks_4_3__bn1(
            backbone_blocks_4_3__depthwise_conv)
        backbone_blocks_4_3__relu_1 = self.backbone_blocks_4_3__relu_1(
            backbone_blocks_4_3__bn1)
        fake_activ_dequant_29 = self.fake_activ_dequant_29(
            backbone_blocks_4_3__relu_1)
        fake_activ_quant_29 = self.fake_activ_quant_29(fake_activ_dequant_29)
        backbone_blocks_4_3__project_conv = self.backbone_blocks_4_3__project_conv(
            fake_activ_quant_29)
        backbone_blocks_4_3__bn2 = self.backbone_blocks_4_3__bn2(
            backbone_blocks_4_3__project_conv)
        backbone_blocks_4_3_dropout = self.backbone_blocks_4_3_dropout(
            backbone_blocks_4_3__bn2)
        add_10_f = self.float_functional_simple_9.add(
            backbone_blocks_4_3_dropout, add_9_f)
        backbone_blocks_5_0__expand_conv = self.backbone_blocks_5_0__expand_conv(
            add_10_f)
        backbone_blocks_5_0__bn0 = self.backbone_blocks_5_0__bn0(
            backbone_blocks_5_0__expand_conv)
        backbone_blocks_5_0__relu = self.backbone_blocks_5_0__relu(
            backbone_blocks_5_0__bn0)
        fake_activ_dequant_30 = self.fake_activ_dequant_30(
            backbone_blocks_5_0__relu)
        fake_activ_quant_30 = self.fake_activ_quant_30(fake_activ_dequant_30)
        backbone_blocks_5_0__depthwise_conv = self.backbone_blocks_5_0__depthwise_conv(
            fake_activ_quant_30)
        backbone_blocks_5_0__bn1 = self.backbone_blocks_5_0__bn1(
            backbone_blocks_5_0__depthwise_conv)
        backbone_blocks_5_0__relu_1 = self.backbone_blocks_5_0__relu_1(
            backbone_blocks_5_0__bn1)
        fake_activ_dequant_31 = self.fake_activ_dequant_31(
            backbone_blocks_5_0__relu_1)
        fake_activ_quant_31 = self.fake_activ_quant_31(fake_activ_dequant_31)
        backbone_blocks_5_0__project_conv = self.backbone_blocks_5_0__project_conv(
            fake_activ_quant_31)
        backbone_blocks_5_0__bn2 = self.backbone_blocks_5_0__bn2(
            backbone_blocks_5_0__project_conv)
        backbone_blocks_5_1__expand_conv = self.backbone_blocks_5_1__expand_conv(
            backbone_blocks_5_0__bn2)
        backbone_blocks_5_1__bn0 = self.backbone_blocks_5_1__bn0(
            backbone_blocks_5_1__expand_conv)
        backbone_blocks_5_1__relu = self.backbone_blocks_5_1__relu(
            backbone_blocks_5_1__bn0)
        fake_activ_dequant_32 = self.fake_activ_dequant_32(
            backbone_blocks_5_1__relu)
        fake_activ_quant_32 = self.fake_activ_quant_32(fake_activ_dequant_32)
        backbone_blocks_5_1__depthwise_conv = self.backbone_blocks_5_1__depthwise_conv(
            fake_activ_quant_32)
        backbone_blocks_5_1__bn1 = self.backbone_blocks_5_1__bn1(
            backbone_blocks_5_1__depthwise_conv)
        backbone_blocks_5_1__relu_1 = self.backbone_blocks_5_1__relu_1(
            backbone_blocks_5_1__bn1)
        fake_activ_dequant_33 = self.fake_activ_dequant_33(
            backbone_blocks_5_1__relu_1)
        fake_activ_quant_33 = self.fake_activ_quant_33(fake_activ_dequant_33)
        backbone_blocks_5_1__project_conv = self.backbone_blocks_5_1__project_conv(
            fake_activ_quant_33)
        backbone_blocks_5_1__bn2 = self.backbone_blocks_5_1__bn2(
            backbone_blocks_5_1__project_conv)
        backbone_blocks_5_1_dropout = self.backbone_blocks_5_1_dropout(
            backbone_blocks_5_1__bn2)
        add_11_f = self.float_functional_simple_10.add(
            backbone_blocks_5_1_dropout, backbone_blocks_5_0__bn2)
        backbone_blocks_5_2__expand_conv = self.backbone_blocks_5_2__expand_conv(
            add_11_f)
        backbone_blocks_5_2__bn0 = self.backbone_blocks_5_2__bn0(
            backbone_blocks_5_2__expand_conv)
        backbone_blocks_5_2__relu = self.backbone_blocks_5_2__relu(
            backbone_blocks_5_2__bn0)
        fake_activ_dequant_34 = self.fake_activ_dequant_34(
            backbone_blocks_5_2__relu)
        fake_activ_quant_34 = self.fake_activ_quant_34(fake_activ_dequant_34)
        backbone_blocks_5_2__depthwise_conv = self.backbone_blocks_5_2__depthwise_conv(
            fake_activ_quant_34)
        backbone_blocks_5_2__bn1 = self.backbone_blocks_5_2__bn1(
            backbone_blocks_5_2__depthwise_conv)
        backbone_blocks_5_2__relu_1 = self.backbone_blocks_5_2__relu_1(
            backbone_blocks_5_2__bn1)
        fake_activ_dequant_35 = self.fake_activ_dequant_35(
            backbone_blocks_5_2__relu_1)
        fake_activ_quant_35 = self.fake_activ_quant_35(fake_activ_dequant_35)
        backbone_blocks_5_2__project_conv = self.backbone_blocks_5_2__project_conv(
            fake_activ_quant_35)
        backbone_blocks_5_2__bn2 = self.backbone_blocks_5_2__bn2(
            backbone_blocks_5_2__project_conv)
        backbone_blocks_5_2_dropout = self.backbone_blocks_5_2_dropout(
            backbone_blocks_5_2__bn2)
        add_12_f = self.float_functional_simple_11.add(
            backbone_blocks_5_2_dropout, add_11_f)
        backbone_blocks_5_3__expand_conv = self.backbone_blocks_5_3__expand_conv(
            add_12_f)
        backbone_blocks_5_3__bn0 = self.backbone_blocks_5_3__bn0(
            backbone_blocks_5_3__expand_conv)
        backbone_blocks_5_3__relu = self.backbone_blocks_5_3__relu(
            backbone_blocks_5_3__bn0)
        fake_activ_dequant_36 = self.fake_activ_dequant_36(
            backbone_blocks_5_3__relu)
        fake_activ_quant_36 = self.fake_activ_quant_36(fake_activ_dequant_36)
        backbone_blocks_5_3__depthwise_conv = self.backbone_blocks_5_3__depthwise_conv(
            fake_activ_quant_36)
        backbone_blocks_5_3__bn1 = self.backbone_blocks_5_3__bn1(
            backbone_blocks_5_3__depthwise_conv)
        backbone_blocks_5_3__relu_1 = self.backbone_blocks_5_3__relu_1(
            backbone_blocks_5_3__bn1)
        fake_activ_dequant_37 = self.fake_activ_dequant_37(
            backbone_blocks_5_3__relu_1)
        fake_activ_quant_37 = self.fake_activ_quant_37(fake_activ_dequant_37)
        backbone_blocks_5_3__project_conv = self.backbone_blocks_5_3__project_conv(
            fake_activ_quant_37)
        backbone_blocks_5_3__bn2 = self.backbone_blocks_5_3__bn2(
            backbone_blocks_5_3__project_conv)
        backbone_blocks_5_3_dropout = self.backbone_blocks_5_3_dropout(
            backbone_blocks_5_3__bn2)
        add_13_f = self.float_functional_simple_12.add(
            backbone_blocks_5_3_dropout, add_12_f)
        backbone_blocks_5_4__expand_conv = self.backbone_blocks_5_4__expand_conv(
            add_13_f)
        backbone_blocks_5_4__bn0 = self.backbone_blocks_5_4__bn0(
            backbone_blocks_5_4__expand_conv)
        backbone_blocks_5_4__relu = self.backbone_blocks_5_4__relu(
            backbone_blocks_5_4__bn0)
        fake_activ_dequant_38 = self.fake_activ_dequant_38(
            backbone_blocks_5_4__relu)
        fake_activ_quant_38 = self.fake_activ_quant_38(fake_activ_dequant_38)
        backbone_blocks_5_4__depthwise_conv = self.backbone_blocks_5_4__depthwise_conv(
            fake_activ_quant_38)
        backbone_blocks_5_4__bn1 = self.backbone_blocks_5_4__bn1(
            backbone_blocks_5_4__depthwise_conv)
        backbone_blocks_5_4__relu_1 = self.backbone_blocks_5_4__relu_1(
            backbone_blocks_5_4__bn1)
        fake_activ_dequant_39 = self.fake_activ_dequant_39(
            backbone_blocks_5_4__relu_1)
        fake_activ_quant_39 = self.fake_activ_quant_39(fake_activ_dequant_39)
        backbone_blocks_5_4__project_conv = self.backbone_blocks_5_4__project_conv(
            fake_activ_quant_39)
        backbone_blocks_5_4__bn2 = self.backbone_blocks_5_4__bn2(
            backbone_blocks_5_4__project_conv)
        backbone_blocks_5_4_dropout = self.backbone_blocks_5_4_dropout(
            backbone_blocks_5_4__bn2)
        add_14_f = self.float_functional_simple_13.add(
            backbone_blocks_5_4_dropout, add_13_f)
        backbone_blocks_6_0__expand_conv = self.backbone_blocks_6_0__expand_conv(
            add_14_f)
        backbone_blocks_6_0__bn0 = self.backbone_blocks_6_0__bn0(
            backbone_blocks_6_0__expand_conv)
        backbone_blocks_6_0__relu = self.backbone_blocks_6_0__relu(
            backbone_blocks_6_0__bn0)
        fake_activ_dequant_40 = self.fake_activ_dequant_40(
            backbone_blocks_6_0__relu)
        fake_activ_quant_40 = self.fake_activ_quant_40(fake_activ_dequant_40)
        backbone_blocks_6_0__depthwise_conv = self.backbone_blocks_6_0__depthwise_conv(
            fake_activ_quant_40)
        backbone_blocks_6_0__bn1 = self.backbone_blocks_6_0__bn1(
            backbone_blocks_6_0__depthwise_conv)
        backbone_blocks_6_0__relu_1 = self.backbone_blocks_6_0__relu_1(
            backbone_blocks_6_0__bn1)
        fake_activ_dequant_41 = self.fake_activ_dequant_41(
            backbone_blocks_6_0__relu_1)
        fake_activ_quant_41 = self.fake_activ_quant_41(fake_activ_dequant_41)
        backbone_blocks_6_0__project_conv = self.backbone_blocks_6_0__project_conv(
            fake_activ_quant_41)
        backbone_blocks_6_0__bn2 = self.backbone_blocks_6_0__bn2(
            backbone_blocks_6_0__project_conv)
        shape_1_f = add_2_f.shape
        interpolate_1_f = torch.nn.functional.interpolate(
            add_2_f, [shape_1_f[2], shape_1_f[3]], None, 'nearest')
        shape_2_f = add_2_f.shape
        interpolate_2_f = torch.nn.functional.interpolate(
            add_4_f, [shape_2_f[2], shape_2_f[3]], None, 'nearest')
        shape_3_f = add_2_f.shape
        interpolate_3_f = torch.nn.functional.interpolate(
            add_10_f, [shape_3_f[2], shape_3_f[3]], None, 'nearest')
        shape_4_f = add_2_f.shape
        interpolate_4_f = torch.nn.functional.interpolate(
            backbone_blocks_6_0__bn2, [shape_4_f[2], shape_4_f[3]], None,
            'nearest')
        cat_1_f = self.float_functional_simple_14.cat([
            interpolate_1_f, interpolate_2_f, interpolate_3_f, interpolate_4_f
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
        decode_head_conv_seg = self.decode_head_conv_seg(
            decode_head_convs_1_pointwise_conv_activate)
        shape_5_f = fake_quant_0.shape
        interpolate_5_f = torch.nn.functional.interpolate(
            decode_head_conv_seg, [shape_5_f[2], shape_5_f[3]], None,
            'bilinear', False)
        fake_dequant_0 = self.fake_dequant_0(interpolate_5_f)
        return fake_dequant_0


if __name__ == "__main__":
    model = EncoderDecoder_qat()
    model.load_state_dict(
        torch.load(
            'projects/humanseg/qat/regen_model/efflite/encoderdecoder_qat.pth')
    )

    model.eval()
    model.cpu()

    dummy_input_0 = torch.ones((1, 3, 192, 192), dtype=torch.float32)

    output = model(dummy_input_0)
    print(output)
