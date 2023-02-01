from mmseg.apis import inference_segmentor, init_segmentor
from tinynn.converter import TFLiteConverter, base
from tinynn.graph.quantization.quantizer import PostQuantizer, QATQuantizer
import mmcv
import torch
from tinynn.graph.tracer import model_tracer, trace
import os
import cv2
import numpy as np
from glob import glob


def regen_model():
    device = 'cpu'
    config = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/hr_v2_w18.py'
    checkpoint = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/latest.pth'
    input_shape = (2, 3, 224, 224)
    work_dir = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/regen_model'

    model = init_segmentor(config, checkpoint, device=device)
    model.forward = model.forward_dummy
    model.eval()
    dummy_input = torch.randn(input_shape)
    # with model_tracer():
    #     graph = trace(model, dummy_input)
    #     graph.generate_code(
    #         os.path.join(work_dir, 'seg_model.py'),
    #         os.path.join(work_dir, 'model.pth'), 'SegModel')
    quantizer = PostQuantizer(
        model,
        dummy_input,
        work_dir,
        config={
            'rewrite_graph': True,
            'force_overwrite': True,
            'asymmetric': True,
            'per_tensor': False,
            # 'is_input_quantized': [True],
            # 'quantized_input_stats': [(128.0, 128.0)],
            'disable_requantization_for_cat': True
        })
    ptq_model = quantizer.quantize()


def calibrate(model,
              img_paths,
              mean=114,
              std=58,
              max_iter=400,
              size=(224, 224)):
    model.eval()
    model.cuda()
    cnt = 0
    for img_path in img_paths:
        cnt += 1
        if cnt % 10 == 0:
            print(cnt / max_iter)
        if cnt > max_iter: break
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, dsize=size)
        img = (np.asarray(img) - mean) / std
        img = torch.tensor(
            img, dtype=torch.float32).unsqueeze(0).permute(
                (0, 3, 1, 2)).cuda()
        model(img)
    return model


def ptq():
    from work_dirs.v1011_coco19kP3mSupMpiiv3_hrw18_FCN.regen_model.encoderdecoder_qat import EncoderDecoder_qat

    input_shape = (2, 3, 224, 224)
    ckpt_path = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/regen_model/encoderdecoder_qat.pth'
    work_dir = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/regen_model'
    tflite_path = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/regen_model/v1011.tflite'
    calibrate_img_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/Supervisely_Person_Dataset/ds1/img/'
    mean = 114
    std = 58
    size = (input_shape[2], input_shape[3])

    model = EncoderDecoder_qat()
    model.load_state_dict(torch.load(ckpt_path, 'cpu'))
    dummy_input = torch.randn(input_shape)
    quantizer = PostQuantizer(
        model,
        dummy_input,
        work_dir,
        config={
            'rewrite_graph': False,
            'force_overwrite': False,
            'asymmetric': True,
            'per_tensor': False,
            'is_input_quantized': [True],
            'quantized_input_stats': [(mean, std)],
            'disable_requantization_for_cat': True
        })
    ptq_model = quantizer.quantize()

    # for _ in range(10):
    #     dummy_input = torch.randn(input_shape)
    #     ptq_model(dummy_input)

    paths = glob(os.path.join(calibrate_img_dir, '*'))
    ptq_model = calibrate(ptq_model, paths, mean=mean, std=std, size=size)
    with torch.no_grad():
        ptq_model.eval()
        ptq_model.cpu()
        # model.eval()
        # model.cpu()

        ptq_model = torch.quantization.convert(ptq_model)
        torch.backends.quantized.engine = quantizer.backend

        converter = TFLiteConverter(
            ptq_model,
            # model,
            dummy_input[0:1, ...],
            tflite_path=tflite_path,
            quantize_target_type="int8",
            quantize_input_output_type='uint8',
            fuse_quant_dequant=True,
            rewrite_quantizable=True)
        converter.convert()


def test_upsample():
    device = 'cpu'
    config = 'projects/humanseg/hr_v1.py'
    checkpoint = 'work_dirs/cocostuff10kperson_ppmobilev1_aug1/latest.pth'
    input_shape = (1, 3, 224, 224)
    work_dir = 'work_dirs/cocostuff10kperson_hrnetv2_w18_small/regen_model'
    tflite_path = 'work_dirs/cocostuff10kperson_hrnetv2_w18_small/hrnetv2_w18_small.tflite'
    x = torch.randn((1, 3, 12, 12))
    from mmseg.ops.wrappers import Upsample
    model = Upsample(scale_factor=2)
    y = model(x)
    quantizer = PostQuantizer(
        model,
        x,
        work_dir,
        config={
            'rewrite_graph': True,
            'force_overwrite': True,
            'asymmetric': True,
            'per_tensor': False,
            # 'is_input_quantized': [True],
            # 'quantized_input_stats': [(128.0, 128.0)],
            'disable_requantization_for_cat': True
        })
    ptq_model = quantizer.quantize()
    for _ in range(10):
        ptq_model(x)

    # ptq_model = calibrate(ptq_model, config_path)
    with torch.no_grad():
        ptq_model.eval()
        ptq_model.cpu()
        # model.eval()
        # model.cpu()

        ptq_model = torch.quantization.convert(ptq_model)
        torch.backends.quantized.engine = quantizer.backend

        converter = TFLiteConverter(
            ptq_model,
            # model,
            x,
            tflite_path=tflite_path,
            quantize_target_type="int8",
            quantize_input_output_type='uint8',
            fuse_quant_dequant=True,
            rewrite_quantizable=True)
        converter.convert()


def test_HRModule():
    from mmseg.models.backbones.resnet import BasicBlock
    from mmseg.models.backbones.hrnet import HRModule
    work_dir = 'work_dirs/cocostuff10kperson_hrnetv2_w18_small/regen_model'
    tflite_path = 'work_dirs/cocostuff10kperson_hrnetv2_w18_small/hrmodule.tflite'
    # x = torch.randn((1, 3, 12, 12))
    num_channles = (32, 64)
    block = BasicBlock
    in_channels = [c * block.expansion for c in num_channles]
    hrmodule = HRModule(
        num_branches=2,
        blocks=block,
        in_channels=in_channels,
        num_blocks=(4, 4),
        num_channels=num_channles,
    )

    feats = [
        torch.randn(1, in_channels[0], 64, 64),
        torch.randn(1, in_channels[1], 32, 32)
    ]
    out = hrmodule(feats)
    quantizer = PostQuantizer(
        hrmodule,
        feats,
        work_dir,
        config={
            'rewrite_graph': True,
            'force_overwrite': True,
            'asymmetric': True,
            'per_tensor': False,
            # 'is_input_quantized': [True],
            # 'quantized_input_stats': [(128.0, 128.0)],
            'disable_requantization_for_cat': True
        })
    ptq_model = quantizer.quantize()
    for _ in range(10):
        ptq_model(feats)

    # ptq_model = calibrate(ptq_model, config_path)
    with torch.no_grad():
        ptq_model.eval()
        ptq_model.cpu()
        # model.eval()
        # model.cpu()

        ptq_model = torch.quantization.convert(ptq_model)
        torch.backends.quantized.engine = quantizer.backend

        converter = TFLiteConverter(
            ptq_model,
            # model,
            feats,
            tflite_path=tflite_path,
            quantize_target_type="int8",
            quantize_input_output_type='uint8',
            fuse_quant_dequant=True,
            rewrite_quantizable=True)
        converter.convert()


def test_shufflenet():
    from shufflenet import ShuffleNetV2

    model = ShuffleNetV2(pretrain=False)
    tmp = torch.randn((1, 3, 224, 224))
    out = model(tmp)
    quantizer = PostQuantizer(
        model,
        tmp,
        'projects/humanseg/tmp/shufflenet',
        config={
            'rewrite_graph': True,
            'force_overwrite': True,
            'asymmetric': True,
            'per_tensor': False,
            'is_input_quantized': [True],
            'quantized_input_stats': [(128.0, 128.0)],
            'disable_requantization_for_cat': True
        })
    ptq_model = quantizer.quantize()
    with torch.no_grad():
        ptq_model.eval()
        ptq_model.cpu()
        # model.eval()
        # model.cpu()

        ptq_model = torch.quantization.convert(ptq_model)
        torch.backends.quantized.engine = quantizer.backend

        converter = TFLiteConverter(
            ptq_model,
            # model,
            tmp,
            tflite_path='projects/humanseg/tmp/shufflenet/shuffle.tflite',
            quantize_target_type="int8",
            quantize_input_output_type='uint8',
            fuse_quant_dequant=True,
            rewrite_quantizable=True)
        converter.convert()


if __name__ == "__main__":
    # test_upsample()
    # regen_model()
    ptq()
    # test_HRModule()
    # test_shufflenet()