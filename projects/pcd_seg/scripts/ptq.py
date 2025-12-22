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
from mmseg.core.hook.qat_hook import _prepare_qat_model
from mmcv.runner import load_checkpoint
from mmseg.datasets.builder import build_dataset
from mmcv import Config
from tqdm import tqdm


def regen_model():
    device = 'cpu'
    config = 'work_dirs/pcd/4cls/yz_ft_v3/hrw18_fcn_2D.py'
    checkpoint = 'work_dirs/pcd/4cls/yz_ft_v3/iter_4000.pth'
    input_shape = (2, 224, 224, 224)
    work_dir = 'work_dirs/pcd/4cls/yz_ft_v3/regen_hrw18s_occupancy'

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
            'per_tensor': True,
            # 'is_input_quantized': [True],
            # 'quantized_input_stats': [(128.0, 128.0)],
            'disable_requantization_for_cat': True
        })
    ptq_model = quantizer.quantize()


def calibrate(model):
    model.cuda()
    model.eval()
    config_path = 'work_dirs/pcd/occupancy_baseline/hrw18_aspp_occupancy.py'
    cfg = Config.fromfile(config_path)
    dataset = build_dataset(cfg.data.train)
    for idx in tqdm(range(100)):
        img = dataset[idx]['img'].data
        model(img[None, ...].cuda())
    return model


from tinynn.graph.quantization.algorithm.cross_layer_equalization import cross_layer_equalize


def ptq():
    from projects.pcd_seg.regen_hrw18_s.encoderdecoder_q import QEncoderDecoder
    from projects.pcd_seg.regen_hrw18_occupancy.encoderdecoder_occupancy_q import QEncoderDecoder_occupancy
    input_shape = (2, 224, 224, 224)
    ckpt_path = 'projects/pcd_seg/regen_hrw18_occupancy/encoderdecoder_occupancy_q.pth'
    work_dir = 'projects/pcd_seg/regen_hrw18_occupancy'
    tflite_path = 'projects/pcd_seg/regen_hrw18_occupancy/occupancy_int8.tflite'

    model = QEncoderDecoder_occupancy()
    model.load_state_dict(torch.load(ckpt_path, 'cpu'))
    dummy_input = torch.randn(input_shape)

    # model = cross_layer_equalize(model, dummy_input, 'cuda', work_dir=work_dir)

    quantizer = PostQuantizer(
        model,
        dummy_input,
        work_dir,
        config={
            'rewrite_graph': False,
            'force_overwrite': False,
            'asymmetric': True,
            'per_tensor': False,
            'disable_requantization_for_cat': True
        })
    ptq_model = quantizer.quantize()
    print('model done')
    ptq_model = calibrate(ptq_model)
    print('calibrate done')

    with torch.no_grad():
        ptq_model.eval()
        ptq_model.cpu()

        # model.eval()

        ptq_model = torch.quantization.convert(ptq_model)
        torch.backends.quantized.engine = quantizer.backend

        # torch.backends.quantized.engine = 'qnnpack'

        converter = TFLiteConverter(
            ptq_model,
            # model,
            dummy_input[0:1, ...],
            quantize_target_type="int8",
            tflite_path=tflite_path,
            nchw_transpose=False)
        converter.convert()
    print('convert tflite done')


def convert_QAT_model():
    config = 'work_dirs/pcd/4cls/yz_ft_v3_qat/hrw18_fcn_2D_qat.py'
    checkpoint = 'work_dirs/pcd/4cls/yz_ft_v3_qat/iter_5000.pth'
    input_shape = (1, 224, 224, 224)
    tflite_path = 'work_dirs/pcd/4cls/yz_ft_v3_qat/qat_int8.tflite'

    model = init_segmentor(config, None, device='cuda')
    quantizer = _prepare_qat_model(
        model=model, input_shape=input_shape, export_onnx=True)
    checkpoint = load_checkpoint(model, checkpoint, map_location='cpu')
    model.forward = model.forward_dummy
    model.eval()
    dummy_input = torch.randn(input_shape)

    with torch.no_grad():
        model.eval()
        model.cpu()

        model = quantizer.convert(model)
        torch.backends.quantized.engine = 'qnnpack'
        converter = TFLiteConverter(
            model,
            dummy_input[0:1, ...],
            quantize_target_type="int8",
            tflite_path=tflite_path,
            nchw_transpose=False)
        converter.convert()
    print('convert tflite done')

def convert_QAT_model():
    config = 'work_dirs/pcd/4cls/yz_ft_v3_qat/hrw18_fcn_2D_qat.py'
    checkpoint = 'work_dirs/pcd/4cls/yz_ft_v3_qat/iter_5000.pth'
    input_shape = (1, 224, 224, 224)
    tflite_path = 'work_dirs/pcd/4cls/yz_ft_v3_qat/qat_int8.tflite'

    model = init_segmentor(config, None, device='cuda')
    quantizer = _prepare_qat_model(
        model=model, input_shape=input_shape, export_onnx=True)
    checkpoint = load_checkpoint(model, checkpoint, map_location='cpu')
    model.forward = model.forward_dummy
    model.eval()
    dummy_input = torch.randn(input_shape)

    with torch.no_grad():
        model.eval()
        model.cpu()

        model = quantizer.convert(model)
        torch.backends.quantized.engine = 'qnnpack'
        converter = TFLiteConverter(
            model,
            dummy_input[0:1, ...],
            quantize_target_type="int8",
            tflite_path=tflite_path,
            nchw_transpose=False)
        converter.convert()
    print('convert tflite done')

if __name__ == "__main__":
    # regen_model()
    # ptq()
    convert_QAT_model()