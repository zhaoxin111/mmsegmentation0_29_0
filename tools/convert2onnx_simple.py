import torch

from mmseg.apis import inference_segmentor, init_segmentor, show_result_pyplot
# from work_dirs.coco19kP3mSupMpiitta_hr18s_ema_resizeFBlur.regen_model.encoderdecoder_qat import EncoderDecoder_qat

config = 'work_dirs/dyhgq/hrv2w18sFCN/hr_v2_w18_small.py'
checkpoint = 'work_dirs/dyhgq/hrv2w18sFCN/latest.pth'
output_file = 'work_dirs/dyhgq/hrv2w18sFCN/v0000_seg.onnx'
device = 'cpu'
input_shape = (1, 3, 384, 128)
dummy_input = torch.randn(input_shape)
# dummy_input = torch.load('work_dirs/dyhgq/hrv2w18sFCN/tmp/input.npy')
model = init_segmentor(config, checkpoint, device=device)
model.forward = model.forward_dummy

model.eval()
with torch.no_grad():
    torch.onnx.export(
        model,
        dummy_input,
        output_file,
        input_names=['input'],
        output_names=['output'],
        export_params=True,
        keep_initializers_as_inputs=False,
        verbose=False,
        opset_version=11,
        dynamic_axes=None)