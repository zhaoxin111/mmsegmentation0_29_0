import torch

from work_dirs.v1011_coco19kP3mSupMpiiv3_hrw18_FCN.regen_model.encoderdecoder_qat import EncoderDecoder_qat

input_shape = (1, 3, 224, 224)
ckpt_path = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/regen_model/encoderdecoder_qat.pth'
output_file = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/v1001.onnx'
model = EncoderDecoder_qat()
model.load_state_dict(torch.load(ckpt_path, 'cpu'))
dummy_input = torch.randn(input_shape)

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