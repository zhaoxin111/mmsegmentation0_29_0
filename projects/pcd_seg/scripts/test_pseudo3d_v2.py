import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.models.segmentors.voxel import P3D_ResUNet18



def export2onnx(model, onnx_path, voxel_size):
    img = torch.randn((1, 1, voxel_size, voxel_size, voxel_size), device='cuda:0', dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            img,
            onnx_path,
            input_names=['input'],
            output_names=['output'],
            export_params=True,
            keep_initializers_as_inputs=False,
            verbose=False,
            opset_version=14)
    print('done')


if __name__ == "__main__":
    voxel_size = 128
    test_voxel = torch.randn(2, 1, voxel_size, voxel_size, voxel_size).cuda() # [B, C, D, H, W]
    model = P3D_ResUNet18(in_channels=1, n_classes=5, base_c=4).cuda()
    output = model(test_voxel)
    print("Output shape:", output.shape)

    # export2onnx(model, 'projects/pcd_seg/results/p3dunet.onnx', voxel_size)
    print('done')