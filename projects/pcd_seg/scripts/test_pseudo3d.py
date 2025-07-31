import torch
import torch.nn as nn
import torch.nn.functional as F


class Pseudo3DConvBlock(nn.Module):
    """
    伪3D卷积模块
    输入: [B, C_in, D, H, W]
    输出: [B, C_out, D, H, W]
    """
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        padding = kernel_size // 2

        self.conv = nn.Conv2d(in_channels, out_channels,kernel_size=1)

        # Step 1: XY平面卷积
        self.conv_xy = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, groups=out_channels)
        self.bn1 = nn.BatchNorm2d(out_channels) # BatchNorm2d在reshape后可用
        
        # Step 2: XZ平面卷积
        self.conv_xz = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, groups=out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # x shape: [B, C, D, H, W]
        b, c, d, h, w = x.shape

        x = x.permute(0, 2, 1, 3, 4) # -> [B, D, C, H, W]
        x = x.reshape(b * d, c, h, w)
        x = self.conv(x) # [B*D, C_out, H, W]

        # --- Step 1: XY Convolution ---
        # Reshape to treat D as part of the batch dimension
        # x_xy = x.permute(0, 2, 1, 3, 4) # -> [B, D, C, H, W]
        # x_xy = x.reshape(b * d, self.out_channels, h, w)
        
        x_xy = self.conv_xy(x)
        x_xy = F.relu(self.bn1(x_xy), inplace=True)
        
        # Reshape back
        x_xy = x_xy.view(b, d, self.out_channels, h, w)
        x_xy = x_xy.permute(0, 2, 1, 3, 4) # -> [B, C_out, D, H, W]
        
        # --- Step 2: XZ Convolution ---
        # x_xy is the input for this step, shape [B, C_out, D, H, W]
        b, c_out, d, h, w = x_xy.shape
        
        # Permute and reshape to treat H as part of the batch dimension
        x_xz = x_xy.permute(0, 3, 1, 2, 4) # -> [B, H, C_out, D, W]
        x_xz = x_xz.reshape(b * h, c_out, d, w)

        x_xz = self.conv_xz(x_xz)
        x_xz = F.relu(self.bn2(x_xz), inplace=True)
        
        # Reshape and permute back
        x_xz = x_xz.view(b, h, self.out_channels, d, w)
        x_xz = x_xz.permute(0, 2, 3, 1, 4) # -> [B, C_out, D, H, W]
        
        return x_xz

class PointwiseConv(nn.Module):
    """
    模拟1x1x1的3D卷积。这对于Bottleneck结构至关重要。
    它就是一个在Reshaped张量上操作的2D 1x1卷积。
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        # x shape: [B, C, D, H, W]
        b, c, d, h, w = x.shape
        x_reshaped = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        x_reshaped = self.conv(x_reshaped)
        x_out = x_reshaped.view(b, d, -1, h, w).permute(0, 2, 1, 3, 4)
        return x_out

class P3DResNetBasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride_3d=(1,1,1)):
        super().__init__()
        # stride_3d = (stride_d, stride_h, stride_w)
        # 注意：我们的下采样在Block外部的Pooling层完成，所以这里的stride通常是1
        # 但我们保留stride参数以备将来扩展，并用于shortcut的维度匹配
        
        self.conv1 = Pseudo3DConvBlock(in_channels, out_channels, kernel_size=3)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Pseudo3DConvBlock(out_channels, out_channels, kernel_size=3)

        self.shortcut = nn.Sequential()
        if stride_3d != (1, 1, 1) or in_channels != out_channels:
            # 使用1x1x1卷积(PointwiseConv)来匹配维度和步长
            # pooling层会处理stride, shortcut这里仅匹配通道数
            self.shortcut = PointwiseConv(in_channels, out_channels)

    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.conv2(out)
        
        out += identity
        out = self.relu(out)
        
        return out

class Down(nn.Module):
    """
    Encoder中的下采样模块
    先进行伪3D卷积，然后使用两次正交的MaxPool2d进行下采样。
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_block = Pseudo3DConvBlock(in_channels, out_channels)
        
        # 池化层1: 在 H 和 W 维度上进行2x2池化
        self.pool_hw = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # 池化层2: 在 D 维度上进行大小为2的池化。
        # 我们通过在(D, W)平面上使用(2, 1)的核来实现，这样只压缩D维度。
        self.pool_d = nn.MaxPool2d(kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))

    def forward(self, x):
        """
        x 的形状: (B, C, D, H, W)
        """
        # 1. 卷积，得到用于skip connection的特征
        skip_feature = self.conv_block(x)
        
        B, C_out, D, H, W = skip_feature.shape

        # --- 第一次池化: 在HW平面 (XY平面) ---
        # (B, C, D, H, W) -> (B*D, C, H, W)
        pooled_res = skip_feature.permute(0, 2, 1, 3, 4).reshape(B * D, C_out, H, W)
        pooled_res = self.pool_hw(pooled_res) # -> (B*D, C_out, H/2, W/2)
        
        # 恢复形状
        H_new, W_new = pooled_res.shape[2], pooled_res.shape[3]
        # -> (B, D, C, H/2, W/2)
        pooled_res = pooled_res.view(B, D, C_out, H_new, W_new)
        
        # --- 第二次池化: 在D维度 (使用XZ或YZ平面) ---
        # 我们需要将D维度放到最后两维之一，同时保持W_new不被再次池化
        pooled_res = pooled_res.permute(0, 3, 2, 1, 4) # -> (B, H_new, C, D, W_new)
        # 变形以应用2D池化 -> (B * H_new, C, D, W_new)
        B_reshaped_size = B * H_new
        pooled_res = pooled_res.reshape(B_reshaped_size, C_out, D, W_new)
        
        # 使用 pool_d，核是(2,1)，只压缩D维度
        pooled_res = self.pool_d(pooled_res) # -> (B * H_new, C, D/2, W_new)
        
        D_new = pooled_res.shape[2]
        down_x = pooled_res.view(B, H_new, C_out, D_new, W_new)
        
        # # 最终permute回标准顺序 (B, C, D, H, W)
        down_x = down_x.permute(0, 2, 3, 1, 4) # (B, C, D/2, H/2, W/2)

        return skip_feature, down_x


class Up(nn.Module):
    """
    Decoder中的上采样模块。
    使用两次正交的ConvTranspose2d进行3D上采样，然后与skip connection拼接。
    """
    def __init__(self, low_in_channels, high_in_channels, out_channels):
        super().__init__()
        # 上采样层1: 在 H 和 W 维度上进行2x2上采样
        self.up_hw = nn.ConvTranspose2d(low_in_channels, low_in_channels // 2, kernel_size=2, stride=2)
        
        # 上采样层2: 在 D 维度上进行大小为2的上采样
        # 注意：这里的输入通道是 up_hw 的输出通道
        # 我们用 (2, 1) 的核来只放大第一个维度 (D)
        self.up_d = nn.ConvTranspose2d(low_in_channels // 2, low_in_channels // 2, kernel_size=(2, 1), stride=(2, 1))
        
        # 卷积块：输入通道是上采样后的通道(in_channels//2) + skip connection的通道(in_channels//2)
        self.conv = Pseudo3DConvBlock(low_in_channels // 2 + high_in_channels, out_channels)

    def forward(self, x, skip_feature):
        """
        x: 来自上一层decoder的低分辨率特征 (B, C_in, D, H, W)
        skip_feature: 来自对应encoder层的高分辨率特征 (B, C_in/2, D*2, H*2, W*2)
        """
        B_x, C_in, D_x, H_x, W_x = x.shape
        
        # --- 第一次上采样: 在HW平面 (XY平面) ---
        # (B, C_in, D, H, W) -> (B*D, C_in, H, W)
        up_res = x.permute(0, 2, 1, 3, 4).reshape(B_x * D_x, C_in, H_x, W_x)
        up_res = self.up_hw(up_res) # -> (B*D, C_in/2, H*2, W*2)
        
        # 恢复形状
        H_new, W_new = up_res.shape[2], up_res.shape[3]
        C_mid = up_res.shape[1] # C_in // 2
        # -> (B, D, C_in/2, H*2, W*2)
        up_res = up_res.view(B_x, D_x, C_mid, H_new, W_new)
        
        # --- 第二次上采样: 在D维度 (使用XZ或YZ平面) ---
        # (B, D, C_mid, H_new, W_new) -> (B*H_new, C_mid, D, W_new)
        up_res = up_res.permute(0, 3, 2, 1, 4).reshape(B_x * H_new, C_mid, D_x, W_new)
        up_res = self.up_d(up_res) # -> (B*H_new, C_mid, D*2, W_new)

        # 恢复形状 (B, H_new, C_mid, D_new, W_new)
        D_new = up_res.shape[2]
        up_res = up_res.view(B_x, H_new, C_mid, D_new, W_new)

        # permute回标准顺序 (B, C_mid, D_new, H_new, W_new)
        up_res = up_res.permute(0, 2, 3, 1, 4)

        x = torch.cat([up_res, skip_feature], dim=1)
        
        return self.conv(x)

class P3DUnet(nn.Module):
    def __init__(self, in_channels, n_classes, base_c=32):
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes

        # Encoder
        self.inc = Pseudo3DConvBlock(in_channels, base_c, kernel_size=7)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        
        # Bottleneck
        self.bottleneck = Pseudo3DConvBlock(base_c * 8, base_c * 8)

        # Decoder
        self.up1 = Up(low_in_channels=base_c * 8, high_in_channels=base_c * 8, out_channels=base_c * 4)
        self.up2 = Up(low_in_channels=base_c * 4, high_in_channels=base_c * 4, out_channels=base_c * 2)
        self.up3 = Up(low_in_channels=base_c * 2, high_in_channels=base_c * 2, out_channels=base_c * 2)
        
        # Final Layer
        self.final_conv = nn.Conv3d(base_c * 2, n_classes, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        # Encoder
        x1_skip, x = self.down1(self.inc(x))
        x2_skip, x = self.down2(x)
        x3_skip, x = self.down3(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder
        x = self.up1(x, x3_skip)
        x = self.up2(x, x2_skip)
        x = self.up3(x, x1_skip)
        
        logits = self.final_conv(x)
        return logits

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

def test_down_module():
    # export the down module to onnx
    module = Down(1,1).cuda()
    random_input = torch.randn((1, 1, 64, 64, 64), device='cuda:0', dtype=torch.float32)
    module(random_input)
    export2onnx(module, 'projects/pcd_seg/results/down.onnx', 64)

if __name__ == '__main__':
    test_voxel = torch.randn(4, 1, 64, 64, 64).cuda() # [B, C, D, H, W]

    model = P3DUnet(in_channels=1, n_classes=4, base_c=8).cuda()
    
    print("Input shape:", test_voxel.shape)
    output = model(test_voxel)
    print("Output shape:", output.shape)

    export2onnx(model, 'projects/pcd_seg/results/p3dunet.onnx', 64)

    # test_down_module()