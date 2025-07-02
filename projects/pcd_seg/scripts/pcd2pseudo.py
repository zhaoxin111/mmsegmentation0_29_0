import numpy as np
import cv2

import time

import torch

PALETTE = [
    [255, 0, 0],  # 蓝色 背景
    [0, 255, 0],  # 绿色 吊物
    [0, 0, 255],  # 红色 吊臂
    [255, 255, 0],  # 黄色 人
    [128, 0, 128],  # 紫色 吊绳
    [0, 255, 255],  # 青色 牵引绳
    [0, 0, 0]
]


def pcd2img():
    pcd_path = 'projects/pcd_seg/dataset/test_livox/1bag_notAlign/8_1.txt'
    pcd = np.loadtxt(pcd_path)
    pcd = pcd[pcd[:, 0] > 2]
    pts = pcd[:, :3]
    img_h = 224
    img_w = 512
    fov = np.deg2rad(70.4)
    img = np.zeros((img_h, img_w, 3), dtype=np.uint8)

    u = (0.5 * img_w * (1 - np.arctan(pts[:, 1] / pts[:, 0]) / fov)).astype(
        np.int32)
    distance = np.linalg.norm(pts, axis=1)
    v = ((1 - (np.arcsin(pts[:, 2] / distance) + fov / 2) / fov) *
         img_h).astype(np.int32)
    img[v, u] = 255

    cv2.imwrite('projects/pcd_seg/results/pseudo.png', img)


def pcd_voxelization():
    from mmseg.datasets.pipelines.loading import transform_occupancy
    pcd_path = '/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/low_diaowu/lidar/scene721_lidar1.txt'
    pcd = np.loadtxt(pcd_path)
    print(len(pcd))
    # pcd = pcd[pcd[:, 0] > 2]

    for _ in range(20):
        # t1 = time.time()
        grid, mask = transform_occupancy(pcd, 224, 6, 0)
        # print(time.time() - t1)
    # 找到grid中值为1的索引
    i, j, k = np.where(grid == 1)

    # 使用索引创建pts数组
    pts = np.column_stack([i, j, k, mask[i, j, k]])
    # np.savetxt('tmp.txt', pts)
    print()


def tmp():
    seg_logit = torch.randn((4, 224, 224, 224)).cuda()
    model = torch.nn.Conv2d(224, 64, 3, 2, 1).cuda()
    for _ in range(10):
        t1 = time.time()
        model(seg_logit)
        print(time.time() - t1)


if __name__ == "__main__":
    pcd_voxelization()
    # tmp()
