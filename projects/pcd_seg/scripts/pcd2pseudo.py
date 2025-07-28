import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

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

    cv2.imwrite('projects/pcd_seg/results/8_1.png', img)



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

def exp_rangeview():
    from mmseg.datasets.pipelines.loading import pcd2img_corrected
    from projects.pcd_seg.scripts.test_rangeview import livox2RDF
    pcd_path = 'projects/pcd_seg/dataset/debug/RDF/scene1000_lidar0.txt'
    img_name = os.path.basename(pcd_path).split('.')[0]

    data = np.loadtxt(pcd_path)
    pcd = data[:,:3]
    labels = data[:,3]
    label_map_dict = {3:0, 4:3, 5:0}
    for key in label_map_dict.keys():
        labels[labels == key] = label_map_dict[key]
    range_view_image, mask = pcd2img_corrected(pcd, labels)

    distance_img = range_view_image[:, :, 0]
    img_x = range_view_image[:,:,1]
    img_y = range_view_image[:,:,2]
    img_z = range_view_image[:,:,3]


    canvas = np.zeros((500, 500*4, 3), dtype=np.uint8)
    canvas.fill(255)  # 白色背景

    # 添加主标题
    cv2.putText(canvas, "Range-View Projection", 
                (150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)

    # 1. 可视化距离通道
    # 将距离图像转换为彩色图 (jet colormap)
    distance_img_color = cv2.applyColorMap(
        cv2.normalize(distance_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U), 
        cv2.COLORMAP_JET
    )

    # 调整大小以适应画布
    distance_img_resized = cv2.resize(distance_img_color, (400, 400))
    canvas[100:500, 50:450] = distance_img_resized

    # 添加子标题
    # cv2.putText(canvas, "Range-View Projection (Distance Channel)", 
    #             (150, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    mask = cv2.applyColorMap(
        cv2.normalize(mask, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U), 
        cv2.COLORMAP_INFERNO
    )

    # 调整大小以适应画布
    mask_resized = cv2.resize(mask, (400, 400))
    canvas[100:500, 550:950] = mask_resized

    # 2. 可视化xyz通道
    img_x_color = cv2.applyColorMap(
        cv2.normalize(img_x, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U), 
        cv2.COLORMAP_JET
    )
    img_x_resized = cv2.resize(img_x_color, (400, 400))
    canvas[100:500, 1050:1450] = img_x_resized

    # 可视化z通道
    img_z_color = cv2.applyColorMap(
        cv2.normalize(img_z, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U), 
        cv2.COLORMAP_JET
    )
    img_z_resized = cv2.resize(img_z_color, (400, 400))
    canvas[100:500, 1550:1950] = img_z_resized

    cv2.imwrite(f'projects/pcd_seg/results/distance_img_color/{img_name}.jpg', canvas)



if __name__ == "__main__":
    # pcd_voxelization()
    # tmp()
    # pcd2img()
    # pcd2img_corrected()
    exp_rangeview()
