import pdb
import numpy as np
import cv2
import os
import mmcv
from typing import DefaultDict
from tqdm import tqdm
import torch
import onnxruntime as ort
from glob import glob
import tensorflow as tf

PALETTE = [
    [255, 0, 0],  # 蓝色 背景
    [0, 255, 0],  # 绿色 吊物
    [0, 0, 255],  # 红色 吊臂
    [255, 255, 0],  # 黄色 人
    [128, 0, 128],  # 紫色 吊绳
    [0, 255, 255],  # 青色 牵引绳
    [0, 0, 0]
]


def get_rotation_mat(axis='x', angles=[0]):
    if isinstance(angles, float):
        angles = [angles]

    assert (len(axis) == len(angles))

    R = np.eye(3)
    for ax, angle in zip(axis, angles):
        _R = {
            'x': get_rotation_mat_x,
            'y': get_rotation_mat_y,
            'z': get_rotation_mat_z
        }[ax](
            angle)

        R = R @ _R

    return R


def get_rotation_mat_x(theta):
    return np.array([[1, 0, 0], [0, np.cos(theta),
                                 np.sin(theta)],
                     [0, -np.sin(theta), np.cos(theta)]])


def get_rotation_mat_y(theta):
    return np.array([[np.cos(theta), 0, -np.sin(theta)], [0, 1, 0],
                     [np.sin(theta), 0, np.cos(theta)]])


def get_rotation_mat_z(theta):
    return np.array([[np.cos(theta), np.sin(theta), 0],
                     [-np.sin(theta), np.cos(theta), 0], [0, 0, 1]])


def load_onnx_model(model_path):
    ort_session = ort.InferenceSession(model_path,providers=['CUDAExecutionProvider'])
    return ort_session


def infer_segmodel_onnx(ort_session, input_data):
    output_name = ort_session.get_outputs()[0].name
    result = ort_session.run([output_name],
                             {ort_session.get_inputs()[0].name: input_data})
    pred_logit = result[0][0]

    return pred_logit


def transform_occupancy(pcd,
                        resolution,
                        ignore_label,
                        img_padding,
                        return_valid_coords=False):
    voxel_grid = np.full((resolution, resolution, resolution), img_padding,
                         np.float32)
    voxel_mask = np.full((resolution, resolution, resolution),
                         ignore_label,
                         dtype=np.uint8)
    xmin, ymin, zmin, _ = pcd.min(axis=0)
    xmax, ymax, zmax, _ = pcd.max(axis=0)

    # 计算坐标映射
    coordx = ((resolution - 1) * (pcd[:, 0] - xmin) /
              (xmax - xmin)).round().astype(np.int32)
    coordy = ((resolution - 1) * (pcd[:, 1] - ymin) /
              (ymax - ymin)).round().astype(np.int32)
    coordz = ((resolution - 1) * (pcd[:, 2] - zmin) /
              (zmax - zmin)).round().astype(np.int32)
    # valid_mask = np.logical_and(
    #     np.abs(coordx) < resolution,
    #     np.abs(coordy) < resolution)
    valid_coords = np.column_stack((coordx, coordy, coordz))
    # valid_coords = np.column_stack((coordz, coordy, coordx))

    # valid_pts = pcd[valid_mask]
    coord_tuples = [tuple(coord) for coord in valid_coords]
    # 使用NumPy的数组索引和切片一次性设置所有坐标
    voxel_grid[tuple(zip(*coord_tuples))] = 1
    voxel_mask[tuple(zip(*coord_tuples))] = pcd[:, 3]
    # print(t2 - t1, t3 - t2)
    if return_valid_coords:
        return voxel_grid, voxel_mask, coord_tuples
    return voxel_grid, voxel_mask


def infer_tflite_model(interpreter, input_data):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    interpreter.set_tensor(input_details[0]['index'], input_data)

    # 进行推理
    interpreter.invoke()

    # 获取输出张量的数据
    output_data = interpreter.get_tensor(output_details[0]['index'])
    return output_data[0]


def pred_occupancy(model,
                   infer_mode,
                   test_files,
                   save_folder,
                   pseudo_view,
                   is_livox=True,
                   num_classes=6):
    assert pseudo_view in ['xz', 'xy', 'yz']
    assert infer_mode in ['mmseg', 'onnx', 'tflite', 'tflite_woUP']
    mmcv.mkdir_or_exist(save_folder)
    for pcd_path in tqdm(test_files):
        pcd_file = os.path.basename(pcd_path)
        pcd = np.loadtxt(pcd_path)[:, :3]
        if is_livox:
            pcd_mask = pcd[:, 0] > 1
            pcd = pcd[pcd_mask]
            R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
            pcd = pcd.dot(R.T)

        # select pts in range
        diaobi_end_idx = np.argmin(pcd[:, 1])
        diaobi_end_kp = pcd[diaobi_end_idx]
        mask = np.linalg.norm(
            pcd[:, 0:3:2] - diaobi_end_kp[0:3:2], axis=1) < 20
        pcd = pcd[mask]

        if pseudo_view == 'xz':
            R = get_rotation_mat_x(-np.pi / 2)
            pcd[:, :3] = pcd[:, :3] @ R.T
        elif pseudo_view == 'yz':  # 倾斜视角
            r_y = 0
            r_x = -np.pi / 4
            R = get_rotation_mat(axis='y', angles=[r_y])
            pcd[:, :3] = pcd[:, :3] @ R.T
            R = get_rotation_mat(axis='x', angles=[r_x])
            pcd[:, :3] = pcd[:, :3] @ R.T

        padding = np.zeros((len(pcd), 1))
        pcd = np.concatenate([pcd, padding], 1)
        img, _, coord_tuples = transform_occupancy(
            pcd=pcd,
            resolution=224,
            ignore_label=6,
            img_padding=0,
            return_valid_coords=True)
        if infer_mode == 'mmseg':
            input_data = np.transpose(img[None, ...], axes=[0, 3, 1, 2])
            input_data = torch.tensor(
                input_data, device='cuda', dtype=torch.float32)
            with torch.no_grad():
                pred_mask = model.forward_dummy(
                    input_data)[0].detach().cpu().numpy()

        elif infer_mode == 'onnx':
            input_data = np.transpose(img[None, ...], axes=[0, 3, 1, 2])
            pred_mask = infer_segmodel_onnx(
                ort_session=model, input_data=input_data)
        elif infer_mode == 'tflite' or infer_mode == 'tflite_woUP':
            input_data = np.transpose(img[None, ...], axes=[0, 3, 1, 2])
            pred_mask = infer_tflite_model(model, input_data)
        if infer_mode == 'tflite_woUP':
            pred_mask = np.transpose(pred_mask, (1, 2, 0))
            pred_mask = pred_mask.reshape(56, 56, 224, 6)
            pred_mask = np.argmax(pred_mask, -1)
        else:
            pred_mask = np.argmax(pred_mask, 0)
            pred_mask = pred_mask.reshape(224, 224, 224)

        # 将忽略类转至背景
        pred_mask[pred_mask == num_classes - 1] = 0

        # grid->pcd
        i, j, k = tuple(zip(*coord_tuples))
        if infer_mode == 'tflite_woUP':
            i = np.asarray(i) // 4
            j = np.asarray(j) // 4
        pred_labels = pred_mask[i, j, k]
        pred_pcd = np.concatenate([pcd[:, :3], pred_labels.reshape(-1, 1)], 1)

        if pseudo_view == 'xz':
            R = get_rotation_mat_x(np.pi / 2)
            pred_pcd[:, :3] = pred_pcd[:, :3] @ R.T
        elif pseudo_view == 'yz':  # 倾斜视角
            r_y = 0
            r_x = np.pi / 4
            R = get_rotation_mat(axis='y', angles=[r_y])
            pred_pcd[:, :3] = pred_pcd[:, :3] @ R.T
            R = get_rotation_mat(axis='x', angles=[r_x])
            pred_pcd[:, :3] = pred_pcd[:, :3] @ R.T
        np.savetxt(os.path.join(save_folder, pcd_file), pred_pcd)


def load_tflite_model(model_path):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


if __name__ == "__main__":

    # pcd_folder = 'projects/pcd_seg/dataset/test_livox/1bag'
    # test_files = glob(os.path.join(pcd_folder, '*txt'))
    test_files = ['projects/pcd_seg/dataset/test_livox/LIDAR_AVIA/merged_noground/202311181020.txt']

    save_folder = 'work_dirs/pcd/V000_occupancy_viewyz_focal_ft_QAT_nearest/results/tflite_woUP/lixov'
    mmcv.mkdir_or_exist(save_folder)

    device = 'cuda:0'
    resolution = 224
    fov = 70.4
    infer_mode = 'tflite_woUP'

    onnx_file = 'work_dirs/pcd/V000_occupancy_viewyz_focal_ft_QAT_nearest/occupancy_viewyz_focal.onnx'
    tflite_file = 'work_dirs/pcd/V000_occupancy_viewyz_focal_ft_QAT_nearest/qat_int8_woUp.tflite'
    # model = load_onnx_model(onnx_file)

    if infer_mode == 'onnx':
        model = load_onnx_model(onnx_file)
    elif infer_mode == 'tflite' or infer_mode == 'tflite_woUP':
        model = load_tflite_model(tflite_file)

    pred_occupancy(
        model=model,
        infer_mode=infer_mode,
        test_files=test_files,
        save_folder=save_folder,
        pseudo_view='yz',
        is_livox=True)