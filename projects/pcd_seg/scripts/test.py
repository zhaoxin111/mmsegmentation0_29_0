from mmseg.apis import inference_segmentor, init_segmentor, show_result_pyplot
import pdb
import numpy as np
import cv2
import os
import mmcv
from typing import DefaultDict
from tqdm import tqdm
import torch
import onnxruntime as ort
import tensorflow as tf
from glob import glob
from mmseg.core.hook.qat_hook import _prepare_qat_model
from mmcv.runner import load_checkpoint
from scipy.spatial import KDTree
import time

PALETTE = [
    [255, 0, 0],  # 蓝色 背景
    [0, 255, 0],  # 绿色 吊物
    [0, 0, 255],  # 红色 吊臂
    [255, 255, 0],  # 黄色 人
    [128, 0, 128],  # 紫色 吊绳
    [0, 255, 255],  # 青色 牵引绳
    [0, 0, 0]
]


def pcd2img(pcd, img_padding=0):
    img = np.full((resolution, resolution, 3), img_padding, dtype=np.float32)
    pcd = pcd[pcd[:, 2] != 0]
    xmin, ymin = pcd.min(axis=0)[:2]
    xmax, ymax = pcd.max(axis=0)[:2]

    # 计算坐标映射
    coordx = ((resolution - 1) * (pcd[:, 0] - xmin) /
              (xmax - xmin)).round().astype(np.int32)
    coordy = ((resolution - 1) * (pcd[:, 1] - ymin) /
              (ymax - ymin)).round().astype(np.int32)
    valid_mask = np.logical_and(
        np.abs(coordx) < resolution,
        np.abs(coordy) < resolution)
    valid_coords = np.column_stack((coordx[valid_mask], coordy[valid_mask]))

    valid_pts = pcd[valid_mask]
    img[valid_coords[:, 1], valid_coords[:, 0]] = valid_pts[:, :3]
    return img


def img2pcd(pcd, pred_mask):
    xmin, ymin = pcd.min(axis=0)[:2]
    xmax, ymax = pcd.max(axis=0)[:2]
    pcd_label = []

    # 计算坐标映射
    coordx = ((resolution - 1) * (pcd[:, 0] - xmin) /
              (xmax - xmin)).round().astype(np.int32)
    coordy = ((resolution - 1) * (pcd[:, 1] - ymin) /
              (ymax - ymin)).round().astype(np.int32)
    valid_mask = np.logical_and(
        np.abs(coordx) < resolution,
        np.abs(coordy) < resolution)
    valid_coords = np.column_stack((coordx[valid_mask], coordy[valid_mask]))

    # coord = np.around(resolution / 2 / np.tan(np.deg2rad(70.4 / 2)) *
    #                   pcd[:, :2] / pcd[:, 2:3] + resolution / 2).astype(
    #                       np.int32)
    # valid_mask = np.logical_and(
    #     np.abs(coord[:, 0].astype(np.int64)) < resolution,
    #     np.abs(coord[:, 1].astype(np.int64)) < resolution)
    # valid_coords = coord[valid_mask]

    pcd_label = pred_mask[valid_coords[:, 1], valid_coords[:, 0]]
    pcd_label = np.asarray(pcd_label).reshape(-1, 1)
    pcd = np.concatenate([pcd[valid_mask, :3], pcd_label], 1)
    return pcd


def pred_val():
    file_name = 'scene254_lidar5'
    img_path = f'/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pseudo_data/pcd4_new1/imgs/{file_name}.npy'
    pcd_file = f'/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd4/lidar/{file_name}.txt'
    out_pcd_file = f'work_dirs/pcd/hrv2w18sFCN_new1/results/{file_name}.txt'
    out_mask_file = f'work_dirs/pcd/hrv2w18sFCN_new1/results/{file_name}.png'

    result = inference_segmentor(model, img_path)
    pred_mask = result[0]
    h, w = pred_mask.shape[:2]
    pred_vis_mask = np.zeros((h, w, 3), dtype=np.uint8)
    # pdb.set_trace()
    # pred_mask_n3 = pred_mask.reshape(-1)
    for i, color in enumerate(PALETTE):
        pred_vis_mask[pred_mask == i] = color

    cv2.imwrite(out_mask_file, pred_vis_mask.reshape(h, w, 3))

    pcd = np.loadtxt(pcd_file)
    pcd_label = []
    xmin, ymin, zmin, _ = pcd.min(axis=0)
    xmax, ymax, zmax, _ = pcd.max(axis=0)
    for pt in pcd:
        # coord = np.around(resolution / 2 / np.tan(np.deg2rad(fov / 2)) * pt[:2] /
        #                   pt[2] + resolution / 2).astype(np.int32)
        coordx = round((resolution - 1) * (pt[0] - xmin) / (xmax - xmin))
        coordy = round((resolution - 1) * (pt[1] - ymin) / (ymax - ymin))
        coord = np.array([coordx, coordy], dtype=np.int32)
        if (abs(coord.astype(np.int64)) >= resolution).any():
            continue
        label = pred_mask[coord[1], coord[0]]
        pcd_label.append(label)
    pcd_label = np.asarray(pcd_label).reshape(-1, 1)
    pcd = np.concatenate([pcd[:, :3], pcd_label], 1)
    np.savetxt(out_pcd_file, pcd)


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


def transform_pseudoPCD_xyz_deltaxyz(img,
                                     in_channels=6,
                                     fill_value=-1,
                                     img_padding=0):
    """将xyz转换为xyz+xyz与中心点的偏移

    Args:
        img (_type_): _description_
        in_channels (int, optional): _description_. Defaults to 6.
        fill_value (int, optional): _description_. Defaults to -1.
        img_padding (int, optional): _description_. Defaults to 0.

    Returns:
        _type_: _description_
    """
    img_shape = list(img.shape)
    new_img = np.full(
        shape=img_shape[:2] + [in_channels],
        fill_value=fill_value,
        dtype=np.float32)
    new_img = new_img.reshape(-1, in_channels)
    # norm
    img = img.reshape(-1, 3)
    valid_mask = np.sum(img, axis=-1) != img_padding * img_shape[2]
    mean = np.mean(img[valid_mask], axis=0)
    offset = img[valid_mask] - mean
    new_img[valid_mask] = np.concatenate([img[valid_mask], offset], 1)
    new_img = new_img.reshape(img_shape[:2] + [in_channels])
    return new_img


def transform_pseudoPCD_deltaxyz_distance(img,
                                          in_channels=4,
                                          fill_value=-1,
                                          img_padding=0):
    """将xyz转换为xyz与中心点的偏移+点与中心点距离

    Args:
        img (_type_): _description_
        in_channels (int, optional): _description_. Defaults to 6.
        fill_value (int, optional): _description_. Defaults to -1.
        img_padding (int, optional): _description_. Defaults to 0.

    Returns:
        _type_: _description_
    """
    img_shape = list(img.shape)
    new_img = np.full(
        shape=img_shape[:2] + [in_channels],
        fill_value=fill_value,
        dtype=np.float32)
    new_img = new_img.reshape(-1, in_channels)
    # norm
    img = img.reshape(-1, 3)
    valid_mask = np.sum(img, axis=-1) != img_padding * img_shape[2]
    # import pdb
    # pdb.set_trace()
    mean = np.mean(img[valid_mask], axis=0)
    offset = img[valid_mask] - mean
    distance = np.linalg.norm(offset, axis=1).reshape(-1, 1)
    new_img[valid_mask] = np.concatenate([offset, distance], 1)
    new_img = new_img.reshape(img_shape[:2] + [in_channels])
    return new_img


def load_onnx_model(model_path):
    ort_session = ort.InferenceSession(model_path)
    return ort_session


def load_rknn_model():
    pass


def load_tflite_model(model_path):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def infer_tflite_model(interpreter, input_data):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    interpreter.set_tensor(input_details[0]['index'], input_data)

    # 进行推理
    interpreter.invoke()

    # 获取输出张量的数据
    output_data = interpreter.get_tensor(output_details[0]['index'])
    return output_data[0]


def load_regen_model():
    from projects.pcd_seg.regen_hrw18_occupancy.encoderdecoder_occupancy_q import QEncoderDecoder_occupancy
    ckpt_path = 'projects/pcd_seg/regen_hrw18_occupancy/encoderdecoder_occupancy_q.pth'
    model = QEncoderDecoder_occupancy()
    model.load_state_dict(torch.load(ckpt_path, 'cpu'))
    model.eval()
    return model.cuda()


def infer_segmodel_onnx(ort_session, input_data):
    output_name = ort_session.get_outputs()[0].name
    result = ort_session.run([output_name],
                             {ort_session.get_inputs()[0].name: input_data})
    pred_logit = result[0][0]

    return pred_logit


def pred_livox(model, is_onnx, pcd_folder, save_folder, pseudo_view):
    assert pseudo_view in ['xy', 'xz', 'yz']
    mmcv.mkdir_or_exist(save_folder)
    for pcd_file in tqdm(os.listdir(pcd_folder)):
        pcd_path = os.path.join(pcd_folder, pcd_file)
        pcd = np.loadtxt(pcd_path)[:, :3]
        pcd_mask = pcd[:, 0] > 1
        pcd = pcd[pcd_mask]
        R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
        pcd = pcd.dot(R.T)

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
        img = pcd2img(pcd)

        img = transform_pseudoPCD_deltaxyz_distance(
            img, in_channels=4, fill_value=-1, img_padding=0)
        if not is_onnx:
            result = inference_segmentor(model, img)
            pred_mask = result[0]
        else:
            input_data = np.transpose(img[None, ...], axes=[0, 3, 1, 2])

            pred_mask = infer_segmodel_onnx(
                ort_session=model, input_data=input_data)
            pred_mask = np.argmax(pred_mask, axis=0)
        pred_pcd = img2pcd(pcd, pred_mask)
        np.savetxt(os.path.join(save_folder, pcd_file), pred_pcd)

        h, w = pred_mask.shape[:2]
        pred_vis_mask = np.zeros((h, w, 3), dtype=np.uint8)
        for i, color in enumerate(PALETTE):
            pred_vis_mask[pred_mask == i] = color
        valid_pcd = img[..., 0] != -1
        pred_vis_mask[~valid_pcd] = 0
        out_mask_file = os.path.join(save_folder,
                                     pcd_file.replace('txt', 'jpg'))
        cv2.imwrite(out_mask_file, pred_vis_mask.reshape(h, w, 3))


def transform_occupancy_woKR(pcd,
                             resolution,
                             ignore_label,
                             img_padding,
                             return_valid_coords=False):
    """将点云映射至cube,woKR表示woth keep ratio,该映射可能造成形变

    Args:
        pcd (_type_): _description_
        resolution (_type_): _description_
        ignore_label (_type_): _description_
        img_padding (_type_): _description_
        return_valid_coords (bool, optional): _description_. Defaults to False.

    Returns:
        _type_: _description_
    """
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
    # valid_pts = pcd[valid_mask]
    coord_tuples = [tuple(coord) for coord in valid_coords]
    # 使用NumPy的数组索引和切片一次性设置所有坐标
    voxel_grid[tuple(zip(*coord_tuples))] = 1
    voxel_mask[tuple(zip(*coord_tuples))] = pcd[:, 3]
    # print(t2 - t1, t3 - t2)
    if return_valid_coords:
        return voxel_grid, voxel_mask, coord_tuples
    return voxel_grid, voxel_mask


def transform_occupancy_specify(pcd,
                                resolution,
                                ignore_label,
                                img_padding,
                                return_valid_coords=False,
                                is_traing=False,
                                y_range=[],
                                diaobi_center=[],
                                r=20):
    voxel_grid = np.full((resolution, resolution, resolution), img_padding,
                         np.float32)
    voxel_mask = np.full((resolution, resolution, resolution),
                         ignore_label,
                         dtype=np.uint8)
    diaobi_center = np.array(diaobi_center)
    ymin, ymax = y_range[0], y_range[1]

    xmin = diaobi_center[0] - r
    xmax = diaobi_center[0] + r
    zmin = diaobi_center[2] - r
    zmax = diaobi_center[2] + r

    # 计算坐标映射
    coordx = ((resolution - 1) * (pcd[:, 0] - xmin) /
              (xmax - xmin)).round().astype(np.int32)
    coordy = ((resolution - 1) * (pcd[:, 1] - ymin) /
              (ymax - ymin)).round().astype(np.int32)
    coordz = ((resolution - 1) * (pcd[:, 2] - zmin) /
              (zmax - zmin)).round().astype(np.int32)
    valid_x = np.logical_and(coordx >= 0, coordx < resolution)
    valid_y = np.logical_and(coordy >= 0, coordy < resolution)
    valid_z = np.logical_and(coordz >= 0, coordz < resolution)
    valid_mask = np.logical_and(np.logical_and(valid_x, valid_y), valid_z)

    valid_coords = np.column_stack((coordx, coordy, coordz))[valid_mask]
    # valid_coords = np.column_stack((coordz, coordy, coordx))[valid_mask]
    pcd = pcd[valid_mask]
    if len(pcd) == 0:
        return voxel_grid, voxel_mask
    coord_tuples = [tuple(coord) for coord in valid_coords]
    # 使用NumPy的数组索引和切片一次性设置所有坐标
    voxel_grid[tuple(zip(*coord_tuples))] = 1
    voxel_mask[tuple(zip(*coord_tuples))] = pcd[:, 3]
    if return_valid_coords:
        return voxel_grid, voxel_mask, coord_tuples, valid_mask
    return voxel_grid, voxel_mask


def pred_occupancy(model,
                   infer_mode,
                   test_files,
                   save_folder,
                   pseudo_view,
                   is_livox=True,
                   from_loading=False,
                   num_classes=6,
                   filter_pcd_range=False):
    assert pseudo_view in ['xz', 'xy', 'yz']
    assert infer_mode in [
        'mmseg', 'onnx', 'tflite', 'mmseg_QAT', 'tflite_woUP'
    ]
    mmcv.mkdir_or_exist(save_folder)
    for pcd_path in tqdm(test_files):
        pcd_file = os.path.basename(pcd_path)
        pcd_ori = np.loadtxt(pcd_path)
        pcd = pcd_ori[:, :3]
        if is_livox:
            # 将览沃坐标系转至相机坐标系
            pcd_mask = pcd[:, 0] > 1
            pcd = pcd[pcd_mask]
            R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
            pcd = pcd.dot(R.T)

        # select pts in range
        if filter_pcd_range:
            diaobi_end_idx = np.argmin(pcd[:, 1])
            diaobi_end_kp = pcd[diaobi_end_idx]
            mask = np.linalg.norm(
                pcd[:, 0:3:2] - diaobi_end_kp[0:3:2], axis=1) < 20
            pcd = pcd[mask]

        if pseudo_view == 'xz':
            R = get_rotation_mat_x(-np.pi / 2)
            pcd[:, :3] = pcd[:, :3] @ R.T
        elif pseudo_view == 'yz':  # 倾斜视角
            r_x = -np.pi / 4
            R = get_rotation_mat(axis='x', angles=[r_x])
            pcd[:, :3] = pcd[:, :3] @ R.T

        padding = np.zeros((len(pcd), 1))
        pcd = np.concatenate([pcd, padding], 1)
        if from_loading:
            img, _, coord_tuples, valid_mask = transform_occupancy_specify(
                pcd=pcd,
                resolution=224,
                ignore_label=6,
                img_padding=0,
                return_valid_coords=True,
                y_range=[-29, -2],
                diaobi_center=[0,-16,19],
                r=20)
            # img, _, coord_tuples, valid_mask = transform_occupancy(
            #     pcd=pcd_ori,
            #     resolution=224,
            #     ignore_label=6,
            #     img_padding=0,
            #     return_valid_coords=True,
            #     is_traing=False,
            #     is_multiCrane=False)
        else:
            img, _, coord_tuples = transform_occupancy_woKR(
                pcd=pcd,
                resolution=224,
                ignore_label=6,
                img_padding=0,
                return_valid_coords=True)
            valid_mask = np.full((len(coord_tuples)), True)
        if infer_mode == 'mmseg' or infer_mode == 'mmseg_QAT':

            # img = np.transpose(img, axes=[2, 1, 0])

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

        # j, i, k = tuple(zip(*coord_tuples))

        if infer_mode == 'tflite_woUP':
            i = np.asarray(i) // 4
            j = np.asarray(j) // 4
        pred_labels = pred_mask[i, j, k]
        pred_pcd = np.concatenate(
            [pcd[valid_mask, :3],
             pred_labels.reshape(-1, 1)], 1)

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


def test_pcd2img():
    img_padding = 0
    pcd_path = 'projects/pcd_seg/dataset/test_livox/1bag/8_1.txt'
    pcd = np.loadtxt(pcd_path)[:, :3]
    R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
    pcd = pcd.dot(R.T)
    img = np.full((resolution, resolution, 3), img_padding, dtype=np.float32)
    pcd = pcd[pcd[:, 2] != 0]
    xmin, ymin = pcd.min(axis=0)[:2]
    xmax, ymax = pcd.max(axis=0)[:2]

    # 计算坐标映射
    coordx = ((resolution - 1) * (pcd[:, 0] - xmin) /
              (xmax - xmin)).round().astype(np.int32)
    coordy = ((resolution - 1) * (pcd[:, 1] - ymin) /
              (ymax - ymin)).round().astype(np.int32)
    valid_mask = np.logical_and(
        np.abs(coordx) < resolution,
        np.abs(coordy) < resolution)

    # 使用掩码进行处理，避免处理无效坐标
    valid_coords = np.column_stack((coordx[valid_mask], coordy[valid_mask]))
    valid_pts = pcd[valid_mask]
    coord_pcd_dict = DefaultDict(list)
    for i in range(len(valid_coords)):
        pt = valid_coords[i]
        coord_pcd_dict[f'{pt[1]}_{pt[0]}'].append(valid_pts[i])
    visible_pcd = []
    for coord in coord_pcd_dict.keys():
        pts = np.array(coord_pcd_dict[coord])
        # index = np.argmin(pts[:, 2])
        index = -1
        visible_pcd.append(pts[index])
    visible_pcd = np.asarray(visible_pcd)
    noise = np.random.normal(0, 0.15, (len(visible_pcd), 3))
    visible_pcd[:, :3] = visible_pcd[:, :3] + noise
    np.savetxt(
        'work_dirs/pcd/hrv2w18sFCN_4cls4channels_pcd456/results/test_noise_0.15.txt',
        visible_pcd)
    # np.savetxt(
    #     'work_dirs/pcd/hrv2w18sFCN_4cls4channels_pcd456/results/all_8_1notAlign.txt',
    #     valid_pts)


def test_noise():
    pcd_folder = '/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd6_part2/lidar'
    save_folder = 'work_dirs/pcd/hrv2w18sFCN_4cls4channels_pcd456/results/test_noise'
    mmcv.mkdir_or_exist(save_folder)
    files = os.listdir(pcd_folder)
    np.random.shuffle(files)

    for file in files[:20]:
        pcd = np.loadtxt(os.path.join(pcd_folder, file))
        noise = np.random.normal(0, 0.15, (len(pcd), 3))
        pcd[:, :3] = pcd[:, :3] + noise

        np.savetxt(os.path.join(save_folder, file), pcd)


def test_rotation():
    pcd_path = 'projects/pcd_seg/dataset/test_livox/1bag/8_1.txt'
    pcd = np.loadtxt(pcd_path)
    R = get_rotation_mat('xy', [np.pi / 2, np.pi / 2])
    pcd[:, :3] = pcd[:, :3] @ R.T
    np.savetxt('xy_right.txt', pcd)


def export2ONNX(model, input_data, output_file):
    model.forward = model.forward_dummy
    with torch.no_grad():
        torch.onnx.export(
            model,
            input_data,
            output_file,
            input_names=['input'],
            output_names=['output'],
            export_params=True,
            keep_initializers_as_inputs=False,
            verbose=True,
            opset_version=11)
    print('done')


def post_process():
    pass


def extract_diaowu(pred_pcd,
                   diaowu_label=1,
                   diaosheng_label=3,
                   distance_thres=0.5):
    """吊物预测后处理,消除误检吊物
    
    pipeline: 将吊绳点与吊物投影至xz平面,依据吊绳与吊物投影点距离计算出吊物种子点,通过种子生长在吊物预测范围内提纯吊物

    Args:
        pred_pcd (_type_): array 默认点云转至相机坐标系(y朝上)
        save_folder (_type_): _description_
        diaowu_label (int, optional): _description_. Defaults to 1.
        diaosheng_label (int, optional): _description_. Defaults to 3.
    """
    diaowu_indices = pred_pcd[:, 3] == diaowu_label
    diaosheng_indices = pred_pcd[:, 3] == diaosheng_label
    diaowu_pcd = pred_pcd[diaowu_indices, :3]
    diaosheng_pcd = pred_pcd[diaosheng_indices, :3]

    distances_2d = np.linalg.norm(
        diaosheng_pcd[None, :, [0, 2]] - diaowu_pcd[:, None, [0, 2]], axis=-1)
    diaowu_seed_mask = np.sum(distances_2d < distance_thres, axis=1) > 0
    seed_indices = (np.where(diaowu_seed_mask)[0]).tolist()

    kdtree = KDTree(diaowu_pcd)

    # region growth
    res_diaowu_indices = []
    diaowu_pseudo_labels = np.full((len(diaowu_pcd)), -1)
    while len(seed_indices) > 0:
        seed_idx = seed_indices[0]
        del seed_indices[0]
        res_diaowu_indices.append(seed_idx)
        diaowu_pseudo_labels[seed_idx] = 1
        # 查询距离小于distance_thres的点
        neighbors_indices = kdtree.query_ball_point(
            diaowu_pcd[seed_idx], r=distance_thres)
        for idx in neighbors_indices:
            if diaowu_pseudo_labels[idx] != -1:
                continue
            else:
                seed_indices.append(idx)
                diaowu_pseudo_labels[idx] = 1
    diaowu_indices_number = np.where(diaowu_indices)[0]
    pred_pcd[diaowu_indices, 3] = 0

    pred_pcd[diaowu_indices_number[res_diaowu_indices], 3] = 1

    return pred_pcd


def extract_diaoshen_2D(pcd_path):
    """deprecated method

    Args:
        pcd_path (_type_): _description_
    """
    pcd = np.loadtxt(pcd_path)

    R = get_rotation_mat(axis='x', angles=[np.pi / 4])
    pcd[:, :3] = pcd[:, :3] @ R.T

    pcd = pcd[pcd[:, 3] == 3]

    img = np.full((resolution, resolution), 0, dtype=np.uint8)
    pcd = pcd[pcd[:, 2] != 0]
    xmin, ymin = pcd.min(axis=0)[:2]
    xmax, ymax = pcd.max(axis=0)[:2]

    # 计算坐标映射
    coordx = ((resolution - 1) * (pcd[:, 0] - xmin) /
              (xmax - xmin)).round().astype(np.int32)
    coordy = ((resolution - 1) * (pcd[:, 1] - ymin) /
              (ymax - ymin)).round().astype(np.int32)
    valid_mask = np.logical_and(
        np.abs(coordx) < resolution,
        np.abs(coordy) < resolution)
    valid_coords = np.column_stack((coordx[valid_mask], coordy[valid_mask]))
    img[valid_coords[:, 1], valid_coords[:, 0]] = 255

    lsd = cv2.createLineSegmentDetector(0)
    # 执行检测结果
    dlines = lsd.detect(img)
    # 绘制检测结果
    for dline in dlines[0]:
        x0 = int(round(dline[0][0]))
        y0 = int(round(dline[0][1]))
        x1 = int(round(dline[0][2]))
        y1 = int(round(dline[0][3]))
        cv2.line(img, (x0, y0), (x1, y1), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite('projects/pcd_seg/results/line.jpg', img)


def check_forking_point(img, distance_thres=1):
    """检查是否出现分叉点

    Args:
        img (_type_): 体素切片
        distance_thres (int, optional): 切片距离. Defaults to 1.

    Returns:
        _type_: bool
    """
    rows, cols = np.where(img == 1)
    if len(rows) < 2: return False
    pts = np.column_stack([rows, cols])
    distances = np.linalg.norm(pts[None, ...] - pts[:, None, :], axis=-1)
    max_distance = np.max(distances)
    if max_distance > distance_thres:
        return True
    else:
        return False


def extract_vertical_line_v1(pcd_pred, step=1, debug=True):
    """吊绳体素化，然后逐层搜索吊绳分叉点。依据分叉前的吊绳拟合直线
    分叉点搜寻逻辑,同一层若出现2个或以上的点且存在两两之间距离大于距离阈值的,则认为出现分叉

    Args:
        pcd (ndarray): 分割模型预测结果 默认点云转至相机坐标系(y朝上)
    Returns:
        valid_line(bool): 结果是否可信
        angle_degrees: 竖直吊绳偏角(degree)
    """
    pcd = pcd_pred[pcd_pred[:, 3] == 3, :3]

    xmin, ymin, zmin = pcd.min(axis=0)
    xmax, ymax, zmax = pcd.max(axis=0)

    resolution_xyz = (
        (pcd.max(axis=0) - pcd.min(axis=0)) / step).astype(np.int16) + 1

    voxel_grid = np.full(list(resolution_xyz), 0, np.uint8)

    # 计算坐标映射
    coordx = ((resolution_xyz[0] - 1) * (pcd[:, 0] - xmin) /
              (xmax - xmin)).round().astype(np.int32)
    coordy = ((resolution_xyz[1] - 1) * (pcd[:, 1] - ymin) /
              (ymax - ymin)).round().astype(np.int32)
    coordz = ((resolution_xyz[2] - 1) * (pcd[:, 2] - zmin) /
              (zmax - zmin)).round().astype(np.int32)
    valid_coords = np.column_stack((coordx, coordy, coordz))
    coord_tuples = [tuple(coord) for coord in valid_coords]
    voxel_grid[tuple(zip(*coord_tuples))] = 1

    y_begin = int(resolution_xyz[1] * 0.0)
    forking_y = resolution_xyz[1] - 1
    num_consecutive_hits = 0
    first_hit = -1
    last_hit = -1
    for y_idx in range(y_begin, resolution_xyz[1]):
        flag = check_forking_point(voxel_grid[:, y_idx, :], step)
        # 连续3次出现分叉信号即判断找到分叉点
        if flag:
            if num_consecutive_hits >= 2:
                if y_idx - first_hit == 2:
                    forking_y = first_hit
                    break
                else:
                    first_hit = y_idx
                    num_consecutive_hits = 1
                    last_hit = y_idx
            if y_idx - last_hit == 1 or last_hit == -1:
                num_consecutive_hits += 1
                last_hit = y_idx
            else:
                first_hit = y_idx
                num_consecutive_hits = 1
                last_hit = y_idx

    voxel_grid[:, forking_y:, :] = 0

    # grid->pcd
    i, j, k = tuple(zip(*coord_tuples))
    line_labels = voxel_grid[i, j, k]
    vt_line_pcd = np.concatenate([pcd[:, :3], line_labels.reshape(-1, 1)], 1)

    # fit line
    vt_pts = vt_line_pcd[vt_line_pcd[:, 3] == 1][:, :3]
    if len(vt_pts) < 10: return False, 0
    datamean = vt_pts.mean(axis=0)
    s, u, vh = cv2.SVDecomp(vt_pts - datamean)
    s = s.flatten()

    # Experimental data, based on Livox M70 data
    # if s[0] / s[1] > 5 and s[1] < 4.2:
    if s[0] / s[1] > 5:
        valid_line = True
    else:
        valid_line = False
    line_eq = vh[0]
    if debug:
        linepts = line_eq * np.linspace(-10, 10, 50)[:, np.newaxis] + datamean
        fited_line_pts = np.concatenate(
            [linepts, np.full((len(linepts), 1), 6)], axis=1)
        all_pcd = np.concatenate([vt_line_pcd, fited_line_pts], 0)
        indices = np.argsort(vt_line_pcd[:, 1])[:5]
        vt_line_peak = np.mean(vt_line_pcd[indices, :3], axis=0)
        diaobi_pts = pcd_pred[pcd_pred[:, 3] == 2]
        indices = np.argsort(diaobi_pts[:, 1])[:5]
        diaobi_peak = np.mean(diaobi_pts[indices, :3], axis=0)

        # 绳顶点距离拟合直线距离
        ptA = line_eq + datamean
        ptB = line_eq * 2 + datamean
        ap = vt_line_peak - ptA
        ab = ptB - ptA
        distance_peak2line = np.linalg.norm(np.cross(ap,
                                                     ab)) / np.linalg.norm(ab)

        # distance_peak2line = abs(np.dot(vt_line_peak - datamean,
        #                                 line_eq)) / np.linalg.norm(line_eq)
        margin = vt_line_peak[1] - diaobi_peak[1]
    valid_line = (len(vt_line_pcd) > 100) & valid_line
    # print(valid_line, len(vt_line_pcd), s)

    ground_direction = np.array([0, 1, 0])
    cos_theta = np.dot(line_eq, ground_direction) / (
        np.linalg.norm(line_eq) * np.linalg.norm(ground_direction))
    theta = np.arccos(cos_theta)
    angle_degrees = np.degrees(theta)
    if angle_degrees > 90: angle_degrees = 180 - angle_degrees
    if debug:
        return valid_line, angle_degrees, all_pcd
    else:
        return valid_line, angle_degrees


def test_extract_diaowu():
    # 吊物分割结果提纯，踢除误检点
    save_folder = f'projects/pcd_seg/results/debug_diaowu_extraction'
    mmcv.mkdir_or_exist(save_folder)
    for pcd_path in glob(
            'projects/pcd_seg/test_data/debug/*'
    ):
        filename = os.path.basename(pcd_path)
        pred_pcd = np.loadtxt(pcd_path)

        # 降采样吊物
        diaowu_mask = pred_pcd[:,3]==1
        diaowu_pts = pred_pcd[diaowu_mask]
        sampled_indices = np.random.choice(len(diaowu_pts),1000)
        diaowu_pts = diaowu_pts[sampled_indices]
        pred_pcd = np.concatenate([pred_pcd[~diaowu_mask],diaowu_pts],0)

        t1 = time.time()
        extract_diaowu(pred_pcd)
        t2 = time.time()
        print(f'{len(pred_pcd)},',t2-t1)
        save_path = os.path.join(save_folder, filename)
        np.savetxt(save_path, pred_pcd)


def test_judge_vertical_line():
    # 测试外拉斜吊
    save_folder = f'work_dirs/pcd/occupancy_viewyz_focal_ft_QAT_nearest/results/wlxd/1bag'
    mmcv.mkdir_or_exist(save_folder)
    for pcd_path in glob(
            'work_dirs/pcd/occupancy_viewyz_focal_ft_QAT_nearest/results/tflite_woUP/1bag/*'
    ):
        filename = os.path.basename(pcd_path)
        print(filename)
        pred_pcd = np.loadtxt(pcd_path)
        valid_line, angle_degrees, pcd_debug = extract_vertical_line_v1(
            pred_pcd, debug=True)
        print(
            f'{filename}, Is the prediction result credible?  {valid_line}, angle: {angle_degrees}\n'
        )
        save_path = os.path.join(
            save_folder,
            f'{filename[:-4]}_{valid_line}_{round(angle_degrees,1)}.txt')
        np.savetxt(save_path, pcd_debug)


if __name__ == "__main__":
    # pcd_folder = 'projects/pcd_seg/dataset/test_livox/YZ_view/15degree/1bag'
    # test_files = glob(os.path.join(pcd_folder, '*txt'))
    test_files = ['projects/pcd_seg/dataset/test_livox/YZ_view/15degree/1bag/8_1.txt']
    # with open('projects/pcd_seg/dataset/4cls/4channels/pcd6_val.txt',
    #           'r') as f:
    #     test_files = [line.strip() for line in f.readlines()]

    work_dir = 'work_dirs/pcd/4cls/livox_ft_v3_viewXY/'
    device = 'cuda:0'
    resolution = 224
    infer_mode = 'mmseg'
    from_loading = True
    pseudo_view = 'yz'
    is_livox = False
    save_folder = f'{work_dir}/results/{infer_mode}/new_1bag'

    config = f'{work_dir}/hrw18_fcn_2D_ftlivox_viewXY.py'
    # if not infer_mode.endswith('QAT'):
    #     config = f'{work_dir}/hrw18_fcn_occupancy.py'
    # else:
    #     config = f'{work_dir}/hrw18_fcn_occupancy_qat.py'
    checkpoint = f'{work_dir}/latest.pth'
    onnx_file = f'{work_dir}/model_fp32.onnx'
    tflite_file = f'{work_dir}/qat_int8_woUp.tflite'

    
    if infer_mode == 'mmseg':
        model = init_segmentor(config, checkpoint, device=device)
        model.eval()
    elif infer_mode == 'onnx':
        model = load_onnx_model(onnx_file)
    elif infer_mode == 'tflite' or infer_mode == 'tflite_woUP':
        model = load_tflite_model(tflite_file)
    elif infer_mode == 'mmseg_QAT':
        model = init_segmentor(config, None, device='cuda')
        quantizer = _prepare_qat_model(
            model=model,
            input_shape=(1, resolution, resolution, resolution),
            export_onnx=True)
        checkpoint = load_checkpoint(model, checkpoint, map_location='cpu')
    input_data = torch.randn((1, resolution, resolution, resolution), device='cuda:0', dtype=torch.float32)
    export2ONNX(model, input_data, onnx_file)

    # pred_occupancy(
    #     model=model,
    #     infer_mode=infer_mode,
    #     test_files=test_files,
    #     save_folder=save_folder,
    #     pseudo_view=pseudo_view,
    #     is_livox=is_livox,
    #     from_loading=from_loading,
    #     filter_pcd_range=False)
    
    # test_extract_diaowu()
    # test_judge_vertical_line()