import numpy as np
import cv2
import os
import mmcv
from tqdm import tqdm
import onnxruntime as ort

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

    # 使用掩码进行处理，避免处理无效坐标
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
    pcd_label = pred_mask[valid_coords[:, 1], valid_coords[:, 0]]
    pcd_label = np.asarray(pcd_label).reshape(-1, 1)
    pcd = np.concatenate([pcd[:, :3], pcd_label], 1)
    return pcd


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


def infer_segmodel_onnx(ort_session, input_data):
    output_name = ort_session.get_outputs()[0].name
    result = ort_session.run([output_name],
                             {ort_session.get_inputs()[0].name: input_data})
    pred_logit = result[0][0]
    pred_mask = np.argmax(pred_logit, axis=0)
    return pred_mask


def pred_livox(model, pcd_folder, save_folder):

    mmcv.mkdir_or_exist(save_folder)
    for pcd_file in tqdm(os.listdir(pcd_folder)):
        pcd_path = os.path.join(pcd_folder, pcd_file)
        pcd = np.loadtxt(pcd_path)[:, :3]
        R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
        pcd = pcd.dot(R.T)
        img = pcd2img(pcd)
        img = transform_pseudoPCD_deltaxyz_distance(
            img, in_channels=4, fill_value=-1, img_padding=0)

        input_data = np.transpose(img[None, ...], axes=[0, 3, 1, 2])
        pred_mask = infer_segmodel_onnx(
            ort_session=model, input_data=input_data)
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


if __name__ == "__main__":
    config = 'work_dirs/pcd/hrv2w18sFCN_4cls4channels_pcd456_ft/hr_v2_w18_small.py'
    checkpoint = 'work_dirs/pcd/hrv2w18sFCN_4cls4channels_pcd456_ft/latest.pth'

    pcd_folder = 'projects/pcd_seg/dataset/test_livox/1bag'
    save_folder = 'work_dirs/pcd/hrv2w18sFCN_4cls4channels_pcd456_ft/results/1bag_onnx'

    device = 'cuda:0'
    resolution = 224
    model = load_onnx_model(
        'work_dirs/pcd/hrv2w18sFCN_4cls4channels_pcd456_ft/model.onnx')
    pred_livox(model=model, pcd_folder=pcd_folder, save_folder=save_folder)
