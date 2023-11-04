# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from typing import DefaultDict
from time import time
import mmcv
import numpy as np
import os

from ..builder import PIPELINES


@PIPELINES.register_module()
class LoadImageFromFile(object):
    """Load an image from file.

    Required keys are "img_prefix" and "img_info" (a dict that must contain the
    key "filename"). Added or updated keys are "filename", "img", "img_shape",
    "ori_shape" (same as `img_shape`), "pad_shape" (same as `img_shape`),
    "scale_factor" (1.0) and "img_norm_cfg" (means=0 and stds=1).

    Args:
        to_float32 (bool): Whether to convert the loaded image to a float32
            numpy array. If set to False, the loaded image is an uint8 array.
            Defaults to False.
        color_type (str): The flag argument for :func:`mmcv.imfrombytes`.
            Defaults to 'color'.
        file_client_args (dict): Arguments to instantiate a FileClient.
            See :class:`mmcv.fileio.FileClient` for details.
            Defaults to ``dict(backend='disk')``.
        imdecode_backend (str): Backend for :func:`mmcv.imdecode`. Default:
            'cv2'
    """

    def __init__(self,
                 to_float32=False,
                 color_type='color',
                 file_client_args=dict(backend='disk'),
                 imdecode_backend='cv2'):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.imdecode_backend = imdecode_backend

    def __call__(self, results):
        """Call functions to load image and get image meta information.

        Args:
            results (dict): Result dict from :obj:`mmseg.CustomDataset`.

        Returns:
            dict: The dict contains loaded image and meta information.
        """

        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        if results.get('img_prefix') is not None:
            filename = osp.join(results['img_prefix'],
                                results['img_info']['filename'])
        else:
            filename = results['img_info']['filename']
        img_bytes = self.file_client.get(filename)
        img = mmcv.imfrombytes(
            img_bytes, flag=self.color_type, backend=self.imdecode_backend)
        if self.to_float32:
            img = img.astype(np.float32)

        results['filename'] = filename
        results['ori_filename'] = results['img_info']['filename']
        results['img'] = img
        results['img_shape'] = img.shape
        results['ori_shape'] = img.shape
        # Set initial values for default meta_keys
        results['pad_shape'] = img.shape
        results['scale_factor'] = 1.0
        num_channels = 1 if len(img.shape) < 3 else img.shape[2]
        results['img_norm_cfg'] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(to_float32={self.to_float32},'
        repr_str += f"color_type='{self.color_type}',"
        repr_str += f"imdecode_backend='{self.imdecode_backend}')"
        return repr_str


@PIPELINES.register_module()
class LoadNPY(object):

    def __init__(self, img_padding=0, in_channels=6, fill_value=-1) -> None:
        self.img_padding = img_padding
        self.in_channels = in_channels
        self.fill_value = fill_value

    def __call__(self, results):
        if results.get('img_prefix') is not None:
            filename = osp.join(results['img_prefix'],
                                results['img_info']['filename'])
        else:
            filename = results['img_info']['filename']
        img = np.load(filename).astype(np.float32)
        num_channels = img.shape[2]
        results['img_norm_cfg'] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False)
        results['filename'] = filename
        results['ori_filename'] = results['img_info']['filename']
        results['img'] = img
        results['img_shape'] = img.shape
        results['ori_shape'] = img.shape
        # Set initial values for default meta_keys
        results['pad_shape'] = img.shape
        results['scale_factor'] = 1.0
        return results


def transform_pseudoPCD_deltaxyz_distance(img,
                                          is_training,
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
    mean = np.mean(img[valid_mask], axis=0)

    if is_training and np.random.uniform(0, 1) >= 0.5:
        # center noise
        noise = np.random.normal(0, 5, (3, ))
        mean += noise

    offset = img[valid_mask] - mean
    distance = np.linalg.norm(offset, axis=1).reshape(-1, 1)

    # filter pcd by distance 20m

    new_img[valid_mask] = np.concatenate([offset, distance], 1)
    new_img = new_img.reshape(img_shape[:2] + [in_channels])
    return new_img


def transform_pseudoPCD_z(img,
                          is_training,
                          in_channels=1,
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
    min_z = np.mean(np.sort(img[valid_mask, 2])[-100:])

    noise = 0
    if is_training and np.random.uniform(0, 1) >= 0.5:
        # center noise
        noise = np.random.normal(0, 3)

    # offset = img[valid_mask] - mean
    # distance = np.linalg.norm(offset, axis=1).reshape(-1, 1)

    # filter pcd by distance 20m

    new_img[valid_mask] = img[valid_mask][:, 2:3] - min_z + noise
    new_img = new_img.reshape(img_shape[:2] + [in_channels])
    return new_img


def get_rotation_mat(axis='x', angles=[0]):
    """在点云视角来看,该旋转属于body-fixed rotation
        在坐标轴视角看,该旋转属于space-fixed rotation

    Args:
        axis (str, optional): _description_. Defaults to 'x'.
        angles (list, optional): _description_. Defaults to [0].

    Returns:
        _type_: _description_
    """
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


def process_pcd(pcd_path,
                is_training,
                pseudo_view,
                img_padding=0,
                fill_value=-1,
                resolution=224,
                label_map_dict=None,
                ignore_label=4,
                in_channels=4,
                del_pcd_labels=[],
                del_pcd_ratio=1.0,
                is_rotation=False,
                rotation_axis=None):
    """将点云转换为2D伪图

    Args:
        pcd_path (_type_): _description_
        is_training (bool): _description_
        pseudo_view (_type_): 伪图视角,xy(正视)/xz(俯视)
        img_padding (int, optional): 默认值即可. Defaults to 0.
        fill_value (int, optional): 伪图填充指. Defaults to -1.
        resolution (int, optional): 伪图分辨率. Defaults to 224.
        label_map_dict (dict, optional): 点云label映射字典,有序映射!. Defaults to None.
        ignore_label (int, optional): 伪图中需要忽略点的类别. Defaults to 4.
        in_channels (int, optional): 伪图通道数. Defaults to 4.
        del_pcd_labels (list, optional): 需要删除指定类别的点云. Defaults to [].

    Returns:
        _type_: _description_
    """

    pcd = np.loadtxt(pcd_path)
    if 'multiCrane' in pcd_path:
        is_multiCrane = True
    else:
        is_multiCrane = False

    # del some pcd
    if len(del_pcd_labels) > 0 and del_pcd_ratio > 0:
        for label in del_pcd_labels:
            rows_to_delete = np.where(pcd[:, 3] == label)
            num_del = len(rows_to_delete[0])
            indices = np.random.choice(
                rows_to_delete[0], int(num_del * del_pcd_ratio), replace=False)
            pcd = np.delete(pcd, (indices, ), axis=0)

    if pseudo_view == 'xz':
        R = get_rotation_mat_x(-np.pi / 2)
        pcd[:, :3] = pcd[:, :3] @ R.T
    elif pseudo_view == 'yz':  # 倾斜视角
        if is_training:
            r_y = np.random.uniform(-np.pi, np.pi)
            r_x = np.random.uniform(-np.pi / 4 - np.pi / 9,
                                    -np.pi / 4 + np.pi / 9)
        else:
            r_y = 0
            r_x = -np.pi / 4
        R = get_rotation_mat(axis='y', angles=[r_y])
        pcd[:, :3] = pcd[:, :3] @ R.T
        R = get_rotation_mat(axis='x', angles=[r_x])
        pcd[:, :3] = pcd[:, :3] @ R.T
        # import shutil
        # import os
        # save_folder = 'work_dirs/pcd/6cls_hraspp_pcd6low_pseudoXZ_exp3/train_masks'
        # shutil.copy(pcd_path, save_folder)
        # name = os.path.splitext(pcd_path)[0].split('/')[-1]
        # np.savetxt(f'{save_folder}/{name}_2.txt', pcd)

    num_pcd = len(pcd)
    if is_training and np.random.uniform(0, 1) >= 0.5:
        # add noise
        noise = np.random.normal(0, 0.15, (num_pcd, 3))
        pcd[:, :3] = pcd[:, :3] + noise

    if is_training and np.random.uniform(0, 1) >= 0.5:
        # dropout
        pcd_indices = np.arange(num_pcd)
        np.random.shuffle(pcd_indices)
        pcd = pcd[pcd_indices[:int(num_pcd * 0.7)]]

    # label map
    pcd_cls2label = {
        'bg': 0,
        'diaoWu': 1,
        "diaoBi": 2,
        'person': 3,
        'diaoSheng': 4,
        'qianYinSheng': 5
    }
    #
    # bg:0,diaowu:1,diaobi:2,qianYinSheng:3,ignore:4  label_map_dict = {3: 0, 4: 1, 5: 3} ignore_label=4
    # del_pcd_labels=[0,2,3,5], del_pcd_ratio=0.9 label_map_dict = {2:0,3:0,4:2,5:0} ignore_label=3
    if label_map_dict is not None:
        labels = pcd[:, 3]
        for key in label_map_dict.keys():
            labels[labels == key] = label_map_dict[key]
        assert max(set(labels)) < ignore_label
        pcd[:, 3] = labels

    if rotation_axis is not None and is_training:
        for i, axis in enumerate(rotation_axis):
            if i == 0:
                angle = np.random.uniform(0, np.pi * 2)
            else:
                angle = np.random.uniform(-np.deg2rad(5), np.deg2rad(5))
            R = get_rotation_mat(axis=axis, angles=angle)
            pcd[:, :3] = pcd[:, :3] @ R.T

    img, mask = transform_occupancy(
        pcd=pcd,
        resolution=resolution,
        ignore_label=ignore_label,
        img_padding=img_padding,
        is_traing=is_training,
        return_valid_coords=False,
        is_multiCrane=is_multiCrane)

    # voxel_grid, voxel_mask, coord_tuples, valid_mask = transform_occupancy(
    #     pcd=pcd,
    #     resolution=resolution,
    #     ignore_label=ignore_label,
    #     img_padding=img_padding,
    #     return_valid_coords=True,
    #     is_traing=is_training,
    #     is_multiCrane=is_multiCrane)
    # # grid->pcd
    # i, j, k = tuple(zip(*coord_tuples))
    # pred_labels = voxel_mask[i, j, k]
    # pred_pcd = np.concatenate(
    #     [pcd[valid_mask, :3], pred_labels.reshape(-1, 1)], 1)

    # save_path = os.path.join(
    #     'work_dirs/pcd/occupancy_viewyz_mulScaleCrane/train_pcd',
    #     os.path.basename(pcd_path))
    # np.savetxt(save_path, pred_pcd)

    return img, mask


def transform_pcd2feature(pcd, resolution, in_channels, fill_value,
                          img_padding, is_training, ignore_label):
    img = np.full((resolution, resolution, 3), img_padding, dtype=np.float32)
    mask = np.full((resolution, resolution), ignore_label, dtype=np.uint8)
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
    '''
    # random select collosion pcd (val精度变化<1)
    coord_pcd_dict = DefaultDict(list)
    for i in range(len(valid_coords)):
        pt = valid_coords[i]
        coord_pcd_dict[f'{pt[0]}_{pt[1]}'].append(valid_pts[i])

    for coord in coord_pcd_dict.keys():
        pts = np.array(coord_pcd_dict[coord])
        index = np.random.choice(len(pts), 1)[0]
        pt = pts[index]
        x, y = coord.split('_')
        img[int(y), int(x)] = pt[:3]
        mask[int(y), int(x)] = pt[3]
    '''
    img[valid_coords[:, 1], valid_coords[:, 0]] = valid_pts[:, :3]
    mask[valid_coords[:, 1], valid_coords[:, 0]] = valid_pts[:, 3]

    img = transform_pseudoPCD_z(
        img,
        in_channels=in_channels,
        fill_value=fill_value,
        img_padding=img_padding,
        is_training=is_training)
    return img, mask


def transform_occupancy(pcd, resolution, ignore_label, img_padding,
                        return_valid_coords, is_traing, is_multiCrane):
    voxel_grid = np.full((resolution, resolution, resolution), img_padding,
                         np.float32)
    voxel_mask = np.full((resolution, resolution, resolution),
                         ignore_label,
                         dtype=np.uint8)
    # select pts in range
    diaobi_pts = pcd[pcd[:, 3] == 2]
    diaobi_end_idx = np.argmin(diaobi_pts[:, 1])
    diaobi_end_kp = diaobi_pts[diaobi_end_idx]
    diaowu_pts = pcd[pcd[:, 3] == 1]
    max_y_diaowu = max(diaowu_pts[:, 1]) if len(diaowu_pts) > 0 else -1000

    if is_multiCrane:
        if is_traing:
            r = np.random.uniform(20, 40)
        else:
            r = 35
    else:
        if is_traing:
            r = np.random.uniform(15, 25)
        else:
            r = 20

    if is_traing:
        ymin = diaobi_end_kp[1] - np.random.uniform(-2, 2)
        ymax = max(max(diaobi_pts[1]), max_y_diaowu) + np.random.uniform(3, 6)
        diaobi_center_noise = np.random.uniform(0, 5, (3, ))
    else:

        ymin = diaobi_end_kp[1]
        ymax = max(max(diaobi_pts[1]), max_y_diaowu) + 5
        diaobi_center_noise = 0
    diaobi_center = np.mean(diaobi_pts[:, :3], axis=0) + diaobi_center_noise
    xmin = diaobi_center[0] - r
    xmax = diaobi_center[0] + r
    zmin = diaobi_center[2] - r
    zmax = diaobi_center[2] + r
    # xmin, ymin, zmin, _ = pcd.min(axis=0)
    # xmax, ymax, zmax, _ = pcd.max(axis=0)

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

    # valid_coords = np.column_stack((coordx, coordy, coordz))[valid_mask]
    valid_coords = np.column_stack((coordz, coordy, coordx))[valid_mask]
    pcd = pcd[valid_mask]
    if len(pcd) == 0: return voxel_grid, voxel_mask
    coord_tuples = [tuple(coord) for coord in valid_coords]
    # 使用NumPy的数组索引和切片一次性设置所有坐标
    voxel_grid[tuple(zip(*coord_tuples))] = 1
    voxel_mask[tuple(zip(*coord_tuples))] = pcd[:, 3]
    if return_valid_coords:
        return voxel_grid, voxel_mask, coord_tuples, valid_mask
    return voxel_grid, voxel_mask


@PIPELINES.register_module()
class LoadPCD(object):

    def __init__(self,
                 is_training,
                 pseudo_view,
                 img_padding=0,
                 in_channels=4,
                 fill_value=-1,
                 resolution=224,
                 label_map_dict=None,
                 ignore_label=4,
                 del_pcd_labels=[],
                 del_pcd_ratio=1.0,
                 is_rotation=False,
                 rotation_axis=None) -> None:
        assert pseudo_view in ['xy', 'xz', 'yz']
        self.img_padding = img_padding
        self.in_channels = in_channels
        self.fill_value = fill_value
        self.is_training = is_training
        self.pseudo_view = pseudo_view
        self.resolution = resolution
        self.label_map_dict = label_map_dict
        self.ignore_label = ignore_label
        self.del_pcd_labels = del_pcd_labels
        self.del_pcd_ratio = del_pcd_ratio
        self.is_rotation = is_rotation
        self.rotation_axis = rotation_axis

    def __call__(self, results):
        if results.get('img_prefix') is not None:
            filename = osp.join(results['img_prefix'],
                                results['img_info']['filename'])
        else:
            filename = results['img_info']['filename']
        img, mask = process_pcd(
            is_training=self.is_training,
            pcd_path=filename,
            img_padding=self.img_padding,
            fill_value=self.fill_value,
            pseudo_view=self.pseudo_view,
            resolution=self.resolution,
            label_map_dict=self.label_map_dict,
            ignore_label=self.ignore_label,
            in_channels=self.in_channels,
            del_pcd_labels=self.del_pcd_labels,
            del_pcd_ratio=self.del_pcd_ratio,
            is_rotation=self.is_rotation,
            rotation_axis=self.rotation_axis)

        num_channels = img.shape[2]
        results['img_norm_cfg'] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False)
        results['filename'] = filename
        results['ori_filename'] = results['img_info']['filename']
        results['img'] = img
        results['img_shape'] = img.shape
        results['ori_shape'] = img.shape
        # Set initial values for default meta_keys
        results['pad_shape'] = img.shape
        results['scale_factor'] = 1.0

        # mask
        results['gt_semantic_seg'] = mask
        results['seg_fields'].append('gt_semantic_seg')
        return results


@PIPELINES.register_module()
class LoadAnnotations(object):
    """Load annotations for semantic segmentation.

    Args:
        reduce_zero_label (bool): Whether reduce all label value by 1.
            Usually used for datasets where 0 is background label.
            Default: False.
        file_client_args (dict): Arguments to instantiate a FileClient.
            See :class:`mmcv.fileio.FileClient` for details.
            Defaults to ``dict(backend='disk')``.
        imdecode_backend (str): Backend for :func:`mmcv.imdecode`. Default:
            'pillow'
    """

    def __init__(self,
                 reduce_zero_label=False,
                 file_client_args=dict(backend='disk'),
                 imdecode_backend='pillow'):
        self.reduce_zero_label = reduce_zero_label
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.imdecode_backend = imdecode_backend

    def __call__(self, results):
        """Call function to load multiple types annotations.

        Args:
            results (dict): Result dict from :obj:`mmseg.CustomDataset`.

        Returns:
            dict: The dict contains loaded semantic segmentation annotations.
        """

        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        if results.get('seg_prefix', None) is not None:
            filename = osp.join(results['seg_prefix'],
                                results['ann_info']['seg_map'])
        else:
            filename = results['ann_info']['seg_map']
        img_bytes = self.file_client.get(filename)
        gt_semantic_seg = mmcv.imfrombytes(
            img_bytes, flag='unchanged',
            backend=self.imdecode_backend).squeeze().astype(np.uint8)
        # modify if custom classes
        if results.get('label_map', None) is not None:
            # Add deep copy to solve bug of repeatedly
            # replace `gt_semantic_seg`, which is reported in
            # https://github.com/open-mmlab/mmsegmentation/pull/1445/
            gt_semantic_seg_copy = gt_semantic_seg.copy()
            for old_id, new_id in results['label_map'].items():
                gt_semantic_seg[gt_semantic_seg_copy == old_id] = new_id
        # reduce zero_label
        if self.reduce_zero_label:
            # avoid using underflow conversion
            gt_semantic_seg[gt_semantic_seg == 0] = 255
            gt_semantic_seg = gt_semantic_seg - 1
            gt_semantic_seg[gt_semantic_seg == 254] = 255
        results['gt_semantic_seg'] = gt_semantic_seg
        results['seg_fields'].append('gt_semantic_seg')
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(reduce_zero_label={self.reduce_zero_label},'
        repr_str += f"imdecode_backend='{self.imdecode_backend}')"
        return repr_str
