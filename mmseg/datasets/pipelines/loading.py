# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from typing import DefaultDict
from time import time
import mmcv
import numpy as np
import os

from ..builder import PIPELINES
from mmseg.utils import pcd_utils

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
        if 'propagated_merged_labeled_pcd' in filename:
            img, mask = pcd_utils.process_livox_pcd(
                is_training=self.is_training,
                pcd_path=filename,
                img_padding=self.img_padding,
                pseudo_view=self.pseudo_view,
                resolution=self.resolution,
                label_map_dict=None,
                ignore_label=self.ignore_label)
        else:
            img, mask = pcd_utils.process_synthetic_pcd(
                is_training=self.is_training,
                pcd_path=filename,
                img_padding=self.img_padding,
                pseudo_view=self.pseudo_view,
                resolution=self.resolution,
                label_map_dict={3:0, 4:3, 5:0},
                ignore_label=self.ignore_label)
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
class LoadRangeView(object):
    def __init__(self,
                 is_training,
                 resolution=224,
                 ignore_label=4,
                 label_map_dict=None) -> None:
        self.is_training = is_training
        self.resolution = resolution
        self.label_map_dict = label_map_dict
        self.ignore_label = ignore_label

    def __call__(self, results):
        if results.get('img_prefix') is not None:
            filename = osp.join(results['img_prefix'],
                                results['img_info']['filename'])
        else:
            filename = results['img_info']['filename']
        '''
        # 点云位于opencv坐标系
        data = np.loadtxt(filename)
        data = data[data[:, 2] > 2.0]
        pcd = data[:,:3]
        labels = data[:,3]

        num_pcd = len(pcd)

        if self.is_training and np.random.uniform(0, 1) >= 0.5:
            # flip
            pcd[:, 0] = -pcd[:, 0]
        
        if self.is_training and np.random.uniform(0, 1) >= 0.5:
            # rotate
            r_y = np.random.uniform(-np.pi/4, np.pi/4)
            r_x = np.random.uniform(-np.pi / 6, np.pi / 6)
            R1 = pcd_utils.get_rotation_mat(axis='y', angles=[r_y])
            R2 = pcd_utils.get_rotation_mat(axis='x', angles=[r_x])
            R  = R2@R1
            pcd[:, :3] = pcd[:, :3] @ R.T

        if self.is_training and np.random.uniform(0, 1) >= 0.5:
            # scale
            scale = np.random.uniform(0.8, 1.2)
            pcd[:, :3] = pcd[:, :3] * scale

        if self.is_training and np.random.uniform(0, 1) >= 0.5:
            # add noise
            noise = np.random.normal(0, 0.2, (num_pcd, 3))
            pcd[:, :3] = pcd[:, :3] + noise

        if self.is_training and np.random.uniform(0, 1) >= 0.5:
            # dropout
            pcd_indices = np.arange(num_pcd)
            np.random.shuffle(pcd_indices)
            pcd = pcd[pcd_indices[:int(num_pcd * 0.7)]]
            labels = labels[pcd_indices[:int(num_pcd * 0.7)]]

        # label map
        pcd_cls2label = {
            'bg': 0,
            'diaoWu': 1,
            "diaoBi": 2,
            'person': 3,
            'diaoSheng': 4,
            'qianYinSheng': 5
        }
        # map_dict {3:0, 4:3, 5:0}
        if self.label_map_dict is not None:
            for key in self.label_map_dict.keys():
                labels[labels == key] = self.label_map_dict[key]
        img, mask = pcd_utils.pcd2img_corrected(pcd, labels, self.resolution, self.resolution, ignore_label=self.ignore_label)
        '''
        img, mask = pcd_utils.process_pcd2ROI_ramgeview(filename, self.is_training, self.resolution, self.resolution, self.label_map_dict, self.ignore_label)
        results['img'] = img
        results['img_shape'] = img.shape
        results['ori_shape'] = img.shape
        # Set initial values for default meta_keys
        results['pad_shape'] = img.shape
        results['scale_factor'] = 1.0
        num_channels = img.shape[2]
        results['img_norm_cfg'] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False)
        results['filename'] = filename
        results['ori_filename'] = results['img_info']['filename']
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
