# Copyright (c) OpenMMLab. All rights reserved.
from .builder import DATASETS
from .custom import CustomDataset
import os
from mmcv.utils import print_log
from mmseg.utils import get_root_logger
import numpy as np
from mmseg.datasets.pipelines.loading import LoadPCD
from mmseg.core import eval_metrics, intersect_and_union, pre_eval_to_metrics


@DATASETS.register_module()
class Crane_pcd(CustomDataset):
    # CLASSES = ('bg', 'diaoWu', 'diaoBi', 'person', 'diaoSheng', 'qianYinSheng',
    #            'ignore')

    PALETTE = [
        [255, 0, 0],  # 红色
        [0, 255, 0],  # 绿色
        [0, 0, 255],  # 蓝色
        [255, 255, 0],  # 黄色
        [128, 0, 128],  # 紫色
        [0, 255, 255],  # 青色
        [0, 1, 0]
    ]

    def __init__(self, **kwargs):
        super(Crane_pcd, self).__init__(
            img_suffix='.png', seg_map_suffix='_labelTrainIds.png', **kwargs)

        self.loader = self.pipeline.transforms[0]

    def load_annotations(self, img_dir, img_suffix, ann_dir, seg_map_suffix,
                         split):
        img_infos = []
        with open(self.ds_txt_file, 'r') as f:
            lines = f.readlines()
        for line in lines:
            filename = line.strip()
            img_info = dict(filename=filename)
            img_info['ann'] = dict(seg_map='')
            img_infos.append(img_info)
        print_log(f'Loaded {len(img_infos)} images', logger=get_root_logger())
        return img_infos

    def get_gt_seg_map_by_idx(self, index):
        """Get one ground truth segmentation map for evaluation."""
        ann_info = self.img_infos[index]
        results = dict(img_info=ann_info, seg_fields=[])

        results = self.loader(results)
        h = results['gt_semantic_seg'].shape[-1]
        return results['gt_semantic_seg'].reshape(-1, h)

    def pre_eval(self, preds, indices):
        """Collect eval result from each iteration.

        Args:
            preds (list[torch.Tensor] | torch.Tensor): the segmentation logit
                after argmax, shape (N, H, W).
            indices (list[int] | int): the prediction related ground truth
                indices.

        Returns:
            list[torch.Tensor]: (area_intersect, area_union, area_prediction,
                area_ground_truth).
        """
        # In order to compat with batch inference
        if not isinstance(indices, list):
            indices = [indices]
        if not isinstance(preds, list):
            preds = [preds]

        pre_eval_results = []

        for pred, index in zip(preds, indices):
            seg_map = self.get_gt_seg_map_by_idx(index)
            pre_eval_results.append(
                intersect_and_union(
                    pred,
                    seg_map,
                    len(self.CLASSES),
                    self.ignore_index,
                    # as the labels has been converted when dataset initialized
                    # in `get_palette_for_custom_classes ` this `label_map`
                    # should be `dict()`, see
                    # https://github.com/open-mmlab/mmsegmentation/issues/1415
                    # for more ditails
                    label_map=dict(),
                    reduce_zero_label=self.reduce_zero_label))

        return pre_eval_results