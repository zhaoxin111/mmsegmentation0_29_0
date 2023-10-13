# Copyright (c) OpenMMLab. All rights reserved.
from .builder import DATASETS
from .custom import CustomDataset


@DATASETS.register_module()
class Aerial_BuildingRoad(CustomDataset):
    """遥感图像建筑与道路分割数据集.

    In segmentation map annotation for COCO-Stuff, Train-IDs of the 10k version
    are from 1 to 171, where 0 is the ignore index, and Train-ID of COCO Stuff
    164k is from 0 to 170, where 255 is the ignore index. So, they are all 171
    semantic categories. ``reduce_zero_label`` is set to True and False for the
    10k and 164k versions, respectively. The ``img_suffix`` is fixed to '.jpg',
    and ``seg_map_suffix`` is fixed to '.png'.
    """
    CLASSES = ("background", "building", "road")

    PALETTE = [
        [0, 255, 0],  # 背景
        [255, 0, 0],
        [0, 0, 255]
    ]  # 目标4为品蓝色

    def __init__(self, **kwargs):
        super(Aerial_BuildingRoad, self).__init__(
            img_suffix='.jpg', seg_map_suffix='_labelTrainIds.png', **kwargs)


@DATASETS.register_module()
class Aerial_7classes(CustomDataset):
    """遥感图像建筑与道路分割数据集.

    In segmentation map annotation for COCO-Stuff, Train-IDs of the 10k version
    are from 1 to 171, where 0 is the ignore index, and Train-ID of COCO Stuff
    164k is from 0 to 170, where 255 is the ignore index. So, they are all 171
    semantic categories. ``reduce_zero_label`` is set to True and False for the
    10k and 164k versions, respectively. The ``img_suffix`` is fixed to '.jpg',
    and ``seg_map_suffix`` is fixed to '.png'.
    """
    CLASSES = ('background', 'building', 'tree', 'water', 'road',
               'other_plant', 'tower', 'ignore')
    # RGB
    PALETTE = [[53, 119, 181], [255, 0, 0], [0, 255, 0], [160, 32, 240],
               [69, 0, 255], [255, 127, 36], [255, 255, 0], [255, 0, 255]]

    def __init__(self, **kwargs):
        super(Aerial_7classes, self).__init__(
            img_suffix='.jpg', seg_map_suffix='_labelTrainIds.png', **kwargs)
