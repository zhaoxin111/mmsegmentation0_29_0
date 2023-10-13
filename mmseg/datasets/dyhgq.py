# Copyright (c) OpenMMLab. All rights reserved.
from .builder import DATASETS
from .custom import CustomDataset


@DATASETS.register_module()
class Dyhgq(CustomDataset):
    """电压互感器 dataset.

    In segmentation map annotation for COCO-Stuff, Train-IDs of the 10k version
    are from 1 to 171, where 0 is the ignore index, and Train-ID of COCO Stuff
    164k is from 0 to 170, where 255 is the ignore index. So, they are all 171
    semantic categories. ``reduce_zero_label`` is set to True and False for the
    10k and 164k versions, respectively. The ``img_suffix`` is fixed to '.jpg',
    and ``seg_map_suffix`` is fixed to '.png'.
    """
    CLASSES = ('bg', 'dyhgq_dg', 'dyhgq_jyz', 'dyhgq_yx')  # (背景，顶盖，绝缘子，油箱)

    PALETTE = [[0, 160, 255], [0, 0, 255], [0, 255, 0], [255, 0, 0]]

    def __init__(self, **kwargs):
        super(Dyhgq, self).__init__(
            img_suffix='.jpg', seg_map_suffix='_labelTrainIds.png', **kwargs)
