# Copyright (c) OpenMMLab. All rights reserved.
from .builder import DATASETS
from .custom import CustomDataset


@DATASETS.register_module()
class Cable(CustomDataset):
    """电力场景 电线 dataset.
    """
    CLASSES = ('bg', 'cable')  # (背景，电线)

    PALETTE = [[127, 127, 127], [0, 0, 255]]

    def __init__(self, **kwargs):
        super(Cable, self).__init__(
            img_suffix='.jpg', seg_map_suffix='_labelTrainIds.png', **kwargs)
