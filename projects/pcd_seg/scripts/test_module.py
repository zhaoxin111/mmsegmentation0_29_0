import torch
from mmcv import Config
from torch import nn
import numpy as np

from mmseg.models import build_segmentor
from tests.test_models.test_segmentors.utils import _demo_mm_inputs


def _segmentor_forward_train_test(segmentor):
    if isinstance(segmentor.decode_head, nn.ModuleList):
        num_classes = segmentor.decode_head[-1].num_classes
    else:
        num_classes = segmentor.decode_head.num_classes
    # batch_size=2 for BatchNorm
    mm_inputs = _demo_mm_inputs((2, 224, 224, 224), num_classes=num_classes)

    # imgs = mm_inputs.pop('imgs')
    imgs = torch.randn((2, 224, 224, 224))
    img_metas = mm_inputs.pop('img_metas')
    # gt_semantic_seg = mm_inputs['gt_semantic_seg']
    gt_semantic_seg = torch.randint(0, 6, (2, 224 * 224, 224))

    # convert to cuda Tensor if applicable
    if torch.cuda.is_available():
        segmentor = segmentor.cuda()
        imgs = imgs.cuda()
        gt_semantic_seg = gt_semantic_seg.cuda()

    # Test forward train
    losses = segmentor.forward(
        imgs, img_metas, gt_semantic_seg=gt_semantic_seg, return_loss=True)
    assert isinstance(losses, dict)

    # Test train_step
    data_batch = dict(
        img=imgs, img_metas=img_metas, gt_semantic_seg=gt_semantic_seg)
    outputs = segmentor.train_step(data_batch, None)
    assert isinstance(outputs, dict)
    assert 'loss' in outputs
    assert 'log_vars' in outputs
    assert 'num_samples' in outputs

    # Test val_step
    with torch.no_grad():
        segmentor.eval()
        data_batch = dict(
            img=imgs, img_metas=img_metas, gt_semantic_seg=gt_semantic_seg)
        outputs = segmentor.val_step(data_batch, None)
        assert isinstance(outputs, dict)
        assert 'loss' in outputs
        assert 'log_vars' in outputs
        assert 'num_samples' in outputs

    # Test forward simple test
    with torch.no_grad():
        segmentor.eval()
        # pack into lists
        img_list = [img[None, :] for img in imgs]
        img_meta_list = [[img_meta] for img_meta in img_metas]
        segmentor.forward(img_list, img_meta_list, return_loss=False)

    # Test forward aug test
    with torch.no_grad():
        segmentor.eval()
        # pack into lists
        img_list = [img[None, :] for img in imgs]
        img_list = img_list + img_list
        img_meta_list = [[img_meta] for img_meta in img_metas]
        img_meta_list = img_meta_list + img_meta_list
        segmentor.forward(img_list, img_meta_list, return_loss=False)


def test_head():
    from mmseg.models.decode_heads.fcn_head import FCNHead_occupancy_QAT
    x = torch.randn((2, 3, 24, 24))
    model = FCNHead_occupancy_QAT(224, 3, 1)
    model(x)


def test_model():
    cfg = Config.fromfile(
        'projects/pcd_seg/configs/hrw18_fcn_occupancy_qat.py')
    segmentor = build_segmentor(cfg.model)
    _segmentor_forward_train_test(segmentor)

def test_process_livox_pcd():
    # pcd_paths = ['/workspace/datasets/project_leser_eye/bohai_data/20250710/0818080125010006_147/bag_20250702_085311/propagated_merged_labeled_pcd/000160.txt']

    with open('projects/pcd_seg/dataset/4cls/4channels/livox_trainv1_onlydiaowu.txt','r') as f:
        pcd_paths = f.readlines()
        np.random.shuffle(pcd_paths)
    from mmseg.utils.pcd_utils import process_livox_pcd, process_synthetic_pcd
    for pcd_path in pcd_paths[:10]:
        pcd_path = pcd_path.strip()
        img, mask = process_livox_pcd(pcd_path, False, 'xy', label_map_dict = None, ignore_label=4, resolution=224)
        

def test_process_synthetic_pcd():
    pcd_file = '/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd_box/lidar/scene68_lidar3.txt'
    from mmseg.utils.pcd_utils import process_synthetic_pcd
    img, mask = process_synthetic_pcd(pcd_file, False, 'xy', label_map_dict = {3:0, 4:3, 5:0}, ignore_label=4, resolution=224)

if __name__ == "__main__":
    # test_model()
    # test_process_livox_pcd()
    test_process_synthetic_pcd()