import torch
from mmcv import Config
from torch import nn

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

def test_process_pcd_yz_view():
    # pcd_paths = ['/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd_box2/lidar/scene371_lidar4.txt']

    with open('projects/pcd_seg/dataset/4cls/4channels/pcd_box_train.txt','r') as f:
        pcd_paths = f.readlines()
    from mmseg.utils.pcd_utils import process_pcd_v2
    for pcd_path in pcd_paths[:10]:
        pcd_path = pcd_path.strip()
        img, mask = process_pcd_v2(pcd_path, True, 'xz', label_map_dict = {3:0, 4:3, 5:0}, ignore_label=4, resolution=96)
        print(img.shape, mask.shape)

if __name__ == "__main__":
    # test_model()
    test_process_pcd_yz_view()