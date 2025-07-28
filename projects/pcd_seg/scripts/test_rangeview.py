from mmseg.apis import inference_segmentor, init_segmentor, show_result_pyplot
import pdb
import numpy as np
import cv2
import os
import mmcv
from typing import DefaultDict
from tqdm import tqdm
import torch
from mmseg.datasets.pipelines.loading import transform_occupancy
from glob import glob
from mmseg.core.hook.qat_hook import _prepare_qat_model
from mmcv.runner import load_checkpoint
import time
from mmseg.datasets.pipelines.loading import pcd2img_corrected, rangview2pcd
from mmseg.datasets.builder import build_dataset
from mmcv import Config
import shutil
from projects.pcd_seg.scripts.test import get_rotation_mat

def colorize_mask(mask):
    PALETTE = [
        [255, 0, 255],  # 蓝色 背景
        [0, 255, 0],  # 绿色 吊物
        [0, 0, 255],  # 红色 吊臂
        [255, 0, 0]]  # 吊绳
    h, w = mask.shape[:2]
    pred_vis_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for i, color in enumerate(PALETTE):
        pred_vis_mask[mask == i] = color
    return pred_vis_mask

def livox2RDF(pcd):
    """将点云从览沃坐标系转到相机坐标系"""
    R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
    pcd[:,:3] = pcd[:,:3].dot(R.T)
    return pcd

class Engine(object):
    def __init__(self, model_cfg, model_ckpt,device='cuda:0'):
        model = init_segmentor(model_cfg, model_ckpt, device=device)
        model.eval()
        self.model = model
        self.device = device
        self.cfg = Config.fromfile(model_cfg)

    
    def predict(self, input_data):
        input_data = torch.tensor(
                input_data, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            pred_logits = self.model.forward_dummy(
                input_data)[0].detach().cpu().numpy()
        pred_mask = np.argmax(pred_logits, axis=0)
        return pred_mask

    def preprocess(self,input_data):
        """将点云转至rangeview

        Args:
            input_data (_type_): RDF坐标系下的点云
        """
        pcd = input_data[:,:3]
        if input_data.shape[1]>3:
            labels = input_data[:,3]

            for key in self.cfg.label_map_dict.keys():
                labels[labels == key] = self.cfg.label_map_dict[key]
        else:
            labels = None
        img, mask = pcd2img_corrected(pcd, labels, IMG_H=self.cfg.resolution, IMG_W=self.cfg.resolution, ignore_label=self.cfg.ignore_index)
        img = np.transpose(img[None, ...], axes=[0, 3, 1, 2])
        return img, mask

    def postprocess(self, pred_mask, pcd):
        """依据预测的mask给点云上色

        Args:
            pred_mask (_type_): 预测的mask
            pcd (_type_): 点云
        """
        pcd = rangview2pcd(pcd, pred_mask, self.cfg.resolution, self.cfg.resolution)
        return pcd
    


def browse_dataset():
    config_path = 'projects/pcd_seg/configs/rangeview.py'
    cfg = Config.fromfile(config_path)
    resolution = cfg.resolution
    dataset = build_dataset(cfg.data.train)
    save_folder = 'work_dirs/pcd/rangeview/train_masks'
    shutil.rmtree(save_folder, ignore_errors=True)
    mmcv.mkdir_or_exist(save_folder)

    for idx in tqdm(range(100)):
        item = dataset[idx]
        mask = item['gt_semantic_seg'].data[0].numpy()
        file_name = os.path.basename(item['img_metas'].data['filename']).split('.')[0]
        vis_mask = colorize_mask(mask)
        img = item['img'].data[0].numpy()
        # 伪彩色img
        img = cv2.applyColorMap(
            cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U), 
            cv2.COLORMAP_JET
        )
        cv2.imwrite(os.path.join(save_folder, f'{file_name}_mask.jpg'), vis_mask)
        cv2.imwrite(os.path.join(save_folder, f'{file_name}_img.jpg'), img)


def test_inference():
    LIVOX2RDF = True
    model_cfg = 'work_dirs/pcd/rangeview/wignore_dataaug/rangeview.py'
    model_ckpt = 'work_dirs/pcd/rangeview/wignore_dataaug/latest.pth'
    engine = Engine(model_cfg, model_ckpt)
    pcd_path = 'projects/pcd_seg/dataset/debug/livox/0_5_non_ground.txt'
    result_folder = 'work_dirs/pcd/rangeview/wignore_dataaug/results'

    mmcv.mkdir_or_exist(result_folder)
    file_name = os.path.basename(pcd_path).split('.')[0]
    if pcd_path.endswith('txt'):
        pcd = np.loadtxt(pcd_path)
    elif pcd_path.endswith('ply'):
        # use open3d load ply
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(pcd_path)
        pcd = np.asarray(pcd.points)

    if LIVOX2RDF:
        pcd = livox2RDF(pcd)
    img,GT = engine.preprocess(pcd)
    pred_mask = engine.predict(img)
    
    valid_region = img[0,0]!=0
    pred_mask[~valid_region] = -1

    pcd_color = engine.postprocess(pred_mask, pcd[:,:3])
    # vis
    # vis_gt = colorize_mask(GT)
    vis_pred = colorize_mask(pred_mask)
    cv2.imwrite(f'{result_folder}/{file_name}_pred.jpg', vis_pred)
    # cv2.imwrite(f'{result_folder}/{file_name}_gt.jpg', vis_gt)
    np.savetxt(f'{result_folder}/{file_name}_pred.txt', pcd_color)

if __name__ == "__main__":
    # browse_dataset()    
    test_inference()
