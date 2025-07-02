import os
import mmcv
import torch

from mmseg.apis import inference_segmentor, init_segmentor, show_result_pyplot
from mmseg.core.evaluation import get_palette
import imageio
import cv2
from tqdm import tqdm
import numpy as np
from skimage import morphology
from sklearn.linear_model import LinearRegression
from collections import defaultdict

def pred():
    config = 'work_dirs/cable/upernetSwinB_TTPLA_pldu_peiwang0to2_v2/upernet_swin.py'
    checkpoint = 'work_dirs/cable/upernetSwinB_TTPLA_pldu_peiwang0to2_v2/latest.pth'
    save_root = 'work_dirs/cable/upernetSwinB_TTPLA_pldu_peiwang0to2_v2/DJI_test1'
    # mask_dir = 'work_dirs/v1011_f2t/0230/mask'
    opacity = 0.5
    device = 'cuda:0'
    PALETTE = [[127, 127, 127], [0, 0, 255]]

    mmcv.mkdir_or_exist(save_root)
    # mmcv.mkdir_or_exist(mask_dir)
    # build the model from a config file and a checkpoint file
    model = init_segmentor(config, checkpoint, device=device)

    # img_paths = glob(os.path.join('/home/zhaoxin/workspace/airiacv_predict/projects/project_peiWang/results/cable_patches/', '*'))
    img_paths = ['projects/cableSeg/data/cable_patches/微信截图_20240608153002.png']
    # img_paths = get_val_imgs(
    #     '/data/zhaoxin_data/dataset/Cable/peiWang/patch',
    #     '/data/zhaoxin_data/dataset/Cable/peiWang/patch/val.txt'
    # )

    for img_path in tqdm(img_paths):
        print(img_path)
        # test a single image
        result = inference_segmentor(model, img_path)
        mask = result[0]
        cv2.imwrite(os.path.join(save_root, os.path.basename(img_path)+'_mask.png'),mask)
        out_file = os.path.join(save_root, os.path.basename(img_path))
        # show the results
        show_result_pyplot(
            model,
            img_path,
            result,
            PALETTE,
            opacity=opacity,
            out_file=out_file)

class Cable(object):
    def __init__(self,pts) -> None:
        self.pts = pts
        self.k = None
        self.b = None
    def fit_line_svd(self, points):
        """使用SVD对给定的点进行直线拟合，返回斜率k和截距b"""
        # 均值中心化
        mean = np.mean(points, axis=0)
        points_centered = points - mean

        # 计算协方差矩阵
        S, U, vt = cv2.SVDecomp(points_centered)
        print(S[0]/S[1])

        # 主方向为奇异值分解的最后一个向量
        direction = vt[-1, :]

        # 计算斜率k和截距b
        k = direction[1] / direction[0]
        b = mean[1] - k * mean[0]
        self.k = k
        self.b = b
        return k, b

    def fit_line(self,points):
        """对给定的点进行直线拟合，返回斜率k和截距b"""
        x = points[:, 0].reshape(-1, 1)
        y = points[:, 1]
        model = LinearRegression().fit(x, y)
        k = model.coef_[0]
        b = model.intercept_
        self.k = k
        self.b = b
        return k, b

def merge_similar_lines(lines, slope_threshold=0.1, intercept_threshold=10):
    """合并斜率和截距相似的直线"""
    merged_lines = []
    for k, b in lines:
        found = False
        for mk, mb in merged_lines:
            if abs(mk - k) < slope_threshold and abs(mb - b) < intercept_threshold:
                found = True
                break
        if not found:
            merged_lines.append((k, b))
    return merged_lines

def extract_cable_instances():
    img_path = 'projects/cableSeg/data/cable_patches/微信截图_20240608153002.png'
    mask_path = 'work_dirs/cable/hrv2w18sFCN_s_TTPLA_pldu_peiwang0to2_v2/DJI_test1/微信截图_20240608153002.png_mask.png'
    debug_folder = 'work_dirs/cable/hrv2w18sFCN_s_TTPLA_pldu_peiwang0to2_v2/DJI_test1/微信截图_20240608153002'
    mmcv.mkdir_or_exist(debug_folder)
    
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path,cv2.IMREAD_GRAYSCALE)
    
    # skeleton0 = morphology.skeletonize(mask)
    # skeleton = skeleton0.astype(np.uint8)*255
    # cv2.imwrite(os.path.join(debug_folder,"skeleton.png"), skeleton)
    
    num_labels, labels_im = cv2.connectedComponents(mask)
    color_mask = np.zeros_like(img)
    for i in range(1, num_labels):
        color_mask[labels_im == i] = (np.random.rand(3) * 255).astype(np.uint8)
    colored_img = cv2.addWeighted(img, 0.5, color_mask, 0.5, 0)
    cv2.imwrite(os.path.join(debug_folder,'connected_region.png'), colored_img)

    cable_list = []
    for i in range(1, num_labels):
        mask = labels_im == i
        indice_list = np.where(mask==True)
        pts = np.vstack(indice_list[::-1]).transpose((1,0))
        cable = Cable(pts)
        # cable.fit_line_svd(cable.pts)
        cable.fit_line(cable.pts)
        cable_list.append(cable)
    #     line_param = fit_line(pts)
    #     line_list.append(line_param)
    # # merged_list_list = merge_similar_lines(line_list)
    
    # # 绘制直线
    for line in cable_list:
        k, b = line.k, line.b
        x1, y1 = 0, int(b)
        x2, y2 = 1000, int(k*1000+b)
        cv2.line(colored_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imwrite(os.path.join(debug_folder,'fited_lines.jpg'), colored_img)
    
    
    
    
    
    

if __name__ == "__main__":
    pred()
    # extract_cable_instances()