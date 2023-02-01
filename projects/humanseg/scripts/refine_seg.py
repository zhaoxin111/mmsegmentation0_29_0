import cv2
import os
import imageio
import numpy as np
import mmcv

video_path = 'projects/humanseg/test_data/videos/2022-11-21-14-33-10.mp4'
result_contour_path = 'projects/humanseg/results/model_mvObj_det/2022-11-21-14-33-10_result.mp4'
result_mask_path = 'projects/humanseg/results/model_mvObj_det/2022-11-21-14-33-10_mask.mp4'
seg_out_dir = 'work_dirs/coco19kP3mSupMpiiv3_hrw18_FCN/test_data/2022-11-21-14-33-10_mask'
refined_mask_dir = 'work_dirs/coco19kP3mSupMpiiv3_hrw18_FCN/test_data/2022-11-21-14-33-10_refined_mask2'

mmcv.mkdir_or_exist(refined_mask_dir)
reader = imageio.get_reader(video_path)
fps = reader.get_meta_data()['fps']
writer_contour = imageio.get_writer(result_contour_path, fps=fps)
writer_mask = imageio.get_writer(result_mask_path, fps=fps)
size = list(reader.get_meta_data()['size'])
duration = int(reader.get_meta_data()['duration'])
nframs = int(duration * fps)
size.append(3)
kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
kernel10 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
kernel20 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
kernel35 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
fgmk = np.zeros(size, np.uint8)
tracker = cv2.createBackgroundSubtractorMOG2(
    history=500, varThreshold=10, detectShadows=True)
tracker.setNMixtures(5)


def enlarge_head_mask(mask, kernel, ratio=0.35, thres=20):
    '''
    mask: person mask
    ratio: 额外膨胀的比例,比例=膨胀高度/身体高度
    thres: 人体头顶像素最小值,最好依据输入的mask调整
    '''
    # 计算X方向投影
    h, w = mask.shape[:2]
    proj = mask.sum(1)
    if sum(proj > thres) < h // 4: return mask

    head_y_top = np.arange(h)[proj > thres][0]
    head_y_bottom = min(head_y_top + int((h - head_y_top) * ratio), h - 1)
    mask_copy = mask.copy()
    # 将头部提取出来单独膨胀
    mask_copy[head_y_bottom:, ...] = 0
    mask_copy = cv2.morphologyEx(mask_copy, cv2.MORPH_DILATE, kernel)
    out = np.where((mask_copy + mask), 1, 0)
    return out.astype(np.uint8)


def show_seg_result(img, seg, opacity=0.5):
    palette = [[255, 255, 255], [0, 0, 255]]
    color_seg = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)
    for label, color in enumerate(palette):
        color_seg[seg == label, :] = color

    img = img * (1 - opacity) + color_seg * opacity
    img = img.astype(np.uint8)
    return img


def fuse_mask(mask_list):
    mask = np.stack(mask_list).sum(0)
    mask = np.where(mask > 0, 255, 0)
    return mask.astype(np.uint8)


def refine_seg(mv_obj_thres=127, num_fuse=2, min_size=2500):
    '''
    1. 借助运动目标分析弥补模型分割漏检部分
    2. 模型相邻帧mask融合
    mv_obj_thres: 混合高斯背景差分阴影阈值
    num_fuse: mask融合的前后帧数
    min_size: 最小人像mask面积
    '''
    seg_mask_list = []

    pb = mmcv.ProgressBar(nframs)
    for i in range(nframs):
        pb.update()
        img = reader.get_data(i)
        fgmk = tracker.apply(img)
        fgmk = cv2.morphologyEx(fgmk, cv2.MORPH_OPEN, kernel3)  # 去除噪点
        fgmk = cv2.morphologyEx(fgmk, cv2.MORPH_CLOSE, kernel3)
        fgmk = np.where(fgmk > mv_obj_thres, 255, 0)
        fgmk = fgmk.astype(np.uint8)
        contours, hierarchy = cv2.findContours(fgmk, cv2.RETR_TREE,
                                               cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(
            contours, key=lambda c: cv2.contourArea(c), reverse=True)
        mv_obj_mask = np.zeros_like(fgmk)
        cv2.drawContours(mv_obj_mask, contours[0:1], -1, (255, 255, 255), -1)
        mv_obj_mask = cv2.morphologyEx(mv_obj_mask, cv2.MORPH_DILATE, kernel10)

        if len(seg_mask_list) >= num_fuse:
            seg_mask_list.pop(0)
        cur_mask = cv2.imread(os.path.join(seg_out_dir, f'{i}.png'), 0)
        if (cur_mask > 0).sum() > min_size:

            seg_mask_list.append(cur_mask)
            mask = fuse_mask(seg_mask_list)
            if i > fps * 2:
                mask = np.where((mask + mv_obj_mask), 255, 0)
            mask = mask.astype(np.uint8)
        else:
            mask = cur_mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel35)
        mask = np.where(mask, 1, 0)
        img = show_seg_result(img, mask)

        writer_contour.append_data(img)
        writer_mask.append_data(mv_obj_mask)
        cv2.imwrite(os.path.join(refined_mask_dir, '%04d.png' % i), mask * 255)


refine_seg()