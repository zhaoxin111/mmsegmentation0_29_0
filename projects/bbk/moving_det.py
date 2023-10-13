import cv2
import os
import imageio
import numpy as np
import mmcv
# from refine_seg import show_seg_result

video_path = '/home/zhaoxin/workspace/mmclassification/projects/bbk/videos/video1.mp4'
result_mask_path = 'projects/bbk/result_moving_obj/video1.mp4'

reader = imageio.get_reader(video_path)
fps = reader.get_meta_data()['fps']
writer_mask = imageio.get_writer(result_mask_path, fps=fps)
size = list(reader.get_meta_data()['size'])
duration = int(reader.get_meta_data()['duration'])
nframs = int(duration * fps)
size.append(3)
kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
kernel10 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
fgmk = np.zeros(size, np.uint8)
tracker = cv2.createBackgroundSubtractorMOG2(
    history=500, varThreshold=10, detectShadows=True)

tracker.setNMixtures(5)


# tracker = cv2.createBackgroundSubtractorKNN(
#     history=3, dist2Threshold=2000, detectShadows=True)
def bgsubtrack():
    mv_obj_thres = 127
    cnt = 0
    pb = mmcv.ProgressBar(nframs)
    for i in range(nframs):
        pb.update()
        cnt += 1
        img = reader.get_data(i)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        fgmk = tracker.apply(img)
        fgmk = cv2.morphologyEx(fgmk, cv2.MORPH_OPEN, kernel3)  # 去除噪点
        fgmk = cv2.morphologyEx(fgmk, cv2.MORPH_CLOSE, kernel3)  # 填充
        fgmk = np.where(fgmk > mv_obj_thres, 255, 0)
        fgmk = fgmk.astype(np.uint8)
        # contours, hierarchy = cv2.findContours(fgmk, cv2.RETR_TREE,
        #                                        cv2.CHAIN_APPROX_SIMPLE)
        # contours = sorted(
        #     contours, key=lambda c: cv2.contourArea(c), reverse=True)
        # mv_obj_mask = np.zeros_like(fgmk)
        # # cv2.drawContours(mv_obj_mask, contours[0:1], -1, (255, 255, 255), -1)
        # mv_obj_mask = cv2.morphologyEx(mv_obj_mask, cv2.MORPH_DILATE, kernel5)

        # mv_obj_mask = np.where(mv_obj_mask >= 127, 1, 0).astype(np.uint8)
        # mv_obj_mask = show_seg_result(img, mv_obj_mask)
        fgmk = np.tile(fgmk[..., None], (1, 1, 3))
        out = np.concatenate([img, fgmk], 1)
        out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        writer_mask.append_data(out)


bgsubtrack()