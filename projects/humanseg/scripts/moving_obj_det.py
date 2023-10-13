import cv2
import os
import imageio
import numpy as np
import mmcv
from refine_seg import show_seg_result

video_path = 'projects/humanseg/test_data/videos/方寸前景消除测试影片_20230117.avi'
result_mask_path = 'projects/humanseg/results/movingObj_det/方寸前景消除测试影片_20230117_MOG.mp4'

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
    mv_obj_thres = 50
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
        contours, hierarchy = cv2.findContours(fgmk, cv2.RETR_TREE,
                                               cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(
            contours, key=lambda c: cv2.contourArea(c), reverse=True)
        mv_obj_mask = np.zeros_like(fgmk)
        cv2.drawContours(mv_obj_mask, contours[0:1], -1, (255, 255, 255), -1)
        mv_obj_mask = cv2.morphologyEx(mv_obj_mask, cv2.MORPH_DILATE, kernel5)

        mv_obj_mask = np.where(mv_obj_mask >= 127, 1, 0).astype(np.uint8)
        mv_obj_mask = show_seg_result(img, mv_obj_mask)
        writer_mask.append_data(mv_obj_mask)


def flowtrack():
    frame1 = reader.get_data(0)
    prvs = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    hsv = np.zeros_like(frame1)
    hsv[..., 1] = 255

    nframs = int(fps) * int(duration)
    for i in range(1, nframs):
        # if i > fps * 20: break
        frame2 = reader.get_data(i)
        next = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prvs, next, None, 0.5, 3, 15, 3, 5,
                                            1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        draw = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        draw = cv2.morphologyEx(draw, cv2.MORPH_OPEN, kernel)
        draw = cv2.threshold(draw, 25, 255, cv2.THRESH_BINARY)[1]

        # contours, hierarchy = cv2.findContours(draw, cv2.RETR_TREE,
        #                                        cv2.CHAIN_APPROX_SIMPLE)
        # # contours.sort(key=lambda c: cv2.contourArea(c), reverse=True)
        # # print(contours.shape)
        # contours = sorted(
        #     contours, key=lambda c: cv2.contourArea(c), reverse=True)

        # cv2.drawContours(frame2, contours[0:1], -1, (0, 0, 255), cv2.FILLED)

        # frame2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2BGR)
        writer_mask.append_data(draw)


# flowtrack()
def rgb2yuv():
    u_out = imageio.get_writer(
        '/home/zhaoxin/workspace/mmsegmentation/projects/humanseg/results/movingObj_det/U.mp4',
        fps=fps)
    v_out = imageio.get_writer(
        '/home/zhaoxin/workspace/mmsegmentation/projects/humanseg/results/movingObj_det/V.mp4',
        fps=fps)
    y_out = imageio.get_writer(
        '/home/zhaoxin/workspace/mmsegmentation/projects/humanseg/results/movingObj_det/Y.mp4',
        fps=fps)
    nframs = int(fps) * int(duration)
    for i in range(nframs):
        if i > fps * 10: break
        img = reader.get_data(i)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
        u_out.append_data(img[..., 1])
        v_out.append_data(img[..., 2])
        y_out.append_data(img[..., 0])


def gen_mask_byYUV():
    out = imageio.get_writer(
        '/home/zhaoxin/workspace/mmsegmentation/projects/humanseg/results/movingObj_det/yuv_masks.mp4',
        fps=fps)
    print('fps: ', fps)
    bg_frame = reader.get_data(30)
    bg_frame_yuv = cv2.cvtColor(bg_frame, cv2.COLOR_RGB2YUV)
    bg_frame_lab = cv2.cvtColor(bg_frame, cv2.COLOR_RGB2LAB)
    bg_frame_ycrcb = cv2.cvtColor(bg_frame, cv2.COLOR_RGB2YCrCb)
    bg_uv = [
        # np.median(list(bg_frame_yuv[..., 0].reshape(-1))),
        np.median(list(bg_frame_yuv[..., 1].reshape(-1))),
        np.median(list(bg_frame_yuv[..., 2].reshape(-1))),
        # np.median(list(bg_frame_lab[..., 1].reshape(-1))),
        # np.median(list(bg_frame_lab[..., 2].reshape(-1))),
        # np.median(list(bg_frame_ycrcb[..., 1].reshape(-1))),
        # np.median(list(bg_frame_ycrcb[..., 2].reshape(-1))),
    ]
    bg_frame = np.array(bg_uv)[None, None, :]

    # bg_uv = bg_frame_yuv[180:181, 250:251, 1:]
    print(bg_uv)

    nframs = int(fps) * int(duration)
    for i in range(nframs):
        if i > fps * 30: break
        img = reader.get_data(i)
        img_yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
        # img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        # img_ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        # mix = np.concatenate(
        #     [img_yuv[..., 1:], img_lab[..., 1:], img_ycrcb[..., 1:]], -1)
        # dist = np.sqrt(np.sum((mix - bg_uv)**2, -1))
        dist = np.sqrt(np.sum((img_yuv[..., 1:] - bg_uv)**2, -1))
        mask = (dist > 20).astype(np.uint8) * 255
        out.append_data(mask)


if __name__ == "__main__":
    # gen_mask_byYUV()
    bgsubtrack()