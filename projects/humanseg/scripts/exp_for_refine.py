import sklearn
import cv2
import numpy as np
import os
from glob import glob
from refine_seg import show_seg_result
import mmcv
from time import time
import imageio
import matplotlib.pyplot as plt


def find_hand_by_face():
    img_face_path = 'projects/humanseg/test_data/hand/face4.png'
    test_img_folder = 'projects/humanseg/test_data/0230'
    result_save_folder = 'projects/humanseg/results/skin2/vis_skin'
    skin_mask_folder = 'projects/humanseg/results/skin2/skin_mask'
    mmcv.mkdir_or_exist(result_save_folder)
    mmcv.mkdir_or_exist(skin_mask_folder)
    img_face = cv2.imread(img_face_path)
    img_face_yuv = cv2.cvtColor(img_face, cv2.COLOR_BGR2YUV)
    mean = np.mean(img_face_yuv.reshape(-1, 3), 0)
    stddv = np.std(img_face_yuv.reshape(-1, 3), 0)

    range_uv_bound = mean[1:] - stddv[1:] * 1.5
    range_uv_upper = mean[1:] + stddv[1:] * 1.5

    # test_img_paths = glob(os.path.join(test_img_folder, '*'))
    test_img_paths = ['']
    for img_path in test_img_paths:
        img = cv2.imread(img_path)
        img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        # mask = np.bitwise_and(
        #     np.bitwise_and(range_uv_bound[0] < img_yuv[:, :, 1],
        #                    img_yuv[:, :, 1] < range_uv_upper[0]),
        #     np.bitwise_and(range_uv_bound[1] < img_yuv[:, :, 2],
        #                    img_yuv[:, :, 2] < range_uv_upper[1]))
        mask = np.sqrt(np.sum(
            (img_yuv[..., 1:] - mean[1:])**2, 2)) < np.sum(stddv[1:]) * 1
        # mask[~mask] = 0
        # mask[mask] = 255
        mask = mask.astype(np.uint8) * 255
        kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel5)  # 去除噪点
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel5)  # 填充
        mask = np.where(mask >= 127, 1, 0)
        img = show_seg_result(
            img, mask, palette=[[255, 255, 255], [0, 255, 0]])
        cv2.imwrite(f'{result_save_folder}/{os.path.basename(img_path)}', img)
        cv2.imwrite(f'{skin_mask_folder}/{os.path.basename(img_path)}',
                    mask * 255)


def grabcut():
    '''
    grabcut方式优化手持物边界,耗时太高,暂无法优化
    '''
    img_path = 'projects/humanseg/tmp/微信截图_20230220162448.png'
    img = cv2.imread(img_path)
    # img = cv2.resize(img, (27, 17))
    print(img.shape)
    h, w = img.shape[:2]
    mask = np.zeros(img.shape[:2], np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    rect = (1, 1, w - 1, h - 1)
    t1 = time()
    cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
    t2 = time()
    print(t2 - t1)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    # img = img * mask2[:, :, np.newaxis]
    img = show_seg_result(img, mask2)
    cv2.imwrite(
        f'projects/humanseg/results/grabcut/{os.path.basename(img_path)}', img)


def refine_boundary():
    '''
    1.通过人体预测mask找出白板均值mean
    2.通过mean修正mask周边白板
    '''
    video_path = 'projects/humanseg/test_data/videos/20230210161142.mp4'
    mask_path = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/test_data/20230210161142_mask/83.png'
    size = (int(256 * 1.7), 256)

    reader = imageio.get_reader(video_path)
    img = reader.get_data(83)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    mask = cv2.imread(mask_path)
    img_ori_size = img.shape[:2]
    img = cv2.resize(img, size)
    mask = cv2.resize(mask, size)
    img = cv2.blur(img, (3, 3))
    # img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    img_yuv = img

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 30))
    mask_dilate = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
    # mask_erode = cv2.morphologyEx(mask, cv2.MORPH_ERODE, kernel)

    # mask_boundary = mask_dilate - mask_erode
    # mask_boundary = np.where(mask_boundary >= 127, 1, 0)
    # img = show_seg_result(img, mask_boundary[..., 0])
    # cv2.imwrite('projects/humanseg/results/boundary/out.jpg', img)
    mask_wb = np.where(mask_dilate >= 127, 0, 1).astype(np.uint8)
    img_wb_YUV = (img_yuv * mask_wb).astype(np.uint8)
    # wb_UV_mean = np.mean(img_wb_YUV.reshape(-1, 3), 0)
    # wb_UV_std = np.std(img_wb_YUV.reshape(-1, 3), 0)
    wb_YUV_mean, wb_YUV_std = cv2.meanStdDev(img_wb_YUV, mask=mask_wb[..., 0])

    wb_YUV_mean = wb_YUV_mean[..., 0]
    wb_YUV_std = wb_YUV_std[..., 0]

    ratio = 0.5
    range_yuv_bound = wb_YUV_mean - wb_YUV_std * ratio
    range_yuv_upper = wb_YUV_mean + wb_YUV_std * ratio

    # pred_wb_mask = np.bitwise_and(
    #     np.bitwise_and(range_yuv_bound[0] < img_yuv[:, :, 1],
    #                    img_yuv[:, :, 1] < range_yuv_upper[0]),
    #     np.bitwise_and(range_yuv_bound[1] < img_yuv[:, :, 2],
    #                    img_yuv[:, :, 2] < range_yuv_upper[1]))
    pred_wb_mask = np.sqrt(np.sum((img_yuv[..., 0:] - wb_YUV_mean[0:])**2,
                                  2)) < np.sum(wb_YUV_std[0:]) * ratio
    pred_wb_mask[pred_wb_mask] = 1
    pred_wb_mask[~pred_wb_mask] = 0
    img = show_seg_result(
        img, pred_wb_mask, palette=[[255, 255, 255], [0, 255, 0]])
    cv2.imwrite('projects/humanseg/results/boundary/wb_rgb.jpg', img)


def refine_boundary_v2():
    '''
    直接判断点与白板中心/人体中心的距离关系来确定类别
    '''
    video_path = 'projects/humanseg/test_data/videos/20230210161142.mp4'
    mask_path = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/test_data/20230210161142_mask/183.png'
    size = (int(256 * 1.7), 256)

    reader = imageio.get_reader(video_path)
    img = reader.get_data(183)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    mask = cv2.imread(mask_path)
    img_ori_size = img.shape[:2]
    img = cv2.resize(img, size)
    mask = cv2.resize(mask, size)
    # img = cv2.blur(img, (3, 3))
    img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)

    # kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 30))
    # mask_dilate = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
    # mask_erode = cv2.morphologyEx(mask, cv2.MORPH_ERODE, kernel)

    # mask_boundary = mask_dilate - mask_erode
    # mask_boundary = np.where(mask_boundary >= 127, 1, 0)
    # img = show_seg_result(img, mask_boundary[..., 0])
    # cv2.imwrite('projects/humanseg/results/boundary/out.jpg', img)
    mask_wb = np.where(mask >= 127, 0, 1).astype(np.uint8)
    mask_person = np.where(mask >= 127, 1, 0).astype(np.uint8)
    # img_wb_YUV = (img_yuv * mask_wb).astype(np.uint8)

    # wb_UV_mean = np.mean(img_wb_YUV.reshape(-1, 3), 0)
    # wb_UV_std = np.std(img_wb_YUV.reshape(-1, 3), 0)
    img_stack = np.concatenate([img, img_yuv], -1)
    wb_YUV_mean, wb_YUV_std = cv2.meanStdDev(img_stack, mask=mask_wb[..., 0])
    person_YUV_mean, person_YUV_std = cv2.meanStdDev(
        img_stack, mask=mask_person[..., 0])

    wb_YUV_mean = wb_YUV_mean[..., 0]
    wb_YUV_std = wb_YUV_std[..., 0]
    person_YUV_mean = person_YUV_mean[..., 0]
    person_YUV_std = person_YUV_std[..., 0]

    dist_wb = np.sum(np.abs(img_stack - wb_YUV_mean)[..., :], 2)
    dist_person = np.sum(np.abs(img_stack - person_YUV_mean)[..., :], 2)
    pred_wb_mask = dist_person > dist_wb

    # ratio = 0.5
    # range_yuv_bound = wb_YUV_mean - wb_YUV_std * ratio
    # range_yuv_upper = wb_YUV_mean + wb_YUV_std * ratio

    # pred_wb_mask = np.bitwise_and(
    #     np.bitwise_and(range_yuv_bound[0] < img_yuv[:, :, 1],
    #                    img_yuv[:, :, 1] < range_yuv_upper[0]),
    #     np.bitwise_and(range_yuv_bound[1] < img_yuv[:, :, 2],
    #                    img_yuv[:, :, 2] < range_yuv_upper[1]))

    # pred_wb_mask = np.sqrt(np.sum((img_yuv[..., 0:] - wb_YUV_mean[0:])**2,
    #                               2)) < np.sum(wb_YUV_std[0:]) * ratio
    pred_wb_mask[pred_wb_mask] = 1
    pred_wb_mask[~pred_wb_mask] = 0
    img = show_seg_result(
        img, pred_wb_mask, palette=[[255, 255, 255], [0, 255, 0]])
    cv2.imwrite('projects/humanseg/results/boundary/wb_knn_stack.jpg', img)


def refine_boundary_v3():
    '''
    1. 找出人像边界区域
    2. 直方图过滤出非白板点
    '''
    img_path = 'projects/humanseg/test_data/hand/test_imgs/微信截图_20230213142138.png'
    mask_path = 'projects/humanseg/test_data/hand/test_imgs_mask/微信截图_20230213142138.png'
    size = (int(256 * 1.7), 256)

    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path)
    img_ori_size = img.shape[:2]
    img = cv2.resize(img, size)
    mask = cv2.resize(mask, size)
    # img = cv2.blur(img, (3, 3))
    img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    # img_yuv = img

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 30))
    mask_dilate = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
    # mask_erode = cv2.morphologyEx(mask, cv2.MORPH_ERODE, kernel)

    # mask_boundary = mask_dilate - mask_erode
    # mask_boundary = np.where(mask_boundary >= 127, 1, 0)
    # img = show_seg_result(img, mask_boundary[..., 0])
    # cv2.imwrite('projects/humanseg/results/boundary/out.jpg', img)
    mask_wb = np.where(mask_dilate >= 127, 0, 1).astype(np.uint8)
    img_wb_YUV = (img_yuv * mask_wb).astype(np.uint8)
    # wb_UV_mean = np.mean(img_wb_YUV.reshape(-1, 3), 0)
    # wb_UV_std = np.std(img_wb_YUV.reshape(-1, 3), 0)
    wb_YUV_mean, wb_YUV_std = cv2.meanStdDev(img_wb_YUV, mask=mask_wb[..., 0])

    wb_YUV_mean = wb_YUV_mean[..., 0]
    wb_YUV_std = wb_YUV_std[..., 0]

    ratio = 1
    range_yuv_bound = wb_YUV_mean - wb_YUV_std * ratio
    range_yuv_upper = wb_YUV_mean + wb_YUV_std * ratio

    # pred_wb_mask = np.bitwise_and(
    #     np.bitwise_and(range_yuv_bound[0] < img_yuv[:, :, 1],
    #                    img_yuv[:, :, 1] < range_yuv_upper[0]),
    #     np.bitwise_and(range_yuv_bound[1] < img_yuv[:, :, 2],
    #                    img_yuv[:, :, 2] < range_yuv_upper[1]))
    pred_wb_mask = np.sqrt(np.sum((img_yuv[..., 0:] - wb_YUV_mean[0:])**2,
                                  2)) < np.sum(wb_YUV_std[0:]) * ratio
    pred_wb_mask[pred_wb_mask] = 1
    pred_wb_mask[~pred_wb_mask] = 0
    img = show_seg_result(
        img, pred_wb_mask, palette=[[255, 255, 255], [0, 255, 0]])
    cv2.imwrite(
        f'projects/humanseg/results/boundary/{os.path.basename(img_path)}',
        img)


def SLIC():
    '''
    基于超像素的图像分割
    '''
    video_path = 'projects/humanseg/test_data/videos/20230210161142.mp4'
    mask_path = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/test_data/20230210161142_mask/83.png'
    size = (int(256 * 1.7), 256)

    reader = imageio.get_reader(video_path)
    img = reader.get_data(83)
    #初始化slic项，超像素平均尺寸20（默认为10），平滑因子20
    slic = cv2.ximgproc.createSuperpixelSLIC(img, region_size=20, ruler=20.0)
    slic.iterate(10)  #迭代次数，越大效果越好
    mask_slic = slic.getLabelContourMask()  #获取Mask，超像素边缘Mask==1
    label_slic = slic.getLabels()  #获取超像素标签
    number_slic = slic.getNumberOfSuperpixels()  #获取超像素数目
    mask_inv_slic = cv2.bitwise_not(mask_slic)
    img_slic = cv2.bitwise_and(img, img, mask=mask_inv_slic)  #在原图上绘制超像素边界
    cv2.imwrite('projects/humanseg/results/boundary/SLIC.jpg', img_slic)


def det_edge():
    img_folder = 'projects/humanseg/test_data/hand/test_imgs'
    for img_name in os.listdir(img_folder):
        img_path = os.path.join(img_folder, img_name)
        gray = cv2.imread(img_path, 0)
        # gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        t1 = time()
        edges = cv2.Canny(gray, 50, 200)
        t2 = time()
        print(t2 - t1)
        edges = np.concatenate([gray, edges], 0)
        cv2.imwrite(f'projects/humanseg/results/edges/{img_name}', edges)


def CLAHE():
    img_path = 'projects/humanseg/test_data/hand/test_imgs/微信截图_20230213112933.png'
    bgr = cv2.imread(img_path)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    lab_planes = list(cv2.split(lab))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    lab_planes[0] = clahe.apply(lab_planes[0])

    lab = cv2.merge(lab_planes)

    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    cv2.imwrite('projects/humanseg/results/tmp/微信截图_20230213112933_clahe.jpg',
                bgr)


def extract_skeleton():
    '''
    1. 提取人像骨架
    2. 依据人像mask定位躯干,将躯干部分骨架踢除,将最远离躯干的骨架点作为手
    3. 对手区域mask膨胀
    '''
    from skimage import morphology
    img_folder = 'projects/humanseg/test_data/0230'
    mask_folder = 'projects/humanseg/results/0230/mask'
    for img_name in os.listdir(img_folder):
        img_path = os.path.join(img_folder, img_name)
        mask_path = os.path.join(mask_folder, img_name)

        size = (int(56 * 1.7), 56)
        img_ori = cv2.imread(img_path)
        h, w = img_ori.shape[:2]
        gray = cv2.imread(mask_path, 0)
        gray = cv2.resize(gray, size)
        gray = np.where(gray >= 127, 1, 0)
        t1 = time()
        skeleton0 = morphology.skeletonize(gray)
        t2 = time()
        print(t2 - t1)
        skeleton = skeleton0.astype(np.uint8)
        skeleton = cv2.resize(skeleton, (w, h))
        img2 = show_seg_result(img_ori, skeleton)
        cv2.imwrite(
            f"projects/humanseg/results/skeleton/{os.path.basename(img_path)}",
            img2)


def binary_img_THRESH_OTSU():
    img_folder = 'projects/humanseg/test_data/hand/test_imgs'
    mask_folder = 'projects/humanseg/test_data/hand/test_imgs_mask'
    skin_folder = ''
    size = (int(480 * 1.7), 480)
    for img_name in os.listdir(img_folder):
        # for img_name in ['微信截图_20230213112933.png']:
        img_path = os.path.join(img_folder, img_name)
        mask_path = os.path.join(mask_folder, img_name)
        img = cv2.imread(img_path)
        img = cv2.resize(img, size)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # skin_mask = cv2.imread(os.path.join(skin_folder, img_name), 0)
        # img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        # ret2, th2 = cv2.threshold(gray, 0, 255,
        #                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # mask = np.where(th2 >= 127, 0, 1)
        # img = show_seg_result(img, mask)
        mask = cv2.imread(mask_path, 0)
        mask = cv2.resize(mask, size)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (60, 60))
        mask_dilate = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
        boundary_mask = np.where((mask_dilate - mask) >= 127, 1,
                                 0).astype(np.uint8)
        vis_boundary = show_seg_result(img.copy(), boundary_mask)
        cv2.imwrite(f'projects/humanseg/results/binary/boundry_{img_name}',
                    vis_boundary)

        # hist = cv2.calcHist([img_yuv[..., 1]], [0], boundary_mask, [256],
        #                     [0, 256])
        hist = cv2.calcHist([gray], [0], boundary_mask, [256], [0, 256])
        hist_copy = hist.copy()
        hist_copy[:100] = 0  # 白板灰度值一般不低于100
        hist_copy[235:] = 0
        wb_pixel = np.argmax(hist_copy)
        # hand_mask = np.bitwise_and(wb_pixel - 3 < img_yuv[..., 1],
        #                            img_yuv[..., 1] < wb_pixel + 3)
        hand_mask = np.bitwise_and(wb_pixel - 50 < gray, gray < wb_pixel + 50)
        hand_mask = np.where(hand_mask, 0, 1)
        boundary_non_wb_mask = np.bitwise_and(hand_mask, boundary_mask)
        img = show_seg_result(img, boundary_non_wb_mask)

        plt.cla()
        plt.plot(hist)
        plt.savefig(f'projects/humanseg/results/binary/hist_{img_name}')

        cv2.imwrite(f'projects/humanseg/results/binary/{img_name}', img)


def extract_gradient():
    img_folder = 'projects/humanseg/test_data/0230'
    save_folder = 'projects/humanseg/results/gradient'
    for img_name in os.listdir(img_folder):
        img_path = os.path.join(img_folder, img_name)
        img = cv2.imread(img_path, 0)
        sobelx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
        sobely = cv2.Sobel(img, cv2.CV_32F, 0, 1)

        sobelxy = np.sqrt(sobelx * sobelx + sobely * sobely)
        out = sobelxy.astype(np.uint8)
        kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        # out = cv2.Laplacian(img, -1)
        ret2, out = cv2.threshold(out, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)  # 去除噪点
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel7)  # 填充
        out = cv2.morphologyEx(out, cv2.MORPH_DILATE, kernel7)  # 填充
        out = np.concatenate([img, out], 0)
        cv2.imwrite(f'{save_folder}/{img_name}', out)


if __name__ == "__main__":
    find_hand_by_face()
    # grabcut()
    # refine_boundary()
    # refine_boundary_v2()
    # refine_boundary_v3()
    # SLIC()
    # det_edge()
    # CLAHE()
    # extract_skeleton()
    # binary_img_THRESH_OTSU()
    # extract_gradient()