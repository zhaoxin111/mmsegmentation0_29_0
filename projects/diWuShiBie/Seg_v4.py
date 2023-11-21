import laspy
import numpy as np
from numba import jit
from pylab import *  # 支持中文
from osgeo import gdal
# from sknw import build_sknw
from skimage.morphology import skeletonize

from sklearn.cluster import DBSCAN
import os
import pdb
from tqdm import tqdm
import mmcv
from glob import glob
from scripts.process_data import read_tfw
from time import time

os.environ['CV_IO_MAX_IMAGE_PIXELS'] = str(1125899906842624)
os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = str(1125899906842624)
# os.environ['OPENCV_IO_MAX_IMAGE_WIDTH'] = pow(2, 50).__str__()
import cv2
import math
import numbers
import torchvision.transforms as transforms
import onnxruntime
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import copy
from numba.typed import List
from out_dwg import cont_class_object_build_v3, cont_class_object_road_v3, cont_class_object_water_v3, cont_class_object_tower_tree_plant_v3, extract_power_line_v5


def test_v2_findtower2_big_merge_full_v4(las_file, tif_file, onnx_file,
                                         out_file):
    pass


@jit(nopython=True)
def hight_neibor_diff_layer(array_input, array_output, next_array):
    '''
    依据高程信息计算梯度
    对高程差小于-20的看做疑似塔的像素点
    '''
    for item in arange(0, array_input.shape[0], 2500):
        # 计算差值
        tmp_array = next_array[item:item + 2500] - array_input[item:item +
                                                               2500]
        array_output[item:item + 2500][tmp_array < -20] = 1


@jit(nopython=True)
def hight_neibor_diff_layer2(array_input, array_output, next_array):
    # 高程梯度加上分层处理
    for item in arange(0, array_input.shape[0], 2500):
        tmp_array = next_array[item:item + 2500] - array_input[item:item +
                                                               2500]
        array_output[item:item + 2500][tmp_array < -3] = 1


@jit(nopython=True)
def copy_acc(x, y, imgg, imgg1):
    for idx in range(len(x)):
        imgg[x[idx], y[idx], :] = imgg1[x[idx], y[idx], :]


@jit(nopython=True)
def Point2plane(xx, yy, zz, a, b, c, d, e, f, mask, height_diff_array_flag,
                idx_list):
    # item = 0
    # index_list = []
    # index_list_next = []
    # step1:点云展开为二维平面
    # x,y为影像坐标
    # lo = a+b*x+c*y 纬度
    # la = d+e*x+f*y 经度
    for idx in idx_list:
        lo = xx[idx]
        la = yy[idx]
        # 经纬度转换为图片坐标
        x = int((f * lo - c * la - a * f + c * d) / (b * f - c * e))
        y = int((e * lo - b * la - a * e + b * d) / (c * e - b * f))
        if (x < mask.shape[0] and x >= 0 and y < mask.shape[1] and y >= 0):
            # 增加一个判决，如果两个区域对应同一个x,y；那么赋值为1的不能被覆盖掉
            if mask[x][y][0] < height_diff_array_flag[idx]:
                mask[x][y][0] = height_diff_array_flag[idx]


@jit(nopython=True)
def Point2planeZz(xx, yy, zz, a, b, c, d, e, f, mask, height_diff_array_flag,
                  idx_list):
    # item = 0
    # index_list = []
    # index_list_next = []
    # step1:点云展开为二维平面
    # x,y为影像坐标
    # lo = a+b*x+c*y
    # la = d+e*x+f*y
    for idx in idx_list:
        lo = xx[idx]
        la = yy[idx]
        x = int((f * lo - c * la - a * f + c * d) / (b * f - c * e))
        y = int((e * lo - b * la - a * e + b * d) / (c * e - b * f))
        if (x < mask.shape[0] and x >= 0 and y < mask.shape[1] and y >= 0):
            # 增加一个判决，如果两个区域对应同一个x,y；那么赋值为1的不能被覆盖掉
            if mask[x][y][0] < zz[idx]:
                mask[x][y][0] = zz[idx]


class ONNXModel():

    def __init__(self, onnx_path):
        """
        :param onnx_path:
        """
        # self.onnx_session = onnxruntime.InferenceSession(onnx_path, providers=['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.onnx_session = onnxruntime.InferenceSession(
            onnx_path, providers=['CUDAExecutionProvider'])
        # print(self.onnx_session.get_providers())
        self.input_name = self.get_input_name(self.onnx_session)
        self.output_name = self.get_output_name(self.onnx_session)
        # print("input_name:{}".format(self.input_name))
        # print("output_name:{}".format(self.output_name))

    def get_output_name(self, onnx_session):
        """
        output_name = onnx_session.get_outputs()[0].name
        :param onnx_session:
        :return:
        """
        output_name = []
        for node in onnx_session.get_outputs():
            output_name.append(node.name)
        return output_name

    def get_input_name(self, onnx_session):
        """
        input_name = onnx_session.get_inputs()[0].name
        :param onnx_session:
        :return:
        """
        input_name = []
        for node in onnx_session.get_inputs():
            input_name.append(node.name)
        return input_name

    def get_input_feed(self, input_name, image_numpy):
        """
        input_feed={self.input_name: image_numpy}
        :param input_name:
        :param image_numpy:
        :return:
        """
        input_feed = {}
        for name in input_name:
            input_feed[name] = image_numpy
        return input_feed

    def forward(self, image_numpy):
        '''
        # image_numpy = image.transpose(2, 0, 1)
        # image_numpy = image_numpy[np.newaxis, :]
        # onnx_session.run([output_name], {input_name: x})
        # :param image_numpy:
        # :return:
        '''
        # 输入数据的类型必须与模型一致,以下三种写法都是可以的
        # scores, boxes = self.onnx_session.run(None, {self.input_name: image_numpy})
        # scores, boxes = self.onnx_session.run(self.output_name, input_feed={self.input_name: iimage_numpy})
        input_feed = self.get_input_feed(self.input_name, image_numpy)
        # scores, boxes = self.onnx_session.run(self.output_name, input_feed=input_feed)
        results = self.onnx_session.run(
            self.output_name, input_feed=input_feed)
        return results  #scores, boxes


class Segment2D:

    def __init__(self):
        pass

    def imnormalize(self, img, mean, std, to_rgb=True):
        """Normalize an image with mean and std.

        Args:
            img (ndarray): Image to be normalized.
            mean (ndarray): The mean to be used for normalize.
            std (ndarray): The std to be used for normalize.
            to_rgb (bool): Whether to convert to rgb.

        Returns:
            ndarray: The normalized image.
        """
        img = img.copy().astype(np.float32)
        return self.imnormalize_(img, mean, std, to_rgb)

    def imnormalize_(self, img, mean, std, to_rgb=True):
        """Inplace normalize an image with mean and std.

        Args:
            img (ndarray): Image to be normalized.
            mean (ndarray): The mean to be used for normalize.
            std (ndarray): The std to be used for normalize.
            to_rgb (bool): Whether to convert to rgb.

        Returns:
            ndarray: The normalized image.
        """
        # cv2 inplace normalization does not accept uint8
        assert img.dtype != np.uint8
        mean = np.float64(mean.reshape(1, -1))
        stdinv = 1 / np.float64(std.reshape(1, -1))
        if to_rgb:
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB, img)  # inplace
        cv2.subtract(img, mean, img)  # inplace
        cv2.multiply(img, stdinv, img)  # inplace
        return img

    def impad(self,
              img,
              *,
              shape=None,
              padding=None,
              pad_val=0,
              padding_mode='constant'):
        """Pad the given image to a certain shape or pad on all sides with
        specified padding mode and padding value.

        Args:
            img (ndarray): Image to be padded.
            shape (tuple[int]): Expected padding shape (h, w). Default: None.
            padding (int or tuple[int]): Padding on each border. If a single int is
                provided this is used to pad all borders. If tuple of length 2 is
                provided this is the padding on left/right and top/bottom
                respectively. If a tuple of length 4 is provided this is the
                padding for the left, top, right and bottom borders respectively.
                Default: None. Note that `shape` and `padding` can not be both
                set.
            pad_val (Number | Sequence[Number]): Values to be filled in padding
                areas when padding_mode is 'constant'. Default: 0.
            padding_mode (str): Type of padding. Should be: constant, edge,
                reflect or symmetric. Default: constant.

                - constant: pads with a constant value, this value is specified
                  with pad_val.
                - edge: pads with the last value at the edge of the image.
                - reflect: pads with reflection of image without repeating the last
                  value on the edge. For example, padding [1, 2, 3, 4] with 2
                  elements on both sides in reflect mode will result in
                  [3, 2, 1, 2, 3, 4, 3, 2].
                - symmetric: pads with reflection of image repeating the last value
                  on the edge. For example, padding [1, 2, 3, 4] with 2 elements on
                  both sides in symmetric mode will result in
                  [2, 1, 1, 2, 3, 4, 4, 3]

        Returns:
            ndarray: The padded image.
        """

        assert (shape is not None) ^ (padding is not None)
        if shape is not None:
            padding = (0, 0, shape[1] - img.shape[1], shape[0] - img.shape[0])

        # check pad_val
        if isinstance(pad_val, tuple):
            assert len(pad_val) == img.shape[-1]
        elif not isinstance(pad_val, numbers.Number):
            raise TypeError('pad_val must be a int or a tuple. '
                            f'But received {type(pad_val)}')

        # check padding
        if isinstance(padding, tuple) and len(padding) in [2, 4]:
            if len(padding) == 2:
                padding = (padding[0], padding[1], padding[0], padding[1])
        elif isinstance(padding, numbers.Number):
            padding = (padding, padding, padding, padding)
        else:
            raise ValueError(
                'Padding must be a int or a 2, or 4 element tuple.'
                f'But received {padding}')

        # check padding mode
        assert padding_mode in ['constant', 'edge', 'reflect', 'symmetric']

        border_type = {
            'constant': cv2.BORDER_CONSTANT,
            'edge': cv2.BORDER_REPLICATE,
            'reflect': cv2.BORDER_REFLECT_101,
            'symmetric': cv2.BORDER_REFLECT
        }
        img = cv2.copyMakeBorder(
            img,
            padding[1],
            padding[3],
            padding[0],
            padding[2],
            border_type[padding_mode],
            value=pad_val)

        return img

    def to_numpy(self, tensor):
        return tensor.detach().cpu().numpy(
        ) if tensor.requires_grad else tensor.cpu().numpy()

    def patch_regular(self, gt, tau, thickness):
        # gt=tifffile.imread(img_path)
        ske = skeletonize(gt).astype(np.uint16)
        graph = build_sknw(ske)
        points = []
        nodes = set()
        # draw edges by pts
        for (s, e) in graph.edges():
            ps = graph[s][e]['pts']
            p1 = [float(ps[0, 0]), float(ps[0, 1])]
            p2 = [float(ps[-1, 0]), float(ps[-1, 1])]
            nodes.add(str(p1))
            nodes.add(str(p2))
            points.append({str(p1), str(p2)})
            for i in range(0, len(ps) - 1):
                cv2.line(
                    gt, (int(ps[i, 1]), int(ps[i, 0])),
                    (int(ps[i + 1, 1]), int(ps[i + 1, 0])),
                    1,
                    thickness=thickness)
        ps = [eval(i) for i in list(nodes)]
        for num in range(len(ps)):
            mindis = float("inf")
            for other in range(len(ps)):
                if other != num and {str(ps[num]),
                                     str(ps[other])} not in points:
                    dis = distance(ps[num], ps[other])
                    if dis < mindis:
                        mindis = dis
                        mindis_point = other
            if mindis < tau:
                cv2.line(
                    gt, (int(ps[num][1]), int(ps[num][0])),
                    (int(ps[mindis_point][1]), int(ps[mindis_point][0])),
                    1,
                    thickness=thickness)
        return gt

    def road_process(self, img2):
        '''
        道路中间车辆消除
        Args:
            img2:input img array

        Returns:

        '''
        img = img2.copy()
        img = img.astype('uint8')
        img[img != 4] = 0
        ret, thresh = cv2.threshold(img, 3, 255, cv2.THRESH_BINARY)

        # 防止边界
        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        # 连接点
        kernel = np.ones((9, 9), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_NONE)
        # for cnt in contours:
        #     img = cv2.fillConvexPoly(img, cnt, 255)
        for cnt in contours:
            # 矩阵占用内存不连续会有问题
            # img = np.ascontiguousarray(img)
            # img2 = cv2.fillPoly(img2, [cnt], 255)
            # img2 = cv2.fillPoly(img2, [cnt], 4)

            points_array = np.array(cnt, dtype=np.int32)

            region_length = cv2.arcLength(cnt, False)
            region_sqare = cv2.contourArea(cnt)
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            box_sqare = cv2.contourArea(box)
            # 可以求一下长宽比
            if region_length < 500 or region_sqare < 900:  # or (region_sqare/region_length)>30:
                # 这些情况的点不是road，赋值为0
                cv2.fillPoly(img2, [points_array], 0)
                # pass

            else:
                cv2.fillPoly(img2, [points_array], 4)

        return img2  #img == 255

    def road_connection(self, img2):
        img = img2.copy()
        img = img.astype('uint8')
        img[img != 4] = 0
        ret, thresh = cv2.threshold(img, 3, 255, cv2.THRESH_BINARY)
        return thresh

    def remove_class3And5_noise(self,
                                img,
                                post_area_threshold=36,
                                post_length_threshold=35):
        # 去除other-plant和water孤立团，用左边像素替换
        # 先去除类3
        binary_mask_class3 = img.copy()
        binary_mask_class3 = binary_mask_class3.astype('uint8')
        binary_mask_class3[binary_mask_class3 != 3] = 0
        binary_mask_class3[binary_mask_class3 == 3] = 1
        contours, hierarch = cv2.findContours(binary_mask_class3,
                                              cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_NONE)
        for i in range(len(contours)):
            area = cv2.contourArea(contours[i])
            length = cv2.arcLength(contours[i], True)
            if area <= post_area_threshold or length <= post_length_threshold:
                cnt = contours[i]
                # 左顶点
                location = tuple(cnt[cnt[:, :, 0].argmin()][0])
                class_num = int(img[location[1], location[0] - 1])
                cv2.drawContours(img, [cnt], 0, class_num, -1)
                # 再去除类4
        binary_mask_class4 = img.copy()
        binary_mask_class4 = binary_mask_class4.astype('uint8')
        binary_mask_class4[binary_mask_class4 != 5] = 0
        binary_mask_class4[binary_mask_class4 == 5] = 1
        contours, hierarch = cv2.findContours(binary_mask_class4,
                                              cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_NONE)
        for i in range(len(contours)):
            area = cv2.contourArea(contours[i])
            length = cv2.arcLength(contours[i], True)
            if area <= post_area_threshold or length <= post_length_threshold:
                cnt = contours[i]
                # 左顶点
                location = tuple(cnt[cnt[:, :, 0].argmin()][0])
                class_num = int(img[location[1], location[0] - 1])
                cv2.drawContours(img, [cnt], 0, class_num, -1)

        return img

    def remove_class1And2_noise(self,
                                img,
                                post_area_threshold=36,
                                post_length_threshold=35):
        # 去除tree和building孤立团，用左边像素替换
        # 先去除类1
        binary_mask_class3 = img.copy()
        binary_mask_class3 = binary_mask_class3.astype('uint8')
        binary_mask_class3[binary_mask_class3 != 1] = 0
        binary_mask_class3[binary_mask_class3 == 1] = 1
        contours, hierarch = cv2.findContours(binary_mask_class3,
                                              cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_NONE)
        for i in range(len(contours)):
            area = cv2.contourArea(contours[i])
            length = cv2.arcLength(contours[i], True)
            if area <= post_area_threshold or length <= post_length_threshold:
                cnt = contours[i]
                # 左顶点
                location = tuple(cnt[cnt[:, :, 0].argmin()][0])
                class_num = int(img[location[1], location[0] - 1])
                cv2.drawContours(img, [cnt], 0, class_num, -1)
                # 再去除类2
        binary_mask_class4 = img.copy()
        binary_mask_class4 = binary_mask_class4.astype('uint8')
        binary_mask_class4[binary_mask_class4 != 2] = 0
        binary_mask_class4[binary_mask_class4 == 2] = 1
        contours, hierarch = cv2.findContours(binary_mask_class4,
                                              cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_NONE)
        for i in range(len(contours)):
            area = cv2.contourArea(contours[i])
            length = cv2.arcLength(contours[i], True)
            if area <= post_area_threshold or length <= post_length_threshold:
                cnt = contours[i]
                # 左顶点
                location = tuple(cnt[cnt[:, :, 0].argmin()][0])
                class_num = int(img[location[1], location[0] - 1])
                cv2.drawContours(img, [cnt], 0, class_num, -1)

        return img

    def remove_class0_noise(self,
                            img,
                            post_area_threshold=36,
                            post_length_threshold=35):
        # 去除背景类孤立团，用左边像素替换
        binary_mask_class0 = img.copy()
        binary_mask_class0 = binary_mask_class0.astype('uint8')
        binary_mask_class0[binary_mask_class0 == 0] = 1
        binary_mask_class0[binary_mask_class0 != 1] = 0
        contours, hierarch = cv2.findContours(binary_mask_class0,
                                              cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_NONE)
        for i in range(len(contours)):
            area = cv2.contourArea(contours[i])
            length = cv2.arcLength(contours[i], True)
            if area <= post_area_threshold or length <= post_length_threshold:
                cnt = contours[i]
                # 左顶点
                location = tuple(cnt[cnt[:, :, 0].argmin()][0])
                class_num = int(img[location[1], location[0] - 1])
                cv2.drawContours(img, [cnt], 0, class_num, -1)
        return img

    def debug_road_background_building(self, img, imgg, reset_zero,
                                       reset_white_zero):
        '''

        Args:
            img_ori: 用来找到图像边界区域
            img: 数值mask
            imgg: 显示mask（在运行时没有显示步骤）

        Returns:

        '''
        ori_file = '/data/libin/part17/pylon/Z202-1.jpg'  # Z124-1_o.jpg'
        mask_solo_file = '/data/libin/part17/pylon/Z202-1_mask_solo.png'  # Z124-1_o_mask_solo.png'
        mask_file = '/data/libin/part17/pylon/Z202-1_mask.png'  # Z124-1_o_mask.png'

        # img_ori = cv2.imread(ori_file)
        # img_ori = img_ori[:, :, :1]
        # img = cv2.imread(mask_solo_file)
        # imgg = cv2.imread(mask_file)
        imgg1 = copy.deepcopy(imgg)
        img2 = copy.deepcopy(img)
        img3 = copy.deepcopy(img)
        # 需要根据输入图像边界区域进行去除
        # 这一步将道路和background合并
        img3[(img3 == 4) | (img3 == 0)] = 255
        img3[img3 != 255] = 0
        # 将边界区域去除，防止findcontour时将连通区域赋值
        # 这里只用第一维数据，可能会把其他点也滤掉
        img3[(img_ori == 255).repeat(3, axis=-1)] = 0
        img3[(img_ori == 0).repeat(3, axis=-1)] = 0

        # cv2.imwrite('/data/libin/part20/tmp2/tmp/z125-test.png', img3)

        # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
        # 主要去除了边界线，内部区域基本保持不变
        kernel = np.ones((5, 5), np.uint8)
        thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
        kernel = np.ones((9, 9), np.uint8)
        thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)

        # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
        contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                               cv2.CHAIN_APPROX_SIMPLE)
        thresh2 = thresh2[:, :, np.newaxis].repeat(3, axis=-1)
        for points in contours:
            tmp_img = np.zeros(img2.shape)
            # points = shape
            points_array = np.array(points, dtype=np.int32)
            # https://blog.csdn.net/weixin_43525427/article/details/105317567

            region_length = cv2.arcLength(points, False)
            region_sqare = cv2.contourArea(points)
            rect = cv2.minAreaRect(points)
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            box_sqare = cv2.contourArea(box)

            if region_length < 500 or region_sqare < 900 or (
                    box_sqare /
                    region_sqare) < 3:  # or (region_sqare/region_length)>30:
                # 这些情况的点不是road，赋值为0
                cv2.fillPoly(imgg, [points_array], (0, 0, 0))
                # pass

            else:
                cv2.fillPoly(tmp_img, [points_array], (255, 255, 255))
                all_mask = img2[:, :, 0][tmp_img[:, :, 0] == 255]
                road_propotion = np.sum(all_mask == 4) / len(all_mask)
                # print(road_propotion)
                if road_propotion > 0.2:
                    cv2.fillPoly(imgg, [points_array], (0, 255, 0))
                else:
                    cv2.fillPoly(imgg, [points_array], (0, 0, 0))
                    # pass
            # cv2.fillPoly(thresh2, [points_array], (0, 255, 0))

        x, y = np.where((img[:, :, 0] != 0) & (img[:, :, 0] != 4))
        copy_acc(x, y, imgg, imgg1)

    def visualization_numpy_7class(self, img, save_path):
        mask = Image.fromarray(np.uint8(img))
        # mask.save('/data/libin/part15/z132_10000_12000/aa.png')
        # mask.save(save_path)
        class_num = 7  # 8#12
        mask.putpalette([
            0,
            0,
            0,
            255,
            0,
            0,  # 目标2为红色
            255,
            192,
            203,  # 目标3为粉红色
            65,
            105,
            225,  # 目标4为品蓝色
            255,
            69,
            0,  # 目标5为橘红色
            255,
            127,
            80,  # 目标6为珊瑚色
            255,
            255,
            0,  # 目标7为黄色
        ])
        # plt.figure(figsize=(8, 6))
        plt.figure(figsize=(8, 6))
        im = plt.imshow(np.array(mask.convert('RGB')))
        palette = [[0, 0, 0], [255, 0, 0], [255, 192, 203], [65, 105, 225],
                   [255, 69, 0], [255, 127, 80], [255, 255, 0]]
        classes = ("background", "building", "tree", "water", "road",
                   "other_plant", "tower")
        #
        # # create a patch (proxy artist) for every color
        patches = [
            mpatches.Patch(
                color=np.array(palette[i]) / 255., label=classes[i])
            for i in range(class_num)
        ]
        # # put those patched as legend-handles into the legend
        # plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.,
        #            fontsize='large')
        plt.legend(handles=patches)
        plt.show()
        mask.save(save_path)
        return mask

    def demo_onnx_infer_large_slide(self, r_model_path, in_file):
        # img = mmcv.imread(in_file)
        img = cv2.imread(in_file)
        img_show = img.copy()
        res = img == np.array([0, 0, 0])
        reset_zero = np.all(res, axis=-1)
        res_white = img == np.array([255, 255, 255])
        reset_white_zero = np.all(res_white, axis=-1)

        # img = mmcv.imnormalize(img, mean=np.array([123.675, 116.28, 103.53]), std=np.array([58.395, 57.12, 57.375]),
        #                        to_rgb=True)
        img = self.imnormalize(
            img,
            mean=np.array([123.675, 116.28, 103.53]),
            std=np.array([58.395, 57.12, 57.375]),
            to_rgb=True)

        high, width, _ = img.shape
        block = 1280
        high_pad = math.ceil(high / block) * block
        width_pad = math.ceil(width / block) * block
        # img_pad = mmcv.impad(
        #     img, shape=(high_pad, width_pad, 3), pad_val=0)

        img_pad = self.impad(img, shape=(high_pad, width_pad, 3), pad_val=0)

        # pad around the img 320
        # img_pad = mmcv.impad(img_pad, padding=(320, 320, 320, 320), pad_val=0)
        img_pad = self.impad(img_pad, padding=(320, 320, 320, 320), pad_val=0)
        to_tensor = transforms.ToTensor()

        img_pad = to_tensor(img_pad)
        img_pad = img_pad.unsqueeze_(0)

        result = np.zeros([1, 1, high_pad, width_pad])
        rnet1 = ONNXModel(r_model_path)

        for i in range(0, img_pad.shape[2] // block * 2):
            for j in range(0, img_pad.shape[3] // block * 2):
                pic = img_pad[:, :, i * block // 2:(i + 2) * block // 2,
                              j * block // 2:(j + 2) * block // 2]
                zero_decision = np.all(
                    np.isclose(
                        np.transpose(pic[0], (2, 1, 0)), np.array([0, 0, 0])),
                    axis=-1)
                black_decision = np.all(
                    np.isclose(
                        np.transpose(pic[0], (2, 1, 0)),
                        np.array([2.2489083, 2.4285715, 2.64])),
                    axis=-1)
                decision_model = (zero_decision | black_decision).all()
                # decision_model = False
                if not decision_model:
                    out = rnet1.forward(self.to_numpy(pic))
                else:
                    out = [np.ones(pic[:, :1, :, :].shape).astype(np.int64)]
                result[:, :, i * block // 2:(i + 1) * block // 2,
                       j * block // 2:(j + 1) * block // 2] = out[0][:, :,
                                                                     320:-320,
                                                                     320:-320]

        results = result[:, :, :high, :width]
        results[0][0][reset_zero] = 0
        results[0][0][reset_white_zero] = 0

        results = results[0]
        # flag = road_process(results[0])
        # results[0][flag] = 4
        # 中值滤波消除噪声干扰
        results[0] = cv2.medianBlur(results[0].astype('uint8'), 11)
        # 消除background孤立团
        results[0] = self.remove_class0_noise(results[0], 600, 600)
        # 消除other-plant和water孤立团
        results[0] = self.remove_class3And5_noise(results[0], 600, 600)
        # 消除tree和building孤立团
        results[0] = self.remove_class1And2_noise(results[0], 200, 200)

        # return results[0]

        save_flag = True
        show_flag = True
        down_sample_flag = True

        return np.uint8(results[0])  #Image.fromarray()

        mask_show = self.visualization_numpy_7class(
            results[0],
            os.path.splitext(in_file)[0] + '_mask_solo.png')
        if save_flag:
            # mask_show.save('x1_mask.png')
            # cv2.imwrite('x1_ori.png', img_show)
            mask_show.save(os.path.splitext(in_file)[0] + '_mask.png')
            img_show_save = img_show.copy()
            if down_sample_flag:
                img_show_save = cv2.resize(
                    img_show_save, (0, 0), fx=0.25, fy=0.25)
                # img_show_save = cv2.resize(img_show_save, (0, 0), fx=0.25, fy=0.25)
            cv2.imwrite(
                os.path.splitext(in_file)[0] + '_ori.png', img_show_save)
        if show_flag:
            img_show_tmp = img_show.copy()
            img_show[:, :, 0] = img_show_tmp[:, :, 2]
            img_show[:, :, 2] = img_show_tmp[:, :, 0]
            merge_show = img_show // 2 + np.array(
                mask_show.convert('RGB')) // 2

        if save_flag:
            merge_show_tmp = merge_show.copy()
            merge_show_tmp[:, :, 0] = merge_show[:, :, 2]
            merge_show_tmp[:, :, 2] = merge_show[:, :, 0]
            # cv2.imwrite('x1_merge.png', merge_show_tmp)
            if down_sample_flag:
                merge_show_tmp = cv2.resize(
                    merge_show_tmp, (0, 0), fx=0.25, fy=0.25)
            cv2.imwrite(
                os.path.splitext(in_file)[0] + '_merge.png', merge_show_tmp)

        if show_flag:
            plt.figure(figsize=(8, 6))
            plt.imshow(merge_show)
            plt.show()

            plt.figure(figsize=(8, 6))
            plt.imshow(img_show)
            plt.show()

    # 没有取argmax的版本，为了将丢失的tower和road找回来
    def demo_onnx_infer_large_slide_8class(self,
                                           r_model_path,
                                           r_model2_path,
                                           in_file,
                                           wPostProcess=True):
        '''
        r_model_path: 7分类模型路径/onnx对象
        r_model2_path: 2分类模型路径/onnx对象
        in_file: 测试图片路径
        wPostProcess: 是否做后处理
        '''
        # img = mmcv.imread(in_file)
        img = cv2.imread(in_file)
        img_show = img.copy()
        res = img == np.array([0, 0, 0])
        reset_zero = np.all(res, axis=-1)
        res_white = img == np.array([255, 255, 255])
        reset_white_zero = np.all(res_white, axis=-1)
        img = self.imnormalize(
            img,
            mean=np.array([123.675, 116.28, 103.53]),
            std=np.array([58.395, 57.12, 57.375]),
            to_rgb=True)

        high, width, _ = img.shape
        block = 1280
        high_pad = math.ceil(high / block) * block
        width_pad = math.ceil(width / block) * block
        # img_pad = mmcv.impad(
        #     img, shape=(high_pad, width_pad, 3), pad_val=0)

        img_pad = self.impad(img, shape=(high_pad, width_pad, 3), pad_val=0)

        # pad around the img 320
        # img_pad = mmcv.impad(img_pad, padding=(320, 320, 320, 320), pad_val=0)
        img_pad = self.impad(img_pad, padding=(320, 320, 320, 320), pad_val=0)
        to_tensor = transforms.ToTensor()

        img_pad = to_tensor(img_pad)
        img_pad = img_pad.unsqueeze_(0)

        result = np.zeros([1, 1, high_pad, width_pad])

        # 接受onnx对象参数，避免每一次调用的初始化
        if isinstance(r_model_path, str):
            rnet1 = ONNXModel(r_model_path)
        else:
            rnet1 = r_model_path
        if isinstance(r_model2_path, str):
            rnet2 = ONNXModel(r_model2_path)
        else:
            rnet2 = r_model2_path

        for i in tqdm(range(0, img_pad.shape[2] // block * 2)):
            for j in range(0, img_pad.shape[3] // block * 2):
                pic = img_pad[:, :, i * block // 2:(i + 2) * block // 2,
                              j * block // 2:(j + 2) * block // 2]
                zero_decision = np.all(
                    np.isclose(
                        np.transpose(pic[0], (2, 1, 0)), np.array([0, 0, 0])),
                    axis=-1)
                black_decision = np.all(
                    np.isclose(
                        np.transpose(pic[0], (2, 1, 0)),
                        np.array([2.2489083, 2.4285715, 2.64])),
                    axis=-1)
                decision_model = (zero_decision | black_decision).all()
                decision_model = False
                if not decision_model:
                    out = rnet1.forward(self.to_numpy(pic))

                    out2 = rnet2.forward(self.to_numpy(pic))

                    max_out = np.argsort(out[0], 1)
                    max_out_firstmax = max_out[:, -1, :, :]
                    max_out_secondmax = max_out[:, -2, :, :]
                    # 如果第二大的是tower，则将tower赋值到第一大
                    # max_out_firstmax[(max_out_secondmax == 6) & (max_out_firstmax == 0) & (out[0][:,6,:,:]>0.1) & (out[0][:,0,:,:]<0.9)] = 6
                    # max_out_firstmax[(max_out_secondmax == 4) & (max_out_firstmax == 0) & (out[0][:,4,:,:]>0.1) & (out[0][:,0,:,:]<0.9)] = 4
                    max_out_firstmax[(max_out_secondmax == 6)
                                     & (max_out_firstmax == 0) &
                                     (out[0][:, 6, :, :] > 0.001) &
                                     (out[0][:, 0, :, :] < 0.99)] = 6
                    max_out_firstmax[(max_out_secondmax == 4)
                                     & (max_out_firstmax == 0) &
                                     (out[0][:, 4, :, :] > 0.001) &
                                     (out[0][:, 0, :, :] < 0.99)] = 4
                    # 对建筑物进行扩充
                    max_out_firstmax[(max_out_secondmax == 1)
                                     & (max_out_firstmax == 0) &
                                     (out[0][:, 1, :, :] > 0.001) &
                                     (out[0][:, 0, :, :] < 0.99)] = 1

                    out = [max_out_firstmax[:, np.newaxis, :, :]]

                else:
                    out = [np.ones(pic[:, :1, :, :].shape).astype(np.int64)]
                    out2 = False

                out[0][out[0] == 1] = 0
                out[0][out[0] == 4] = 0
                if out2:
                    out[0][out2[0] == 1] = 1
                    out[0][out2[0] == 2] = 4

                result[:, :, i * block // 2:(i + 1) * block // 2,
                       j * block // 2:(j + 1) * block // 2] = out[0][:, :,
                                                                     320:-320,
                                                                     320:-320]

        results = result[:, :, :high, :width]
        results[0][0][reset_zero] = 0
        results[0][0][reset_white_zero] = 0

        if not wPostProcess:
            return results[0][0]
        results = results[0]
        # flag = road_process(results[0])
        results[0] = self.road_process(results[0])
        # results[0][flag] = 4
        # 中值滤波消除噪声干扰
        results[0] = cv2.medianBlur(results[0].astype('uint8'), 11)
        # 消除background孤立团
        results[0] = self.remove_class0_noise(results[0], 600, 600)
        # 消除other-plant和water孤立团
        results[0] = self.remove_class3And5_noise(results[0], 600, 600)
        # 消除tree和building孤立团
        # results[0] = self.remove_class1And2_noise(results[0], 200, 200)
        results[0] = self.remove_class1And2_noise(results[0], 500, 200)
        # mask_show = self.visualization_numpy_7class(
        #     results[0],
        #     os.path.splitext(in_file)[0] + '_mask_solo.png')
        return np.uint8(results[0])

        save_flag = True
        show_flag = True
        down_sample_flag = True

        if save_flag:
            # mask_show.save('x1_mask.png')
            # cv2.imwrite('x1_ori.png', img_show)
            mask_show.save(os.path.splitext(in_file)[0] + '_mask.png')
            img_show_save = img_show.copy()
            if down_sample_flag:
                img_show_save = cv2.resize(
                    img_show_save, (0, 0), fx=0.25, fy=0.25)
                # img_show_save = cv2.resize(img_show_save, (0, 0), fx=0.25, fy=0.25)
            cv2.imwrite(
                os.path.splitext(in_file)[0] + '_ori.png', img_show_save)
        if show_flag:
            img_show_tmp = img_show.copy()
            img_show[:, :, 0] = img_show_tmp[:, :, 2]
            img_show[:, :, 2] = img_show_tmp[:, :, 0]
            merge_show = img_show // 2 + np.array(
                mask_show.convert('RGB')) // 2

        if save_flag:
            merge_show_tmp = merge_show.copy()
            merge_show_tmp[:, :, 0] = merge_show[:, :, 2]
            merge_show_tmp[:, :, 2] = merge_show[:, :, 0]
            # cv2.imwrite('x1_merge.png', merge_show_tmp)
            if down_sample_flag:
                merge_show_tmp = cv2.resize(
                    merge_show_tmp, (0, 0), fx=0.25, fy=0.25)
            cv2.imwrite(
                os.path.splitext(in_file)[0] + '_merge.png', merge_show_tmp)

        if show_flag:
            plt.figure(figsize=(8, 6))
            plt.imshow(merge_show)
            plt.show()

            plt.figure(figsize=(8, 6))
            plt.imshow(img_show)
            plt.show()
        # return results[0]


class RegionProtect:

    def __init__(self):
        pass

    # 点到两点式直线表达方式
    def get_distance_point2line(self, point, line):
        """
        Args:
            code source : https://blog.csdn.net/xijuezhu8128/article/details/122938215
            point: [x0, y0]
            line: [x1, y1, x2, y2]
        """
        line_point1, line_point2 = np.array(line[0:2]), np.array(line[2:])
        vec1 = line_point1 - point
        vec2 = line_point2 - point
        distance = np.abs(np.cross(
            vec1, vec2)) / np.linalg.norm(line_point1 - line_point2)
        return distance

    def find_rectangular_in_array(self, image, thresh2, image2):
        # image = cv2.imread(file_in)
        image[image != 6] = 0
        image[image == 6] = 1
        # 图像转灰度图
        img = image[:, :, :1]  # cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # 图像转二值图
        ret, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV)
        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE,
                                               cv2.CHAIN_APPROX_SIMPLE)
        x1 = []
        y1 = []
        x2 = []
        y2 = []
        for c in contours:
            # 找到边界坐标
            x, y, w, h = cv2.boundingRect(c)  # 计算点集最外面的矩形边界
            # print(x, y, w, h)
            # 因为这里面包含了，图像本身那个最大的框，所以用了if，来剔除那个图像本身的值。
            if x != 0 and y != 0 and w != thresh.shape[
                    1] and h != thresh.shape[0]:
                # 左上角坐标和右下角坐标
                # 如果执行里面的这个画框，就是分别来画的，
                # cv2.rectangle(thresh2, (x, y), (x + w, y + h), (0, 255, 0), 5)
                if ((w > 80 and h > 50) or (w > 50 and h > 80)):
                    if np.sum(img[y:y + h, x:x + w]) > 50:
                        x1.append(x)
                        y1.append(y)
                        x2.append(x + w)
                        y2.append(y + h)
        return x1, x2, y1, y2

    def find_rectangular_in_array_merge(self, image, thresh2, image2):
        '''
        找出所有塔坐标
        Args
            image: 模型分割结果
            thresh2: 高程梯度图
        Returns:
            x1, x2, y1, y2: 有效塔的坐标list
            x1_n, x2_n, y1_n, y2_n: 分割模型误检塔坐标list

        '''
        # 加入了梯度塔融合判决
        # image = cv2.imread(file_in)
        image[image != 6] = 0
        image[image == 6] = 1
        # 图像转灰度图
        img = image[:, :, :1]  # cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # 图像转二值图
        ret, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV)
        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE,
                                               cv2.CHAIN_APPROX_SIMPLE)
        x1 = []
        y1 = []
        x2 = []
        y2 = []

        x1_n = []
        y1_n = []
        x2_n = []
        y2_n = []
        min_rect_list = []

        for c in contours:
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            box = np.int0(box)

            # 找到边界坐标
            x, y, w, h = cv2.boundingRect(c)  # 计算点集最外面的矩形边界
            # print(x, y, w, h)
            # 因为这里面包含了，图像本身那个最大的框，所以用了if，来剔除那个图像本身的值。
            if x != 0 and y != 0 and w != thresh.shape[
                    1] and h != thresh.shape[0]:
                # 左上角坐标和右下角坐标
                # 如果执行里面的这个画框，就是分别来画的，
                # cv2.rectangle(thresh2, (x, y), (x + w, y + h), (0, 255, 0), 5)

                x1_n.append(x)
                y1_n.append(y)
                x2_n.append(x + w)
                y2_n.append(y + h)
                if ((w > 80 and h > 50) or (w > 50 and h > 80)):
                    # if ((w/h<8) and (h/w <8)):
                    if np.sum(img[y:y + h, x:x + w]) > 50:
                        # if True:
                        # 第一个阈值是检测tower的大小，根据影像分割的图计算
                        enlarge_bouding = 0
                        if np.sum(thresh2[y - enlarge_bouding:y + h +
                                          enlarge_bouding,
                                          x - enlarge_bouding:x + w +
                                          enlarge_bouding]) / 255 > 50:
                            # if True:
                            # 第二个阈值是根据梯度塔去除误检点，如果这个区域的梯度塔大于50个点
                            x1.append(x)
                            y1.append(y)
                            x2.append(x + w)
                            y2.append(y + h)
                            x1_n = x1_n[:-1]
                            y1_n = y1_n[:-1]
                            x2_n = x2_n[:-1]
                            y2_n = y2_n[:-1]
                            min_rect_list.append(box)

        return x1, x2, y1, y2, x1_n, x2_n, y1_n, y2_n, min_rect_list

    def region_protect(self, edges2, mask_solo):
        '''

        Args:
            edges2:
            mask_solo_file:

        Returns:

        '''
        # 编解码 code source : https://blog.csdn.net/together_cz/article/details/112233772
        reserve_array = copy.deepcopy(edges2)
        # 图像编解码，为了更好的找到导线（类似模糊操作，但是电线点连接能力更强）
        imgEncodeJpg = cv2.imencode('.jpg', edges2)[1]
        dataEncodeJpg = np.array(imgEncodeJpg)
        imgDecodeJpg = cv2.imdecode(dataEncodeJpg, cv2.IMREAD_COLOR)
        edges2, thresh2 = cv2.threshold(imgDecodeJpg[:, :, 0], 0, 255,
                                        cv2.THRESH_BINARY)
        # 框选塔的区域，输出对应的坐标点
        x1_lst, x2_lst, y1_lst, y2_lst = self.find_rectangular_in_array(
            mask_solo, thresh2, ' ')
        # 最终保护电线区域的array
        process_array = np.zeros(thresh2.shape)
        process_all_array = np.zeros(thresh2.shape)
        # 遍历所有的矩形框，找到距离当前位置最近的三个tower，对这个区域做直线提取
        # 这个位置循环可以加速
        for idx in range(len(x1_lst)):
            distance_list = []
            cur_x = x1_lst[idx] + (x2_lst[idx] - x1_lst[idx]) // 2
            cur_y = y1_lst[idx] + (y2_lst[idx] - y1_lst[idx]) // 2

            for idy in range(len(x1_lst)):
                if idy != idx:
                    neigh_x = (x1_lst[idy] + x2_lst[idy]) // 2
                    neigh_y = (y1_lst[idy] + y2_lst[idy]) // 2
                    distance_list.append(
                        np.sqrt((cur_y - neigh_y)**2 + (cur_x - neigh_x)**2))
                else:
                    distance_list.append(0)
            sorted_id = sorted(
                range(len(distance_list)),
                key=lambda k: distance_list[k],
                reverse=False)

            for item in sorted_id[1:4]:
                neigh_x = (x1_lst[item] + x2_lst[item]) // 2
                neigh_y = (y1_lst[item] + y2_lst[item]) // 2
                size_x = np.abs(x1_lst[item] - x2_lst[item]) // 2 + 30
                size_y = np.abs(y1_lst[item] - y2_lst[item]) // 2 + 30

                # 判断临近塔和当前塔的位置关系
                k = (neigh_y - cur_y) / (neigh_x - cur_x)
                if np.abs(k) > 1:
                    # 当前分支x边比y边  长
                    if (cur_y) > (neigh_y):
                        flag = -1
                    else:
                        flag = 1
                    k = (neigh_x - cur_x) / (neigh_y - cur_y)
                    # 框选保护的区域(tower之间)
                    for ii in range(cur_y, neigh_y, flag):
                        for bb in range(-size_x, size_x):
                            # yyy=cur_y+bb#
                            xxx = min(
                                int(k * (ii - cur_y) + cur_x + bb),
                                reserve_array.shape[1] - 1)
                            if thresh2[ii, xxx] != 0:
                                process_array[ii, xxx] = reserve_array[ii, xxx]
                                process_all_array[ii, xxx] = reserve_array[ii,
                                                                           xxx]
                            # rbg_array[ii, xxx, :] = 0  # 255
                            thresh2[ii, xxx] = 0

                else:
                    # 当前分支x边比y边  长
                    if (cur_x) > (neigh_x):
                        flag = -1
                    else:
                        flag = 1
                    # 框选保护的区域
                    for ii in range(cur_x, neigh_x, flag):
                        for bb in range(-size_y, size_y):
                            # yyy=cur_y+bb#
                            yyy = min(
                                int(k * (ii - cur_x) + cur_y + bb),
                                reserve_array.shape[0] - 1)
                            if thresh2[yyy, ii] != 0:
                                process_array[yyy, ii] = reserve_array[yyy, ii]
                                process_all_array[yyy, ii] = reserve_array[yyy,
                                                                           ii]
                            # rbg_array[yyy, ii, :] = 0  # 255
                            thresh2[yyy, ii] = 0

        # 上述步骤完成后，thresh2 tower之间的导线已经被消除掉了（消除导线为了下面步骤hough变换）
        # cut True: 图像较大，需要切分； cut False：小图可以直接处理
        cut = True
        # 记录tower之外的电线的位置
        flag_array = np.zeros(thresh2.shape)
        if cut:
            # 需要对整张图进行切片，要不然会直接exit
            for i in np.arange(0, thresh2.shape[0], 10000):
                for j in np.arange(0, thresh2.shape[1], 10000):
                    process_array2 = thresh2[i:i + 10000, j:j + 10000]
                    lines = cv2.HoughLinesP(
                        np.uint8(process_array2),
                        1,
                        np.pi / 180,
                        60,
                        minLineLength=180,
                        maxLineGap=10)
                    # lines = cv2.HoughLinesP(np.uint8(process_array2), 1, np.pi / 180, 30, minLineLength=100,
                    #                         maxLineGap=80)

                    distance_cout = []
                    k_gradient = []
                    line_2 = []
                    line_3 = []

                    for i_tower in range(len(x1_lst)):
                        y_tower_center = (y2_lst[i_tower] +
                                          y1_lst[i_tower]) // 2
                        x_tower_center = (x2_lst[i_tower] +
                                          x1_lst[i_tower]) // 2
                        dis_max_thres = max(
                            np.abs(y2_lst[i_tower] - y1_lst[i_tower]) // 2,
                            np.abs(x2_lst[i_tower] - x1_lst[i_tower]) //
                            2) + 30
                        if lines is not None:
                            distance_cout = []
                            for line in lines:
                                distance_cout.append(
                                    (line[0][3] - line[0][1])**2 +
                                    (line[0][2] - line[0][0])**2)
                                k_gradient.append((line[0][3] - line[0][1]) /
                                                  (line[0][2] - line[0][0]))
                            sorted_id = sorted(
                                range(len(distance_cout)),
                                key=lambda k: distance_cout[k],
                                reverse=True)

                            # 选取最长的15条线
                            for item in sorted_id[:15]:
                                line_2.append(lines[item])
                                # 当前tower到当前线的距离
                                dis = self.get_distance_point2line(
                                    [x_tower_center, y_tower_center], [
                                        lines[item][0][0] + j,
                                        lines[item][0][1] + i,
                                        lines[item][0][2] + j,
                                        lines[item][0][3] + i
                                    ])

                                # 后面可以限制，每根线在一个塔上
                                if dis < dis_max_thres:
                                    line_3.append(lines[item])
                                    line = lines[item]
                                    k = (line[0][3] - line[0][1]) / (
                                        line[0][2] - line[0][0])
                                    enlarge_size = 0
                                    k_max = k
                                    # tower 在线左侧
                                    if x1_lst[i_tower] < (line[0][0] + j):
                                        yy = int(k_max *
                                                 (reserve_array.shape[1] -
                                                  x1_lst[i_tower]) +
                                                 y1_lst[i_tower])
                                        # if yy > rbg_array.shape[0]:
                                        #     print('stop')
                                        if np.sqrt(
                                            (line[0][1] - line[0][3])**2 +
                                            (line[0][0] -
                                             line[0][2])**2) > 800:
                                            # cv2.line(rbg_array, (x1_lst[i_tower], y1_lst[i_tower]), (rbg_array.shape[1], yy),
                                            #          (255, 255, 255), 3)
                                            # 提取这片区域
                                            if np.abs(k) > 1:
                                                # y axis fixed, == y_tower_center
                                                # x range from x_tower_center  (-size_x, size_x)
                                                k = (line[0][2] -
                                                     line[0][0]) / (
                                                         line[0][3] -
                                                         line[0][1])
                                                flag = 1
                                                # 4号区域
                                                if k > 0:
                                                    # 这边应该可以直接fill填充来实现
                                                    for ii in range(
                                                            y_tower_center,
                                                            reserve_array.
                                                            shape[0], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1
                                                else:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1

                                            else:
                                                # x axis fixed, == x_tower_center
                                                # y range from y_tower_center  (-size_y, size_y)
                                                flag = 1
                                                if k > 0:
                                                    for ii in range(
                                                            x_tower_center,
                                                            reserve_array.
                                                            shape[1], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy < (
                                                                    reserve_array
                                                                    .shape[0]):
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1
                                                else:
                                                    for ii in range(
                                                            x_tower_center,
                                                            reserve_array.
                                                            shape[1], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy > 0:
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1

                                    # tower在线的右侧
                                    else:
                                        yy = int(k_max *
                                                 (0 - x1_lst[i_tower]) +
                                                 y1_lst[i_tower])
                                        # if yy > rbg_array.shape[0]:
                                        #     print('stop')
                                        if np.sqrt(
                                            (line[0][1] - line[0][3])**2 +
                                            (line[0][0] -
                                             line[0][2])**2) > 800:
                                            # cv2.line(rbg_array, (x1_lst[i_tower], y1_lst[i_tower]), (0, yy),
                                            #          (255, 255, 255), 3)
                                            if np.abs(k) > 1:
                                                # y axis fixed, == y_tower_center
                                                # x range from x_tower_center  (-size_x, size_x)
                                                k = (line[0][2] -
                                                     line[0][0]) / (
                                                         line[0][3] -
                                                         line[0][1])
                                                flag = 1
                                                if k > 0:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx > 0:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1
                                                else:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1

                                            else:
                                                # x axis fixed, == x_tower_center
                                                # y range from y_tower_center  (-size_y, size_y)
                                                flag = 1
                                                if k < 0:
                                                    for ii in range(
                                                            0, x_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy < (
                                                                    reserve_array
                                                                    .shape[0]):
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1
                                                else:
                                                    for ii in range(
                                                            0, x_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy > 0:
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1

                        # 取最长的几条线
                        for line in line_3:
                            if True:  # np.sqrt((line[0][1]-line[0][3])**2 + (line[0][0]-line[0][2])**2)>800:
                                # cv2.line(rbg_array, (line[0][0] + j, line[0][1] + i), (line[0][2] + j, line[0][3] + i),
                                #          (255, 255, 50), 3)
                                pass
        else:
            process_array2 = thresh2
            lines = cv2.HoughLinesP(
                np.uint8(process_array2),
                1,
                np.pi / 180,
                60,
                minLineLength=180,
                maxLineGap=10)
            distance_cout = []
            k_gradient = []
            line_2 = []
            line_3 = []

            # 按tower进行搜索
            # 如果所有tower到线的距离都很大，那么这个tower不需要保护
            for i_tower in range(len(x1_lst)):
                y_tower_center = (y2_lst[i_tower] + y1_lst[i_tower]) // 2
                x_tower_center = (x2_lst[i_tower] + x1_lst[i_tower]) // 2
                if lines is not None:
                    distance_cout = []
                    for line in lines:
                        distance_cout.append((line[0][3] - line[0][1])**2 +
                                             (line[0][2] - line[0][0])**2)
                        k_gradient.append((line[0][3] - line[0][1]) /
                                          (line[0][2] - line[0][0]))
                    sorted_id = sorted(
                        range(len(distance_cout)),
                        key=lambda k: distance_cout[k],
                        reverse=True)

                    # 选取最长的15条线
                    for item in sorted_id[:15]:
                        line_2.append(lines[item])
                        # 当前tower到当前线的距离
                        dis = self.get_distance_point2line(
                            [x_tower_center, y_tower_center], lines[item][0])
                        if dis < 80:
                            line_3.append(lines[item])
                            line = lines[item]
                            k = (line[0][3] - line[0][1]) / (
                                line[0][2] - line[0][0])
                            enlarge_size = 0
                            k_max = k
                            # tower 在线左侧
                            if x1_lst[i_tower] < line[0][0]:
                                yy = int(k_max * (reserve_array.shape[1] -
                                                  x1_lst[i_tower]) +
                                         y1_lst[i_tower])

                                if yy > reserve_array.shape[0]:
                                    print('stop')
                                cv2.line(reserve_array,
                                         (x1_lst[i_tower], y1_lst[i_tower]),
                                         (reserve_array.shape[1], yy),
                                         (255, 255, 255), 3)
                            # tower在线的右侧
                            else:
                                yy = int(k_max * (0 - x1_lst[i_tower]) +
                                         y1_lst[i_tower])

                                if yy > reserve_array.shape[0]:
                                    print('stop')
                                cv2.line(reserve_array,
                                         (x1_lst[i_tower], y1_lst[i_tower]),
                                         (0, yy), (255, 255, 255), 3)

                for line in line_3:
                    pass
        flag_array[flag_array == 1] = 255
        # # rbg_array[flag_array==1] = 255
        # # rbg_array[(flag_array == 255)[:, :, np.newaxis].repeat(3, axis=2)] = 255
        process_array[(flag_array == 255)] = reserve_array[(flag_array == 255)]
        # 整片区域全保护，后面会有分层滤波
        process_all_array[(flag_array == 255)] = 255

        return process_array, process_all_array

    def region_protect_notower(self, edges2, mask_solo, segment_res):
        '''
        导线保护区域提取
        Args:
            edges2: 高程梯度图(包含疑似导线)
            mask_solo: 模型预测分割图
            segment_res: 模型预测分割图
        Returns:
            process_array: 踢除非导线与塔的高程梯度图
            process_all_array: 踢除塔的导线保护区mask
            x1_lst, x2_lst, y1_lst, y2_lst: 塔坐标
        '''
        # 编解码 code source : https://blog.csdn.net/together_cz/article/details/112233772
        reserve_array = copy.deepcopy(edges2)
        # 图像编解码，为了更好的找到导线（类似模糊操作，但是电线点连接能力更强）
        imgEncodeJpg = cv2.imencode('.jpg', edges2)[1]
        dataEncodeJpg = np.array(imgEncodeJpg)
        imgDecodeJpg = cv2.imdecode(dataEncodeJpg, cv2.IMREAD_COLOR)
        edges2, thresh2 = cv2.threshold(imgDecodeJpg[:, :, 0], 0, 255,
                                        cv2.THRESH_BINARY)
        # 框选塔的区域，输出对应的坐标点
        x1_lst, x2_lst, y1_lst, y2_lst, x1_n_lst, x2_n_lst, y1_n_lst, y2_n_lst, min_rect_list = self.find_rectangular_in_array_merge(
            mask_solo, reserve_array, ' ')
        # 最终保护电线区域的array
        process_array = np.zeros(
            thresh2.shape)  #copy.deepcopy(reserve_array) #
        process_all_array = np.zeros(
            thresh2.shape)  #copy.deepcopy(reserve_array)#
        # ---------    找出塔间的导线 --------------
        # 遍历所有的矩形框，找到距离当前位置最近的三个tower，对这个区域做直线提取
        # 这个位置循环可以加速
        for idx in range(len(x1_lst)):
            distance_list = []
            cur_x = x1_lst[idx] + (x2_lst[idx] - x1_lst[idx]) // 2
            cur_y = y1_lst[idx] + (y2_lst[idx] - y1_lst[idx]) // 2

            cur_size_x = np.abs(x1_lst[idx] - x2_lst[idx]) // 2 + 30
            cur_size_y = np.abs(y1_lst[idx] - y2_lst[idx]) // 2 + 30

            for idy in range(len(x1_lst)):
                if idy != idx:
                    neigh_x = (x1_lst[idy] + x2_lst[idy]) // 2
                    neigh_y = (y1_lst[idy] + y2_lst[idy]) // 2
                    distance_list.append(
                        np.sqrt((cur_y - neigh_y)**2 + (cur_x - neigh_x)**2))
                else:
                    distance_list.append(0)
            sorted_id = sorted(
                range(len(distance_list)),
                key=lambda k: distance_list[k],
                reverse=False)

            for item in sorted_id[1:6]:  #原版本是4
                neigh_x = (x1_lst[item] + x2_lst[item]) // 2
                neigh_y = (y1_lst[item] + y2_lst[item]) // 2
                # 相邻塔的保护区域宽度由宽的塔决定
                size_x = max(
                    np.abs(x1_lst[item] - x2_lst[item]) // 2 + 30, cur_size_x)
                size_y = max(
                    np.abs(y1_lst[item] - y2_lst[item]) // 2 + 30, cur_size_y)

                # 判断临近塔和当前塔的位置关系,若k非常大(线近似竖直状态),旋转坐标轴计算导线区域，以防k过大干扰导线区域计算
                k = (neigh_y - cur_y) / (neigh_x - cur_x)
                if np.abs(k) > 1:
                    # 当前分支x边比y边  长
                    if (cur_y) > (neigh_y):
                        flag = -1
                    else:
                        flag = 1
                    k = (neigh_x - cur_x) / (neigh_y - cur_y)
                    # 框选保护的区域(tower之间)
                    for ii in range(cur_y, neigh_y, flag):
                        for bb in range(-size_x, size_x):
                            # yyy=cur_y+bb#
                            xxx = min(
                                int(k * (ii - cur_y) + cur_x + bb),
                                reserve_array.shape[1] - 1)
                            if thresh2[ii, xxx] != 0:
                                process_array[ii, xxx] = reserve_array[ii, xxx]
                            process_all_array[
                                ii, xxx] = 255  #reserve_array[ii, xxx]
                            # rbg_array[ii, xxx, :] = 0  # 255
                            thresh2[ii, xxx] = 0

                else:
                    # 当前分支x边比y边  长
                    if (cur_x) > (neigh_x):
                        flag = -1
                    else:
                        flag = 1
                    # 框选保护的区域
                    for ii in range(cur_x, neigh_x, flag):
                        for bb in range(-size_y, size_y):
                            # yyy=cur_y+bb#
                            yyy = min(
                                int(k * (ii - cur_x) + cur_y + bb),
                                reserve_array.shape[0] - 1)
                            if thresh2[yyy, ii] != 0:
                                process_array[yyy, ii] = reserve_array[yyy, ii]
                            process_all_array[
                                yyy, ii] = 255  #reserve_array[yyy, ii]
                            # rbg_array[yyy, ii, :] = 0  # 255
                            thresh2[yyy, ii] = 0
        # 上述步骤完成后，thresh2 tower之间的导线已经被消除掉了（消除导线为了下面步骤hough变换）
        # cut True: 图像较大，需要切分； cut False：小图可以直接处理
        cut = True
        # ----------  记录tower之外的电线的位置  ------------------
        flag_array = np.zeros(thresh2.shape)
        if cut:
            # 需要对整张图进行切片，要不然会直接exit
            for i in np.arange(0, thresh2.shape[0], 10000):
                for j in np.arange(0, thresh2.shape[1], 10000):
                    process_array2 = thresh2[i:i + 10000, j:j + 10000]
                    lines = cv2.HoughLinesP(
                        np.uint8(process_array2),
                        1,
                        np.pi / 180,
                        60,
                        minLineLength=180,
                        maxLineGap=10)
                    # lines = cv2.HoughLinesP(np.uint8(process_array2), 1, np.pi / 180, 30, minLineLength=100,
                    #                         maxLineGap=80)
                    distance_cout = []
                    k_gradient = []
                    line_2 = []
                    line_3 = []

                    for i_tower in range(len(x1_lst)):
                        y_tower_center = (y2_lst[i_tower] +
                                          y1_lst[i_tower]) // 2
                        x_tower_center = (x2_lst[i_tower] +
                                          x1_lst[i_tower]) // 2
                        dis_max_thres = max(
                            np.abs(y2_lst[i_tower] - y1_lst[i_tower]) // 2,
                            np.abs(x2_lst[i_tower] - x1_lst[i_tower]) //
                            2) + 30
                        if lines is not None:
                            distance_cout = []
                            for line in lines:
                                distance_cout.append(
                                    (line[0][3] - line[0][1])**2 +
                                    (line[0][2] - line[0][0])**2)
                                k_gradient.append((line[0][3] - line[0][1]) /
                                                  (line[0][2] - line[0][0]))
                            sorted_id = sorted(
                                range(len(distance_cout)),
                                key=lambda k: distance_cout[k],
                                reverse=True)

                            # 选取最长的15条线
                            # for item in sorted_id[:15]:
                            for item in sorted_id[:20]:
                                line_2.append(lines[item])

                                # 当前tower到当前线的距离
                                dis = self.get_distance_point2line(
                                    [x_tower_center, y_tower_center], [
                                        lines[item][0][0] + j,
                                        lines[item][0][1] + i,
                                        lines[item][0][2] + j,
                                        lines[item][0][3] + i
                                    ])

                                # 后面可以限制，每根线在一个塔上
                                if dis < dis_max_thres:
                                    line_3.append(lines[item])
                                    line = lines[item]
                                    k = (line[0][3] - line[0][1]) / (
                                        line[0][2] - line[0][0])
                                    enlarge_size = 0
                                    k_max = k
                                    # tower 在线左侧
                                    if x1_lst[i_tower] < (line[0][0] + j):
                                        # it is not used but error removed in 2022.12.7
                                        # yy = int(k_max * (reserve_array.shape[1] - x1_lst[i_tower]) + y1_lst[i_tower])

                                        # if yy > rbg_array.shape[0]:
                                        #     print('stop')
                                        if np.sqrt(
                                            (line[0][1] - line[0][3])**2 +
                                            (line[0][0] -
                                             line[0][2])**2) > 800:
                                            # cv2.line(rbg_array, (x1_lst[i_tower], y1_lst[i_tower]), (rbg_array.shape[1], yy),
                                            #          (255, 255, 255), 3)
                                            # 提取这片区域
                                            if np.abs(k) > 1:
                                                # y axis fixed, == y_tower_center
                                                # x range from x_tower_center  (-size_x, size_x)
                                                k = (line[0][2] -
                                                     line[0][0]) / (
                                                         line[0][3] -
                                                         line[0][1])
                                                flag = 1
                                                # 4号区域
                                                if k > 0:
                                                    # 这边应该可以直接fill填充来实现

                                                    for ii in range(
                                                            y_tower_center,
                                                            reserve_array.
                                                            shape[0], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#

                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1
                                                else:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1

                                            else:
                                                # x axis fixed, == x_tower_center
                                                # y range from y_tower_center  (-size_y, size_y)
                                                flag = 1
                                                if k > 0:
                                                    for ii in range(
                                                            x_tower_center,
                                                            reserve_array.
                                                            shape[1], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy < (
                                                                    reserve_array
                                                                    .shape[0]):
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1
                                                else:
                                                    for ii in range(
                                                            x_tower_center,
                                                            reserve_array.
                                                            shape[1], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy > 0:
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1

                                    # tower在线的右侧
                                    else:
                                        # it is not used but error removed in 2022.12.7
                                        # yy = int(k_max * (0 - x1_lst[i_tower]) + y1_lst[i_tower])

                                        # if yy > rbg_array.shape[0]:
                                        #     print('stop')
                                        if np.sqrt(
                                            (line[0][1] - line[0][3])**2 +
                                            (line[0][0] -
                                             line[0][2])**2) > 800:
                                            # cv2.line(rbg_array, (x1_lst[i_tower], y1_lst[i_tower]), (0, yy),
                                            #          (255, 255, 255), 3)
                                            if np.abs(k) > 1:
                                                # y axis fixed, == y_tower_center
                                                # x range from x_tower_center  (-size_x, size_x)
                                                k = (line[0][2] -
                                                     line[0][0]) / (
                                                         line[0][3] -
                                                         line[0][1])
                                                flag = 1
                                                if k > 0:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx > 0:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1
                                                else:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1

                                            else:
                                                # x axis fixed, == x_tower_center
                                                # y range from y_tower_center  (-size_y, size_y)
                                                flag = 1
                                                if k < 0:
                                                    for ii in range(
                                                            0, x_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy < (
                                                                    reserve_array
                                                                    .shape[0]):
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1
                                                else:
                                                    for ii in range(
                                                            0, x_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy > 0:
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1

                        # 取最长的几条线
                        for line in line_3:
                            if True:  # np.sqrt((line[0][1]-line[0][3])**2 + (line[0][0]-line[0][2])**2)>800:
                                # cv2.line(rbg_array, (line[0][0] + j, line[0][1] + i), (line[0][2] + j, line[0][3] + i),
                                #          (255, 255, 50), 3)
                                pass
        else:
            process_array2 = thresh2
            lines = cv2.HoughLinesP(
                np.uint8(process_array2),
                1,
                np.pi / 180,
                60,
                minLineLength=180,
                maxLineGap=10)
            distance_cout = []
            k_gradient = []
            line_2 = []
            line_3 = []

            # 按tower进行搜索
            # 如果所有tower到线的距离都很大，那么这个tower不需要保护
            for i_tower in range(len(x1_lst)):
                y_tower_center = (y2_lst[i_tower] + y1_lst[i_tower]) // 2
                x_tower_center = (x2_lst[i_tower] + x1_lst[i_tower]) // 2
                if lines is not None:
                    distance_cout = []
                    for line in lines:
                        distance_cout.append((line[0][3] - line[0][1])**2 +
                                             (line[0][2] - line[0][0])**2)
                        k_gradient.append((line[0][3] - line[0][1]) /
                                          (line[0][2] - line[0][0]))
                    sorted_id = sorted(
                        range(len(distance_cout)),
                        key=lambda k: distance_cout[k],
                        reverse=True)

                    # 选取最长的15条线
                    for item in sorted_id[:15]:
                        line_2.append(lines[item])
                        # 当前tower到当前线的距离
                        dis = self.get_distance_point2line(
                            [x_tower_center, y_tower_center], lines[item][0])
                        if dis < 80:
                            line_3.append(lines[item])
                            line = lines[item]
                            k = (line[0][3] - line[0][1]) / (
                                line[0][2] - line[0][0])
                            enlarge_size = 0
                            k_max = k
                            # tower 在线左侧
                            if x1_lst[i_tower] < line[0][0]:
                                yy = int(k_max * (reserve_array.shape[1] -
                                                  x1_lst[i_tower]) +
                                         y1_lst[i_tower])

                                if yy > reserve_array.shape[0]:
                                    print('stop')
                                cv2.line(reserve_array,
                                         (x1_lst[i_tower], y1_lst[i_tower]),
                                         (reserve_array.shape[1], yy),
                                         (255, 255, 255), 3)
                            # tower在线的右侧
                            else:
                                yy = int(k_max * (0 - x1_lst[i_tower]) +
                                         y1_lst[i_tower])

                                if yy > reserve_array.shape[0]:
                                    print('stop')
                                cv2.line(reserve_array,
                                         (x1_lst[i_tower], y1_lst[i_tower]),
                                         (0, yy), (255, 255, 255), 3)

                for line in line_3:
                    pass
        flag_array[flag_array == 1] = 255
        # # rbg_array[flag_array==1] = 255
        # # rbg_array[(flag_array == 255)[:, :, np.newaxis].repeat(3, axis=2)] = 255
        process_array[(flag_array == 255)] = reserve_array[(flag_array == 255)]

        # 整片区域全保护，后面会有分层滤波
        process_all_array[(flag_array == 255)] = 255

        process_all_array = process_all_array[:, :, np.newaxis].repeat(3, -1)

        # 去掉tower区域
        for idx_item in range(len(x1_lst)):
            points_array = np.array([[x1_lst[idx_item], y1_lst[idx_item]],
                                     [x1_lst[idx_item], y2_lst[idx_item]],
                                     [x2_lst[idx_item], y2_lst[idx_item]],
                                     [x2_lst[idx_item], y1_lst[idx_item]]])
            # cv2.fillPoly(process_all_array, [points_array], (0, 0, 0))
            # cv2.fillPoly(process_all_array, [points_array], (255, 255, 255))
            # 防止这个区域会变成其他类别，后面会有tower修正

            cv2.fillPoly(process_all_array, [min_rect_list[idx_item]],
                         (0, 0, 0))
            cv2.fillPoly(segment_res, [min_rect_list[idx_item]], 6)

            # segment_res[y1_lst[idx_item]:y2_lst[idx_item],
            #                      x1_lst[idx_item]:x2_lst[idx_item]] = 6
            # 这里可以加入和梯度塔同步约束，能够减少多检出的tower数量
        process_all_array = process_all_array[:, :, 0]

        # process error tower（误识别的塔需要剔除）
        for idx_n_item in range(len(x1_n_lst)):
            # 这里面做浅拷贝，为了能够让外参同步改变
            error_tower_region = segment_res[
                y1_n_lst[idx_n_item]:y2_n_lst[idx_n_item],
                x1_n_lst[idx_n_item]:x2_n_lst[idx_n_item]]
            error_tower_region[error_tower_region == 6] = 0

        return process_array, process_all_array, x1_lst, x2_lst, y1_lst, y2_lst

    def region_protect_notower_cvcoutour(self, edges2, mask_solo, segment_res):
        '''

        Args:
            edges2: 高程梯度图
            mask_solo_file: 分割模型预测结果
            segment_res: 分割模型预测结果
        Returns:

        '''
        # 编解码 code source : https://blog.csdn.net/together_cz/article/details/112233772
        reserve_array = copy.deepcopy(edges2)
        # 图像编解码，为了更好的找到导线（类似模糊操作，但是电线点连接能力更强）
        imgEncodeJpg = cv2.imencode('.jpg', edges2)[1]
        dataEncodeJpg = np.array(imgEncodeJpg)
        imgDecodeJpg = cv2.imdecode(dataEncodeJpg, cv2.IMREAD_COLOR)
        edges2, thresh2 = cv2.threshold(imgDecodeJpg[:, :, 0], 0, 255,
                                        cv2.THRESH_BINARY)
        # 框选塔的区域，输出对应的坐标点
        x1_lst, x2_lst, y1_lst, y2_lst, x1_n_lst, x2_n_lst, y1_n_lst, y2_n_lst, min_rect_list = self.find_rectangular_in_array_merge(
            mask_solo, reserve_array, ' ')
        # 最终保护电线区域的array
        process_array = np.zeros(
            thresh2.shape)  #copy.deepcopy(reserve_array) #
        process_all_array = np.zeros(
            thresh2.shape)  #copy.deepcopy(reserve_array)#
        # 遍历所有的矩形框，找到距离当前位置最近的三个tower，对这个区域做直线提取
        # 这个位置循环可以加速
        for idx in range(len(x1_lst)):
            distance_list = []
            cur_x = x1_lst[idx] + (x2_lst[idx] - x1_lst[idx]) // 2
            cur_y = y1_lst[idx] + (y2_lst[idx] - y1_lst[idx]) // 2

            cur_size_x = np.abs(x1_lst[idx] - x2_lst[idx]) // 2 + 30
            cur_size_y = np.abs(y1_lst[idx] - y2_lst[idx]) // 2 + 30

            for idy in range(len(x1_lst)):
                if idy != idx:
                    neigh_x = (x1_lst[idy] + x2_lst[idy]) // 2
                    neigh_y = (y1_lst[idy] + y2_lst[idy]) // 2
                    distance_list.append(
                        np.sqrt((cur_y - neigh_y)**2 + (cur_x - neigh_x)**2))
                else:
                    distance_list.append(0)
            sorted_id = sorted(
                range(len(distance_list)),
                key=lambda k: distance_list[k],
                reverse=False)

            for item in sorted_id[1:4]:
                neigh_x = (x1_lst[item] + x2_lst[item]) // 2
                neigh_y = (y1_lst[item] + y2_lst[item]) // 2
                # 相邻塔的保护区域宽度由宽的塔决定
                size_x = max(
                    np.abs(x1_lst[item] - x2_lst[item]) // 2 + 30, cur_size_x)
                size_y = max(
                    np.abs(y1_lst[item] - y2_lst[item]) // 2 + 30, cur_size_y)

                # 判断临近塔和当前塔的位置关系
                k = (neigh_y - cur_y) / (neigh_x - cur_x)
                # 若k很大,极小的x波动都会造成y的较大抖动。为了缓解这个问题,将y作为因变量来计算x
                if np.abs(k) > 1:
                    # 当前分支x边比y边  长
                    if (cur_y) > (neigh_y):
                        flag = -1
                    else:
                        flag = 1
                    k = (neigh_x - cur_x) / (neigh_y - cur_y)
                    # 框选保护的区域(tower之间)

                    for ii in range(cur_y, neigh_y, flag):
                        for bb in range(-size_x, size_x):
                            # yyy=cur_y+bb#
                            xxx = min(
                                int(k * (ii - cur_y) + cur_x + bb),
                                reserve_array.shape[1] - 1)
                            if thresh2[ii, xxx] != 0:
                                process_array[ii, xxx] = reserve_array[ii, xxx]
                            process_all_array[
                                ii, xxx] = 255  #reserve_array[ii, xxx]
                            # rbg_array[ii, xxx, :] = 0  # 255
                            thresh2[ii, xxx] = 0

                else:
                    # 当前分支x边比y边  长
                    if (cur_x) > (neigh_x):
                        flag = -1
                    else:
                        flag = 1
                    # 框选保护的区域
                    for ii in range(cur_x, neigh_x, flag):
                        for bb in range(-size_y, size_y):
                            # yyy=cur_y+bb#
                            yyy = min(
                                int(k * (ii - cur_x) + cur_y + bb),
                                reserve_array.shape[0] - 1)
                            if thresh2[yyy, ii] != 0:
                                process_array[yyy, ii] = reserve_array[yyy, ii]
                            process_all_array[
                                yyy, ii] = 255  #reserve_array[yyy, ii]
                            # rbg_array[yyy, ii, :] = 0  # 255
                            thresh2[yyy, ii] = 0
        # cv2.imwrite('/data/libin/part15/z132_10000_12000/uio.png',thresh2)
        # return process_array, process_all_array, x1_lst,x2_lst,y1_lst,y2_lst
        # 上述步骤完成后，thresh2 tower之间的导线已经被消除掉了（消除导线为了下面步骤hough变换）
        # cut True: 图像较大，需要切分； cut False：小图可以直接处理
        cut = True
        # 记录tower之外的电线的位置
        flag_array = np.zeros(thresh2.shape)
        if cut:
            # 需要对整张图进行切片，要不然会直接exit
            for i in np.arange(0, thresh2.shape[0], 10000):
                for j in np.arange(0, thresh2.shape[1], 10000):
                    process_array2 = thresh2[i:i + 10000, j:j + 10000]
                    lines = cv2.HoughLinesP(
                        np.uint8(process_array2),
                        1,
                        np.pi / 180,
                        60,
                        minLineLength=180,
                        maxLineGap=10)
                    # lines = cv2.HoughLinesP(np.uint8(process_array2), 1, np.pi / 180, 30, minLineLength=100,
                    #                         maxLineGap=80)
                    distance_cout = []
                    k_gradient = []
                    line_2 = []
                    line_3 = []

                    for i_tower in range(len(x1_lst)):
                        y_tower_center = (y2_lst[i_tower] +
                                          y1_lst[i_tower]) // 2
                        x_tower_center = (x2_lst[i_tower] +
                                          x1_lst[i_tower]) // 2
                        dis_max_thres = max(
                            np.abs(y2_lst[i_tower] - y1_lst[i_tower]) // 2,
                            np.abs(x2_lst[i_tower] - x1_lst[i_tower]) //
                            2) + 30
                        if lines is not None:
                            distance_cout = []
                            for line in lines:
                                distance_cout.append(
                                    (line[0][3] - line[0][1])**2 +
                                    (line[0][2] - line[0][0])**2)
                                k_gradient.append((line[0][3] - line[0][1]) /
                                                  (line[0][2] - line[0][0]))
                            sorted_id = sorted(
                                range(len(distance_cout)),
                                key=lambda k: distance_cout[k],
                                reverse=True)

                            # 选取最长的15条线
                            # for item in sorted_id[:15]:
                            for item in sorted_id[:20]:
                                line_2.append(lines[item])
                                # 当前tower到当前线的距离
                                dis = self.get_distance_point2line(
                                    [x_tower_center, y_tower_center], [
                                        lines[item][0][0] + j,
                                        lines[item][0][1] + i,
                                        lines[item][0][2] + j,
                                        lines[item][0][3] + i
                                    ])

                                # 后面可以限制，每根线在一个塔上
                                if dis < dis_max_thres:
                                    line_3.append(lines[item])
                                    line = lines[item]
                                    k = (line[0][3] - line[0][1]) / (
                                        line[0][2] - line[0][0])
                                    enlarge_size = 0
                                    k_max = k
                                    # tower 在线左侧
                                    if x1_lst[i_tower] < (line[0][0] + j):
                                        yy = int(k_max *
                                                 (reserve_array.shape[1] -
                                                  x1_lst[i_tower]) +
                                                 y1_lst[i_tower])
                                        # if yy > rbg_array.shape[0]:
                                        #     print('stop')
                                        if np.sqrt(
                                            (line[0][1] - line[0][3])**2 +
                                            (line[0][0] -
                                             line[0][2])**2) > 800:
                                            # cv2.line(rbg_array, (x1_lst[i_tower], y1_lst[i_tower]), (rbg_array.shape[1], yy),
                                            #          (255, 255, 255), 3)
                                            # 提取这片区域
                                            if np.abs(k) > 1:
                                                # y axis fixed, == y_tower_center
                                                # x range from x_tower_center  (-size_x, size_x)
                                                k = (line[0][2] -
                                                     line[0][0]) / (
                                                         line[0][3] -
                                                         line[0][1])
                                                flag = 1
                                                # 4号区域
                                                if k > 0:
                                                    # 这边应该可以直接fill填充来实现
                                                    for ii in range(
                                                            y_tower_center,
                                                            reserve_array.
                                                            shape[0], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1
                                                else:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1

                                            else:
                                                # x axis fixed, == x_tower_center
                                                # y range from y_tower_center  (-size_y, size_y)
                                                flag = 1
                                                if k > 0:
                                                    for ii in range(
                                                            x_tower_center,
                                                            reserve_array.
                                                            shape[1], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy < (
                                                                    reserve_array
                                                                    .shape[0]):
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1
                                                else:
                                                    for ii in range(
                                                            x_tower_center,
                                                            reserve_array.
                                                            shape[1], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy > 0:
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1

                                    # tower在线的右侧
                                    else:
                                        yy = int(k_max *
                                                 (0 - x1_lst[i_tower]) +
                                                 y1_lst[i_tower])
                                        # if yy > rbg_array.shape[0]:
                                        #     print('stop')
                                        if np.sqrt(
                                            (line[0][1] - line[0][3])**2 +
                                            (line[0][0] -
                                             line[0][2])**2) > 800:
                                            # cv2.line(rbg_array, (x1_lst[i_tower], y1_lst[i_tower]), (0, yy),
                                            #          (255, 255, 255), 3)
                                            if np.abs(k) > 1:
                                                # y axis fixed, == y_tower_center
                                                # x range from x_tower_center  (-size_x, size_x)
                                                k = (line[0][2] -
                                                     line[0][0]) / (
                                                         line[0][3] -
                                                         line[0][1])
                                                flag = 1
                                                if k > 0:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx > 0:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1
                                                else:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1

                                            else:
                                                # x axis fixed, == x_tower_center
                                                # y range from y_tower_center  (-size_y, size_y)
                                                flag = 1
                                                if k < 0:
                                                    for ii in range(
                                                            0, x_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy < (
                                                                    reserve_array
                                                                    .shape[0]):
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1
                                                else:
                                                    for ii in range(
                                                            0, x_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy > 0:
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1

                        # 取最长的几条线
                        for line in line_3:
                            if True:  # np.sqrt((line[0][1]-line[0][3])**2 + (line[0][0]-line[0][2])**2)>800:
                                # cv2.line(rbg_array, (line[0][0] + j, line[0][1] + i), (line[0][2] + j, line[0][3] + i),
                                #          (255, 255, 50), 3)
                                pass
        else:
            process_array2 = thresh2
            lines = cv2.HoughLinesP(
                np.uint8(process_array2),
                1,
                np.pi / 180,
                60,
                minLineLength=180,
                maxLineGap=10)
            distance_cout = []
            k_gradient = []
            line_2 = []
            line_3 = []

            # 按tower进行搜索
            # 如果所有tower到线的距离都很大，那么这个tower不需要保护
            for i_tower in range(len(x1_lst)):
                y_tower_center = (y2_lst[i_tower] + y1_lst[i_tower]) // 2
                x_tower_center = (x2_lst[i_tower] + x1_lst[i_tower]) // 2
                if lines is not None:
                    distance_cout = []
                    for line in lines:
                        distance_cout.append((line[0][3] - line[0][1])**2 +
                                             (line[0][2] - line[0][0])**2)
                        k_gradient.append((line[0][3] - line[0][1]) /
                                          (line[0][2] - line[0][0]))
                    sorted_id = sorted(
                        range(len(distance_cout)),
                        key=lambda k: distance_cout[k],
                        reverse=True)

                    # 选取最长的15条线
                    for item in sorted_id[:15]:
                        line_2.append(lines[item])
                        # 当前tower到当前线的距离
                        dis = self.get_distance_point2line(
                            [x_tower_center, y_tower_center], lines[item][0])
                        if dis < 80:
                            line_3.append(lines[item])
                            line = lines[item]
                            k = (line[0][3] - line[0][1]) / (
                                line[0][2] - line[0][0])
                            enlarge_size = 0
                            k_max = k
                            # tower 在线左侧
                            if x1_lst[i_tower] < line[0][0]:
                                yy = int(k_max * (reserve_array.shape[1] -
                                                  x1_lst[i_tower]) +
                                         y1_lst[i_tower])

                                if yy > reserve_array.shape[0]:
                                    print('stop')
                                cv2.line(reserve_array,
                                         (x1_lst[i_tower], y1_lst[i_tower]),
                                         (reserve_array.shape[1], yy),
                                         (255, 255, 255), 3)
                            # tower在线的右侧
                            else:
                                yy = int(k_max * (0 - x1_lst[i_tower]) +
                                         y1_lst[i_tower])

                                if yy > reserve_array.shape[0]:
                                    print('stop')
                                cv2.line(reserve_array,
                                         (x1_lst[i_tower], y1_lst[i_tower]),
                                         (0, yy), (255, 255, 255), 3)

                for line in line_3:
                    pass
        flag_array[flag_array == 1] = 255
        # # rbg_array[flag_array==1] = 255
        # # rbg_array[(flag_array == 255)[:, :, np.newaxis].repeat(3, axis=2)] = 255
        process_array[(flag_array == 255)] = reserve_array[(flag_array == 255)]

        # 整片区域全保护，后面会有分层滤波
        process_all_array[(flag_array == 255)] = 255

        process_all_array = process_all_array[:, :, np.newaxis].repeat(3, -1)

        # 去掉tower区域
        for idx_item in range(len(x1_lst)):
            points_array = np.array([[x1_lst[idx_item], y1_lst[idx_item]],
                                     [x1_lst[idx_item], y2_lst[idx_item]],
                                     [x2_lst[idx_item], y2_lst[idx_item]],
                                     [x2_lst[idx_item], y1_lst[idx_item]]])
            # cv2.fillPoly(process_all_array, [points_array], (0, 0, 0))
            # cv2.fillPoly(process_all_array, [points_array], (255, 255, 255))
            # 防止这个区域会变成其他类别，后面会有tower修正

            cv2.fillPoly(process_all_array, [min_rect_list[idx_item]],
                         (0, 0, 0))
            cv2.fillPoly(segment_res, [min_rect_list[idx_item]], 6)

            # segment_res[y1_lst[idx_item]:y2_lst[idx_item],
            #                      x1_lst[idx_item]:x2_lst[idx_item]] = 6
            # 这里可以加入和梯度塔同步约束，能够减少多检出的tower数量
        process_all_array = process_all_array[:, :, 0]

        # process error tower
        for idx_n_item in range(len(x1_n_lst)):
            # 这里面做浅拷贝，为了能够让外参同步改变
            error_tower_region = segment_res[
                y1_n_lst[idx_n_item]:y2_n_lst[idx_n_item],
                x1_n_lst[idx_n_item]:x2_n_lst[idx_n_item]]
            error_tower_region[error_tower_region == 6] = 0

        return process_array, process_all_array, x1_lst, x2_lst, y1_lst, y2_lst

    def region_protect_notower_simplify(self, edges2, mask_solo):
        '''

        Args:
            edges2:
            mask_solo_file:

        Returns:

        '''
        # 编解码 code source : https://blog.csdn.net/together_cz/article/details/112233772
        reserve_array = copy.deepcopy(edges2)
        # 图像编解码，为了更好的找到导线（类似模糊操作，但是电线点连接能力更强）
        imgEncodeJpg = cv2.imencode('.jpg', edges2)[1]
        dataEncodeJpg = np.array(imgEncodeJpg)
        imgDecodeJpg = cv2.imdecode(dataEncodeJpg, cv2.IMREAD_COLOR)
        edges2, thresh2 = cv2.threshold(imgDecodeJpg[:, :, 0], 0, 255,
                                        cv2.THRESH_BINARY)
        # 框选塔的区域，输出对应的坐标点
        x1_lst, x2_lst, y1_lst, y2_lst = self.find_rectangular_in_array(
            mask_solo, thresh2, ' ')
        # 最终保护电线区域的array
        process_array = np.zeros(thresh2.shape)
        process_all_array = np.zeros(thresh2.shape)
        # 遍历所有的矩形框，找到距离当前位置最近的三个tower，对这个区域做直线提取
        # 这个位置循环可以加速
        for idx in range(len(x1_lst)):
            distance_list = []
            cur_x = x1_lst[idx] + (x2_lst[idx] - x1_lst[idx]) // 2
            cur_y = y1_lst[idx] + (y2_lst[idx] - y1_lst[idx]) // 2

            for idy in range(len(x1_lst)):
                if idy != idx:
                    neigh_x = (x1_lst[idy] + x2_lst[idy]) // 2
                    neigh_y = (y1_lst[idy] + y2_lst[idy]) // 2
                    distance_list.append(
                        np.sqrt((cur_y - neigh_y)**2 + (cur_x - neigh_x)**2))
                else:
                    distance_list.append(0)
            sorted_id = sorted(
                range(len(distance_list)),
                key=lambda k: distance_list[k],
                reverse=False)

            for item in sorted_id[1:4]:
                neigh_x = (x1_lst[item] + x2_lst[item]) // 2
                neigh_y = (y1_lst[item] + y2_lst[item]) // 2
                size_x = np.abs(x1_lst[item] - x2_lst[item]) // 2 + 30
                size_y = np.abs(y1_lst[item] - y2_lst[item]) // 2 + 30

                # 判断临近塔和当前塔的位置关系
                k = (neigh_y - cur_y) / (neigh_x - cur_x)
                if np.abs(k) > 1:
                    # 当前分支x边比y边  长
                    if (cur_y) > (neigh_y):
                        flag = -1
                    else:
                        flag = 1
                    k = (neigh_x - cur_x) / (neigh_y - cur_y)
                    # 框选保护的区域(tower之间)
                    for ii in range(cur_y, neigh_y, flag):
                        for bb in range(-size_x, size_x):
                            # yyy=cur_y+bb#
                            xxx = min(
                                int(k * (ii - cur_y) + cur_x + bb),
                                reserve_array.shape[1] - 1)
                            if thresh2[ii, xxx] != 0:
                                process_array[ii, xxx] = reserve_array[ii, xxx]
                                process_all_array[
                                    ii, xxx] = 255  #reserve_array[ii, xxx]
                            # rbg_array[ii, xxx, :] = 0  # 255
                            thresh2[ii, xxx] = 0

                else:
                    # 当前分支x边比y边  长
                    if (cur_x) > (neigh_x):
                        flag = -1
                    else:
                        flag = 1
                    # 框选保护的区域
                    for ii in range(cur_x, neigh_x, flag):
                        for bb in range(-size_y, size_y):
                            # yyy=cur_y+bb#
                            yyy = min(
                                int(k * (ii - cur_x) + cur_y + bb),
                                reserve_array.shape[0] - 1)
                            if thresh2[yyy, ii] != 0:
                                process_array[yyy, ii] = reserve_array[yyy, ii]
                                process_all_array[
                                    yyy, ii] = 255  #reserve_array[yyy, ii]
                            # rbg_array[yyy, ii, :] = 0  # 255
                            thresh2[yyy, ii] = 0

        # 上述步骤完成后，thresh2 tower之间的导线已经被消除掉了（消除导线为了下面步骤hough变换）
        # cut True: 图像较大，需要切分； cut False：小图可以直接处理
        cut = True
        # 记录tower之外的电线的位置
        flag_array = np.zeros(thresh2.shape)
        if cut:
            # 需要对整张图进行切片，要不然会直接exit
            for i in np.arange(0, thresh2.shape[0], 10000):
                for j in np.arange(0, thresh2.shape[1], 10000):
                    process_array2 = thresh2[i:i + 10000, j:j + 10000]
                    lines = cv2.HoughLinesP(
                        np.uint8(process_array2),
                        1,
                        np.pi / 180,
                        60,
                        minLineLength=180,
                        maxLineGap=10)
                    # lines = cv2.HoughLinesP(np.uint8(process_array2), 1, np.pi / 180, 30, minLineLength=100,
                    #                         maxLineGap=80)

                    distance_cout = []
                    k_gradient = []
                    line_2 = []
                    line_3 = []

                    for i_tower in range(len(x1_lst)):
                        y_tower_center = (y2_lst[i_tower] +
                                          y1_lst[i_tower]) // 2
                        x_tower_center = (x2_lst[i_tower] +
                                          x1_lst[i_tower]) // 2
                        dis_max_thres = max(
                            np.abs(y2_lst[i_tower] - y1_lst[i_tower]) // 2,
                            np.abs(x2_lst[i_tower] - x1_lst[i_tower]) //
                            2) + 30
                        if lines is not None:
                            distance_cout = []
                            for line in lines:
                                distance_cout.append(
                                    (line[0][3] - line[0][1])**2 +
                                    (line[0][2] - line[0][0])**2)
                                k_gradient.append((line[0][3] - line[0][1]) /
                                                  (line[0][2] - line[0][0]))
                            sorted_id = sorted(
                                range(len(distance_cout)),
                                key=lambda k: distance_cout[k],
                                reverse=True)

                            # 选取最长的15条线
                            for item in sorted_id[:15]:
                                line_2.append(lines[item])
                                # 当前tower到当前线的距离
                                dis = self.get_distance_point2line(
                                    [x_tower_center, y_tower_center], [
                                        lines[item][0][0] + j,
                                        lines[item][0][1] + i,
                                        lines[item][0][2] + j,
                                        lines[item][0][3] + i
                                    ])

                                # 后面可以限制，每根线在一个塔上
                                if dis < dis_max_thres:
                                    line_3.append(lines[item])
                                    line = lines[item]
                                    k = (line[0][3] - line[0][1]) / (
                                        line[0][2] - line[0][0])
                                    enlarge_size = 0
                                    k_max = k
                                    # tower 在线左侧
                                    if x1_lst[i_tower] < (line[0][0] + j):
                                        yy = int(k_max *
                                                 (reserve_array.shape[1] -
                                                  x1_lst[i_tower]) +
                                                 y1_lst[i_tower])
                                        # if yy > rbg_array.shape[0]:
                                        #     print('stop')
                                        if np.sqrt(
                                            (line[0][1] - line[0][3])**2 +
                                            (line[0][0] -
                                             line[0][2])**2) > 800:
                                            # cv2.line(rbg_array, (x1_lst[i_tower], y1_lst[i_tower]), (rbg_array.shape[1], yy),
                                            #          (255, 255, 255), 3)
                                            # 提取这片区域
                                            if np.abs(k) > 1:
                                                # y axis fixed, == y_tower_center
                                                # x range from x_tower_center  (-size_x, size_x)
                                                k = (line[0][2] -
                                                     line[0][0]) / (
                                                         line[0][3] -
                                                         line[0][1])
                                                flag = 1
                                                # 4号区域
                                                if k > 0:
                                                    # 这边应该可以直接fill填充来实现
                                                    for ii in range(
                                                            y_tower_center,
                                                            reserve_array.
                                                            shape[0], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1
                                                else:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1

                                            else:
                                                # x axis fixed, == x_tower_center
                                                # y range from y_tower_center  (-size_y, size_y)
                                                flag = 1
                                                if k > 0:
                                                    for ii in range(
                                                            x_tower_center,
                                                            reserve_array.
                                                            shape[1], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy < (
                                                                    reserve_array
                                                                    .shape[0]):
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1
                                                else:
                                                    for ii in range(
                                                            x_tower_center,
                                                            reserve_array.
                                                            shape[1], flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy > 0:
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1

                                    # tower在线的右侧
                                    else:
                                        yy = int(k_max *
                                                 (0 - x1_lst[i_tower]) +
                                                 y1_lst[i_tower])
                                        # if yy > rbg_array.shape[0]:
                                        #     print('stop')
                                        if np.sqrt(
                                            (line[0][1] - line[0][3])**2 +
                                            (line[0][0] -
                                             line[0][2])**2) > 800:

                                            # cv2.line(rbg_array, (x1_lst[i_tower], y1_lst[i_tower]), (0, yy),
                                            #          (255, 255, 255), 3)

                                            if np.abs(k) > 1:
                                                # y axis fixed, == y_tower_center
                                                # x range from x_tower_center  (-size_x, size_x)
                                                k = (line[0][2] -
                                                     line[0][0]) / (
                                                         line[0][3] -
                                                         line[0][1])
                                                flag = 1
                                                if k > 0:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx > 0:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1
                                                else:
                                                    for ii in range(
                                                            0, y_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            # yyy=cur_y+bb#
                                                            xxx = int(
                                                                k *
                                                                (ii -
                                                                 y_tower_center
                                                                 ) +
                                                                x_tower_center
                                                                + bb)
                                                            if xxx < reserve_array.shape[
                                                                    1]:
                                                                flag_array[
                                                                    ii,
                                                                    xxx] = 1

                                            else:
                                                # x axis fixed, == x_tower_center
                                                # y range from y_tower_center  (-size_y, size_y)
                                                flag = 1
                                                if k < 0:
                                                    for ii in range(
                                                            0, x_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy < (
                                                                    reserve_array
                                                                    .shape[0]):
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1
                                                else:
                                                    for ii in range(
                                                            0, x_tower_center,
                                                            flag):
                                                        for bb in range(
                                                                -dis_max_thres,
                                                                dis_max_thres):
                                                            yyy = int(
                                                                k_max *
                                                                (ii -
                                                                 x_tower_center
                                                                 ) +
                                                                y_tower_center
                                                                + bb)
                                                            if yyy > 0:
                                                                flag_array[
                                                                    yyy,
                                                                    ii] = 1

                        # 取最长的几条线
                        for line in line_3:
                            if True:  # np.sqrt((line[0][1]-line[0][3])**2 + (line[0][0]-line[0][2])**2)>800:
                                # cv2.line(rbg_array, (line[0][0] + j, line[0][1] + i), (line[0][2] + j, line[0][3] + i),
                                #          (255, 255, 50), 3)
                                pass
        else:
            process_array2 = thresh2
            lines = cv2.HoughLinesP(
                np.uint8(process_array2),
                1,
                np.pi / 180,
                60,
                minLineLength=180,
                maxLineGap=10)
            distance_cout = []
            k_gradient = []
            line_2 = []
            line_3 = []

            # 按tower进行搜索
            # 如果所有tower到线的距离都很大，那么这个tower不需要保护
            for i_tower in range(len(x1_lst)):
                y_tower_center = (y2_lst[i_tower] + y1_lst[i_tower]) // 2
                x_tower_center = (x2_lst[i_tower] + x1_lst[i_tower]) // 2
                if lines is not None:
                    distance_cout = []
                    for line in lines:
                        distance_cout.append((line[0][3] - line[0][1])**2 +
                                             (line[0][2] - line[0][0])**2)
                        k_gradient.append((line[0][3] - line[0][1]) /
                                          (line[0][2] - line[0][0]))
                    sorted_id = sorted(
                        range(len(distance_cout)),
                        key=lambda k: distance_cout[k],
                        reverse=True)

                    # 选取最长的15条线
                    for item in sorted_id[:15]:
                        line_2.append(lines[item])
                        # 当前tower到当前线的距离
                        dis = self.get_distance_point2line(
                            [x_tower_center, y_tower_center], lines[item][0])
                        if dis < 80:
                            line_3.append(lines[item])
                            line = lines[item]
                            k = (line[0][3] - line[0][1]) / (
                                line[0][2] - line[0][0])
                            enlarge_size = 0
                            k_max = k
                            # tower 在线左侧
                            if x1_lst[i_tower] < line[0][0]:
                                yy = int(k_max * (reserve_array.shape[1] -
                                                  x1_lst[i_tower]) +
                                         y1_lst[i_tower])

                                if yy > reserve_array.shape[0]:
                                    print('stop')
                                cv2.line(reserve_array,
                                         (x1_lst[i_tower], y1_lst[i_tower]),
                                         (reserve_array.shape[1], yy),
                                         (255, 255, 255), 3)
                            # tower在线的右侧
                            else:
                                yy = int(k_max * (0 - x1_lst[i_tower]) +
                                         y1_lst[i_tower])

                                if yy > reserve_array.shape[0]:
                                    print('stop')
                                cv2.line(reserve_array,
                                         (x1_lst[i_tower], y1_lst[i_tower]),
                                         (0, yy), (255, 255, 255), 3)

                for line in line_3:
                    pass
        flag_array[flag_array == 1] = 255
        # # rbg_array[flag_array==1] = 255
        # # rbg_array[(flag_array == 255)[:, :, np.newaxis].repeat(3, axis=2)] = 255
        process_array[(flag_array == 255)] = reserve_array[(flag_array == 255)]

        # 整片区域全保护，后面会有分层滤波
        process_all_array[(flag_array == 255)] = 255

        process_all_array = process_all_array[:, :, np.newaxis].repeat(3, -1)

        # 去掉tower区域
        for idx_item in range(len(x1_lst)):
            points_array = np.array([[x1_lst[idx_item], y1_lst[idx_item]],
                                     [x1_lst[idx_item], y2_lst[idx_item]],
                                     [x2_lst[idx_item], y2_lst[idx_item]],
                                     [x2_lst[idx_item], y1_lst[idx_item]]])
            cv2.fillPoly(process_all_array, [points_array], (0, 0, 0))
        process_all_array = process_all_array[:, :, 0]

        return process_array, process_all_array


def write_json(list_var, out_file):
    import os
    f = open(out_file, 'a+')
    for item in list_var:
        f.writelines(item + os.linesep)


@jit(nopython=True)
def copy_acc2(return_array, x_back, y_back, ave_back, cont_back):
    for i_back in range(len(x_back)):
        if return_array[y_back[i_back], x_back[i_back], 0] != 0:
            ave_back += return_array[y_back[i_back], x_back[i_back], 0]
            cont_back += 1
    return ave_back, cont_back


def write_dwg(imgg, segment_res, dwg_file, a, b, c, d, e, f, return_array):
    img3 = copy.deepcopy(segment_res)
    img3[(img3 == 1)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0

    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)

    # dwg_file = '/data/libin/part17/total_protect_region_thresh12/z202-d.dwg'
    object_name = 'TPFW'
    build_list = []

    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    thresh2 = thresh2[:, :, np.newaxis].repeat(3, axis=-1)
    cont_num = 1
    for points in contours:
        tmp_img = np.zeros(img3.shape, np.uint8)
        points_array = np.array(points, dtype=np.int32)
        # https://blog.csdn.net/weixin_43525427/article/details/105317567

        region_length = cv2.arcLength(points, False)
        region_sqare = cv2.contourArea(points)
        rect = cv2.minAreaRect(points)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        box_sqare = cv2.contourArea(box)

        x, y, w, h = cv2.boundingRect(points)  # 计算点集最外面的矩形边界
        # 因为这里面包含了，图像本身那个最大的框，所以用了if，来剔除那个图像本身的值。
        if x != 0 or y != 0 or w != thresh2.shape[1] or h != thresh2.shape[0]:
            # box_array = np.array([[x,y],[x+w,y],[x+w,y+w],[x+w,y]])
            box_array = np.array([[x, y], [x + w, y], [x + w, y + h],
                                  [x, y + h]])
            x_back, y_back = np.where((segment_res[y:y + h, x:x + w, 0] == 0))
            x_building, y_building = np.where((segment_res[y:y + h, x:x + w,
                                                           0] == 1))

            # # 这里只是back和building合，后面可以road和building合
            ave_back = 0
            cont_back = 0
            ave_back, cont_back = copy_acc2(return_array[y:y + h,
                                                         x:x + w, :], x_back,
                                            y_back, ave_back, cont_back)
            if cont_back > 0:
                ave_back /= cont_back

            ave_building = 0
            cont_building = 0
            ave_building, cont_building = copy_acc2(
                return_array[y:y + h, x:x + w, :], x_building, y_building,
                ave_building, cont_building)
            if cont_building > 0:
                ave_building /= cont_building
            if (ave_back == 0) and (ave_building > 0):
                tmp_array = return_array[y:y + h, x:x + w, :][[
                    return_array[y:y + h, x:x + w, :] > 0
                ]]
                if len(tmp_array) > 0:
                    ave_back = np.min(tmp_array)
            height_build = int(np.ceil(ave_building - ave_back))

            cv2.fillPoly(imgg, [points_array], (0, 0, 0))
            if (ave_building == 0) and (ave_back == 0):
                # cv2.fillPoly(imgg, [points_array], (0, 255, 255))
                cv2.fillPoly(imgg, [points_array], (0, 255, 0))

            if np.abs(ave_building - ave_back) > 2:
                # cv2.fillPoly(imgg, [box_array], (0, 255, 0))
                cv2.fillPoly(imgg, [points_array], (0, 255, 0))
            # 对小杂点滤除
            if (region_sqare < 800) and (region_length < 800):
                cv2.fillPoly(imgg, [points_array], (0, 0, 0))

        for ii in range(len(box)):
            lo = a + b * box[ii][0] + c * box[ii][1]
            la = d + e * box[ii][0] + f * box[ii][1]
            build_item = object_name + str(cont_num).rjust(
                3,
                '0') + '-' + str(ii + 1) + '-' + str(height_build) + ' ' + str(
                    lo) + ' ' + str(la) + ' ' + str(ave_building)
            build_list.append(build_item)
        cont_num += 1

    write_json(build_list, dwg_file)


@jit(nopython=True)
def re_set_zero(xx,
                yy,
                zz,
                a,
                b,
                c,
                d,
                e,
                f,
                mask,
                height_diff_array_flag,
                idx_list,
                mode=True):
    '''
    导线保护区 2D to 3D
    Args:
        mask: 2D图像导线保护区图(已剔除塔部分)
        height_diff_array_flag: 高程梯度图

    Returns:
        height_diff_array_flag: 将height_diff_array_flag置为0/7.保护区外为0,保护区为7
    '''
    for idx in idx_list:
        lo = xx[idx]
        la = yy[idx]
        # 将点云映射至对应图像坐标
        x = int((f * lo - c * la - a * f + c * d) / (b * f - c * e))
        y = int((e * lo - b * la - a * e + b * d) / (c * e - b * f))
        # 需要先对所有区域清零，否则会影响到3个tif同时推理区域覆盖问题（**重要步骤，不能省略）
        height_diff_array_flag[idx] = 0
        # 滤除不是该图像对应的点云
        if (x >= 0 and x < mask.shape[0] and y >= 0 and y < mask.shape[1]):
            height_diff_array_flag[idx] = mask[x][y][0] * 7


@jit(nopython=True)
def re_set_7class(xx,
                  yy,
                  zz,
                  a,
                  b,
                  c,
                  d,
                  e,
                  f,
                  mask,
                  height_diff_array_flag,
                  idx_list,
                  mode=True):
    '''
    更新height_diff_array_flag,通过分割结果补齐非导线区域点云类别属性
    Args:
        mode: 为True时,大的las;False:小的las

    Returns:

    '''
    # item = 0
    # index_list = []
    # index_list_next = []
    # step1:点云展开为二维平面
    for idx in idx_list:
        lo = xx[idx]
        la = yy[idx]
        x = int((f * lo - c * la - a * f + c * d) / (b * f - c * e))
        y = int((e * lo - b * la - a * e + b * d) / (c * e - b * f))
        # 这里约束是因为点云数据要多于可见光，不保护会存在越界
        if (x >= 0 and x < mask.shape[0] and y >= 0 and y < mask.shape[1]):
            height_diff_array_flag[idx] = mask[x][y][0]


@jit(nopython=True)
def _batch_find_patch2(img, part_size, a, b, c, d, e, f, xx_line, yy_line,
                       idx_line, xx, zz, hight_class):
    # idx_list_all = List()
    # idx_list_all.append(0)
    for i in np.arange(0, img.shape[0], part_size):
        for j in np.arange(0, img.shape[1], part_size):
            x_min = i
            x_max = i + part_size
            y_min = j
            y_max = j + part_size
            idx_list = [0]
            # 这里需要判决b,c,e,f的正负值情况
            if b >= 0:
                if c >= 0:
                    lo_min = a + b * x_min + c * y_min
                    lo_max = a + b * x_max + c * y_max
                else:
                    lo_min = a + b * x_min + c * y_max
                    lo_max = a + b * x_max + c * y_min
            else:
                if c >= 0:
                    lo_min = a + b * x_max + c * y_min
                    lo_max = a + b * x_min + c * y_max
                else:
                    lo_min = a + b * x_max + c * y_max
                    lo_max = a + b * x_min + c * y_min

            if e >= 0:
                if f >= 0:
                    la_min = d + e * x_min + f * y_min
                    la_max = d + e * x_max + f * y_max
                else:
                    la_min = d + e * x_min + f * y_max
                    la_max = d + e * x_max + f * y_min
            else:
                if f >= 0:
                    la_min = d + e * x_max + f * y_min
                    la_max = d + e * x_min + f * y_max
                else:
                    la_min = d + e * x_max + f * y_max
                    la_max = d + e * x_min + f * y_min

            # 平面分块区域对应的点云idx
            for iii in range(len(xx_line)):
                if (xx_line[iii] > lo_min) and (xx_line[iii] < lo_max) and (
                        yy_line[iii] > la_min) and (yy_line[iii] < la_max):
                    idx_list.append(idx_line[iii])
            idx_list = idx_list[1:]
            if len(idx_list) > 0:
                # patch_array = zz[idx_list]
                patch_array = [0]
                patch_max = 0
                patch_min = 10000
                for idx_zz in idx_list:
                    patch_array.append(zz[idx_zz])
                    if zz[idx_zz] > patch_max:
                        patch_max = zz[idx_zz]
                    if zz[idx_zz] < patch_min:
                        patch_min = zz[idx_zz]
                patch_array = patch_array[1:]
                # 位置1是高程z，位置0是x，patch_array是xoz平面分布的点
                # patch_max = np.max(patch_array[:])
                # patch_min = np.min(patch_array[:])

                h = 2  # 3#5 #这里分布高度设置成5米，可以调整
                # layer_list = np.arange(patch_min, patch_max, h)
                tmp_patch_value = patch_min
                while tmp_patch_value < patch_max:
                    sum_cur_tmp = 0
                    count = 0
                    for i_patch in patch_array:
                        if (i_patch < tmp_patch_value):
                            sum_cur_tmp += 1
                        if (i_patch >
                                tmp_patch_value) and (i_patch <
                                                      (tmp_patch_value + h)):
                            count += 1
                    if ((sum_cur_tmp / len(patch_array)) > 0.3) and (count
                                                                     == 0):
                        break
                    # if np.sum((patch_array[:]>tmp_patch_value) and (patch_array[:]<(tmp_patch_value+h)))==0:
                    #     break
                    tmp_patch_value += h

                # position_idx = [0]
                for item in range(len(patch_array[:])):
                    if patch_array[item] < tmp_patch_value:
                        # position_idx.append(item)
                        hight_class[idx_list[item]] = 0


class XozFilter():

    def __init__(self):
        pass

    # 这个函数是找到连续0最多的那一段
    def consititute_zero(self, zero_pos_list):
        max_len = 0
        start_pos = zero_pos_list[0]
        tmp_len = 0
        for item in range(len(zero_pos_list)):
            if item > 0:
                if zero_pos_list[item] - zero_pos_list[item - 1] == 1:
                    tmp_len += 1
                else:
                    if max_len < tmp_len:
                        max_len = tmp_len

                        start_pos = zero_pos_list[item - 1 - tmp_len]
                    tmp_len = 0
        return start_pos  #zero_pos_list[]

    # 这个函数是去除连续0少于6个的
    def consititute_zero_v2(self, zero_pos_list,max_len = 4):
        # start_pos = zero_pos_list[0]
        new_pos_list = []
        tmp_len = 0
        for item in range(len(zero_pos_list)):
            if item > 0:
                if zero_pos_list[item] - zero_pos_list[item - 1] == 1:
                    tmp_len += 1
                else:
                    if tmp_len >= max_len:
                        new_pos_list += zero_pos_list[item -
                                                      tmp_len:item].tolist()
                    tmp_len = 0
        return np.array(new_pos_list)  # zero_pos_list[]

    def divide_layer_filter(self, patch_array):
        if patch_array[:, 1].shape[0] > 50:
            # 取最小的10个值和最大的10个值
            min_idx = 25
            max_idx = -min_idx
            tmp_sort_array = np.sort(patch_array[:, 1])
            patch_array[:,
                        1][patch_array[:, 1] <
                           tmp_sort_array[min_idx]] = tmp_sort_array[min_idx]
            patch_array[:,
                        1][patch_array[:, 1] >
                           tmp_sort_array[max_idx]] = tmp_sort_array[max_idx]

            # 位置1是高程z，位置0是x，patch_array是xoz平面分布的点
            patch_max = tmp_sort_array[-1]  #np.max(patch_array[:, 1])
            patch_min = tmp_sort_array[0]  #np.min(patch_array[:, 1])
        else:
            patch_max = np.max(patch_array[:, 1])
            patch_min = np.min(patch_array[:, 1])

        h = 2  #3#5 #这里分布高度设置成5米，可以调整
        layer_list = np.arange(patch_min, patch_max, h)
        layer_dict = {}
        count_layer = (np.floor(
            (patch_array[:, 1] - patch_min) / h)).astype(np.int32)
        # init dict
        for item in range(int(np.ceil((patch_max - patch_min) / h))):
            layer_dict[item] = np.sum(count_layer == item)
        # 如果存在很大梯度差的点，那么需要把地面点滤除
        if 0 in layer_dict.values():
            # thres_max_0就是分割线，上半部分是电线，下半部分是地面点
            thres_max_0 = np.where(
                np.array(list(layer_dict.values())) == 0)[0][0]
            #找间距最大的
            # thres_max_0 = self.consititute_zero(np.where(np.array(list(layer_dict.values())) == 0)[0])
            # thres_max_0 = np.where(np.array(list(layer_dict.values())) == 0)[0][-1]
            position_idx = np.where(
                patch_array[:, 1] < layer_list[thres_max_0])[0]
            # reset_powerline[idx_x:idx_x + patch_x_size, idx_y:idx_y + patch_y_size, 0][
            #     return_array[idx_x:idx_x + patch_x_size, idx_y:idx_y + patch_y_size, 0] < layer_list[
            #         thres_max_0]] = 0
        else:
            position_idx = np.where(patch_array[:, 1] < patch_max)[0]

        return position_idx

    def divide_layer_filter_v2(self, patch_array):
        # 加入了零点判决
        if patch_array[:, 1].shape[0] > 50:
            # 取最小的10个值和最大的10个值
            min_idx = 25
            max_idx = -min_idx
            tmp_sort_array = np.sort(patch_array[:, 1])
            patch_array[:,
                        1][patch_array[:, 1] <
                           tmp_sort_array[min_idx]] = tmp_sort_array[min_idx]
            patch_array[:,
                        1][patch_array[:, 1] >
                           tmp_sort_array[max_idx]] = tmp_sort_array[max_idx]

        # 位置1是高程z，位置0是x，patch_array是xoz平面分布的点
        patch_max = np.max(patch_array[:, 1])
        patch_min = np.min(patch_array[:, 1])

        h = 1  #2#3#5 #这里分布高度设置成5米，可以调整
        layer_list = np.arange(patch_min, patch_max, h)
        layer_dict = {}
        count_layer = (np.floor(
            (patch_array[:, 1] - patch_min) / h)).astype(np.int32)
        # init dict
        for item in range(int(np.ceil((patch_max - patch_min) / h))):
            layer_dict[item] = np.sum(count_layer == item)
        # 如果存在很大梯度差的点，那么需要把地面点滤除
        if 0 in layer_dict.values():
            # thres_max_0就是分割线，上半部分是电线，下半部分是地面点
            # thres_max_0 = np.where(np.array(list(layer_dict.values())) == 0)[0][0]
            #找间距最大的(高程差最大的part)
            thres_max_0 = self.consititute_zero(
                np.where(np.array(list(layer_dict.values())) == 0)[0])
            # thres_max_0 = np.where(np.array(list(layer_dict.values())) == 0)[0][-1]
            position_idx = np.where(
                patch_array[:, 1] < layer_list[thres_max_0])[0]
            # reset_powerline[idx_x:idx_x + patch_x_size, idx_y:idx_y + patch_y_size, 0][
            #     return_array[idx_x:idx_x + patch_x_size, idx_y:idx_y + patch_y_size, 0] < layer_list[
            #         thres_max_0]] = 0
        else:
            position_idx = np.where(patch_array[:, 1] < patch_max)[0]

        return position_idx

    def divide_layer_filter_v3(self, patch_array):
        if patch_array[:, 1].shape[0] > 50:
            # 取最小的10个值和最大的10个值
            min_idx = 25
            max_idx = -min_idx
            tmp_sort_array = np.sort(patch_array[:, 1])
            patch_array[:,
                        1][patch_array[:, 1] <
                           tmp_sort_array[min_idx]] = tmp_sort_array[min_idx]
            patch_array[:,
                        1][patch_array[:, 1] >
                           tmp_sort_array[max_idx]] = tmp_sort_array[max_idx]

        # 位置1是高程z，位置0是x，patch_array是xoz平面分布的点
        patch_max = np.max(patch_array[:, 1])
        patch_min = np.min(patch_array[:, 1])

        h = 3  #2#3#5 #这里分布高度设置成5米，可以调整
        layer_list = np.arange(patch_min, patch_max, h)
        layer_dict = {}
        count_layer = (np.floor(
            (patch_array[:, 1] - patch_min) / h)).astype(np.int32)
        # init dict
        for item in range(int(np.ceil((patch_max - patch_min) / h))):
            layer_dict[item] = np.sum(count_layer == item)
        # 如果存在很大梯度差的点，那么需要把地面点滤除
        if 0 in layer_dict.values():
            # thres_max_0就是分割线，上半部分是电线，下半部分是地面点
            zero_list = np.where(np.array(list(layer_dict.values())) == 0)[0]
            for i_zero in zero_list:
                # 防止地面点被分成电线（假设保护区域里面地面点比电线点多）
                # if np.sum(patch_array[:, 1] < (layer_list[i_zero]+h)) / patch_array.shape[0] > 0.3:
                if np.sum(patch_array[:, 1] <
                          (layer_list[i_zero])) / patch_array.shape[0] > 0.5:
                    break

            thres_max_0 = i_zero  #np.where(np.array(list(layer_dict.values())) == 0)[0][0]
            #找间距最大的
            # thres_max_0 = self.consititute_zero(np.where(np.array(list(layer_dict.values())) == 0)[0])
            # thres_max_0 = np.where(np.array(list(layer_dict.values())) == 0)[0][-1]
            position_idx = np.where(
                patch_array[:, 1] < layer_list[thres_max_0])[0]
            # reset_powerline[idx_x:idx_x + patch_x_size, idx_y:idx_y + patch_y_size, 0][
            #     return_array[idx_x:idx_x + patch_x_size, idx_y:idx_y + patch_y_size, 0] < layer_list[
            #         thres_max_0]] = 0
        else:
            position_idx = np.where(patch_array[:, 1] < patch_max)[0]
            #可以再对梯度大的值进行保护

        return position_idx

    # 正常分辨率的操作，但是耗时太久
    def divide_layer_filter_v4(self, patch_array):
        if patch_array[:, 1].shape[0] > 50:
            # 取最小的10个值和最大的10个值
            min_idx = 25
            max_idx = -min_idx
            tmp_sort_array = np.sort(patch_array[:, 1])
            patch_array[:,
                        1][patch_array[:, 1] <
                           tmp_sort_array[min_idx]] = tmp_sort_array[min_idx]
            patch_array[:,
                        1][patch_array[:, 1] >
                           tmp_sort_array[max_idx]] = tmp_sort_array[max_idx]

        # 位置1是高程z，位置0是x，patch_array是xoz平面分布的点
        patch_max = np.max(patch_array[:, 1])
        patch_min = np.min(patch_array[:, 1])

        h = 3  #2#3#5 #这里分布高度设置成5米，可以调整
        tmp_value = patch_min + h
        zero_list = []
        while tmp_value < patch_max:
            tmp_array = patch_array[:, 1][(patch_array[:, 1] > (tmp_value - h))
                                          & (patch_array[:, 1] < tmp_value)]
            if len(tmp_array) > 0:
                tmp_value = np.max(tmp_array) + h
            else:
                zero_list.append(tmp_value)
                tmp_value += h
        if len(zero_list) > 0:
            # for i_zero in zero_list:
            #     # 防止地面点被分成电线（假设保护区域里面地面点比电线点多）
            #     if np.sum(patch_array[:, 1] < i_zero) / patch_array.shape[0] > 0.5:
            #         break
            idx = 0
            while (np.sum(patch_array[:, 1] < zero_list[idx]) /
                   patch_array.shape[0] < 0.5):
                idx += 1
            position_idx = np.where(patch_array[:, 1] < zero_list[idx])[0]
        else:
            position_idx = np.where(patch_array[:, 1] < patch_max)[0]

        return position_idx

    def divide_layer_filter_v5(self, patch_array,margin = 20):
        '''
        找出所有非导线的点
        1. 在Z轴方向对所有点按照一定间距分层
        2. 统计所有层内点数
        3. 找出连续空的层,若层数大于阈值则认为此处存在导线
        4. 将低于连续空层以下的点认为地面点

        Args:
            patch_array: xoz坐标表示的点云坐标
            margin: 导线与地面最小间距
        '''
        # 对极值做修正，避免噪声点
        # if patch_array[:, 1].shape[0] > 10:
        #     # 取最小的10个值和最大的10个值
        #     min_idx = 5
        #     max_idx = -min_idx
        #     tmp_sort_array = np.sort(patch_array[:, 1])
        #     patch_array[:,
        #                 1][patch_array[:, 1] <
        #                    tmp_sort_array[min_idx]] = tmp_sort_array[min_idx]
        #     patch_array[:,
        #                 1][patch_array[:, 1] >
        #                    tmp_sort_array[max_idx]] = tmp_sort_array[max_idx]

        # 位置1是高程z，位置0是x，patch_array是xoz平面分布的点
        patch_max = np.max(patch_array[:, 1])
        patch_min = np.min(patch_array[:, 1])

        # h设置小一些，然后取连续0的个数，这样能在保证耗时的情况下保证分辨率
        
        h = 0.5  #3#2#3#5 #这里分布高度设置成5米，可以调整
        layer_list = np.arange(patch_min, patch_max, h)
        layer_dict = {}
        count_layer = (np.floor(
            (patch_array[:, 1] - patch_min) / h)).astype(np.int32)
        # init dict
        for item in range(int(np.ceil((patch_max - patch_min) / h))):
            layer_dict[item] = np.sum(count_layer == item)
        # 如果存在很大梯度差的点，那么需要把地面点滤除
        if 0 in layer_dict.values():
            # thres_max_0就是分割线，上半部分是电线，下半部分是地面点
            zero_list = np.where(np.array(list(layer_dict.values())) == 0)[0]
            zero_list = self.consititute_zero_v2(zero_list,max_len=round(margin/h))
            # print(layer_dict,zero_list)
            if len(zero_list) > 0:
                # for i_zero in zero_list:
                #     # 防止地面点被分成电线（假设保护区域里面地面点比电线点多）
                #     if np.sum(patch_array[:, 1] < (
                #             layer_list[i_zero])) / patch_array.shape[0] > 0.3:
                #         break
                # thres_max_0 = i_zero  #np.where(np.array(list(layer_dict.values())) == 0)[0][0]

                thres_max_0 = max(zero_list)
                #找间距最大的
                # thres_max_0 = self.consititute_zero_v2(np.where(np.array(list(layer_dict.values())) == 0)[0])
                # thres_max_0 = np.where(np.array(list(layer_dict.values())) == 0)[0][-1]
                position_idx = np.where(
                    patch_array[:, 1] <= layer_list[thres_max_0])[0]
                # reset_powerline[idx_x:idx_x + patch_x_size, idx_y:idx_y + patch_y_size, 0][
                #     return_array[idx_x:idx_x + patch_x_size, idx_y:idx_y + patch_y_size, 0] < layer_list[
                #         thres_max_0]] = 0
            else:
                position_idx = np.where(patch_array[:, 1] <= patch_max)[0]

        else:
            position_idx = np.where(patch_array[:, 1] <= patch_max)[0]
            #可以再对梯度大的值进行保护

        return position_idx

    def xoz_filter_modify(self, img, a, b, c, d, e, f, xx, yy, zz,
                          hight_class):
        '''
        1.对保护区域提取横向和纵向部分，分开处理（防止纵向部分在截取后跨度范围太大）--直方图？按均值以上进行切分？遇到了困难
        2.横向部分，按x方向截取；（这里的x方式不是飞行方向，而是影像的x轴）
        2.1 然后投影到y轴，通过聚类方法将平行保护区分开；
        2.2 对分开的区域分别做DBSCAN，把地面区分离开
        3.同理纵向部分
        hight_class : 保护区域
        Returns:

        '''
        # 可以按照1500*1500区域进行划分
        part_size = 1500  #300  # 1500
        for i in np.arange(0, img.shape[0], part_size):
            for j in np.arange(0, img.shape[1], part_size):
                x_min = i
                x_max = i + part_size
                y_min = j
                y_max = j + part_size

                # 这里需要判决b,c,e,f的正负值情况
                if b >= 0:
                    if c >= 0:
                        lo_min = a + b * x_min + c * y_min
                        lo_max = a + b * x_max + c * y_max
                    else:
                        lo_min = a + b * x_min + c * y_max
                        lo_max = a + b * x_max + c * y_min
                else:
                    if c >= 0:
                        lo_min = a + b * x_max + c * y_min
                        lo_max = a + b * x_min + c * y_max
                    else:
                        lo_min = a + b * x_max + c * y_max
                        lo_max = a + b * x_min + c * y_min

                if e >= 0:
                    if f >= 0:
                        la_min = d + e * x_min + f * y_min
                        la_max = d + e * x_max + f * y_max
                    else:
                        la_min = d + e * x_min + f * y_max
                        la_max = d + e * x_max + f * y_min
                else:
                    if f >= 0:
                        la_min = d + e * x_max + f * y_min
                        la_max = d + e * x_min + f * y_max
                    else:
                        la_min = d + e * x_max + f * y_max
                        la_max = d + e * x_min + f * y_min

                # lo_min = a + b * x_min + c * y_min
                # la_min = d + e * x_min + f * y_min
                # lo_max = a + b * x_max + c * y_max
                # la_max = d + e * x_max + f * y_max
                # 平面分块区域对应的点云idx
                idx_list = np.where((hight_class == 7) & (xx > lo_min)
                                    & (xx < lo_max) & (yy > la_min)
                                    & (yy < la_max))[0]
                # 将这些点投影到xoz平面
                # 只有这个区域有满足条件的点，才进行投影操作，否则跳过
                if len(idx_list) > 0:
                    ddd = np.concatenate([
                        xx[idx_list][:, np.newaxis], zz[idx_list][:,
                                                                  np.newaxis]
                    ], 1)
                    all_point = np.array(ddd.tolist())
                    X = np.array(all_point)
                    idx_position = self.divide_layer_filter(ddd)
                    hight_class[idx_list[idx_position]] = 0

                    # # 聚类区域最小距离6米，最小数量20个点
                    # clustering = DBSCAN(eps=5, min_samples=15).fit(X)
                    # for idx in range(np.max(clustering.labels_) + 1):
                    #     # 选取顶部区域（当前分类0会分到地面，后面多种环境下，需要通过高程进行判决）
                    #     if idx == 0:
                    #         idx_position = np.where(clustering.labels_ == idx)[0]
                    #         hight_class[idx_list[idx_position]] = 0

    def xoz_filter_modify_accelerate(self, img, a, b, c, d, e, f, xx, yy, zz,
                                     hight_class):
        '''
        李斌留下的注释
        1.对保护区域提取横向和纵向部分，分开处理（防止纵向部分在截取后跨度范围太大）--直方图？按均值以上进行切分？遇到了困难
        2.横向部分,按x方向截取;(这里的x方式不是飞行方向,而是影像的x轴)
        2.1 然后投影到y轴,通过聚类方法将平行保护区分开
        2.2 对分开的区域分别做DBSCAN,把地面区分离开
        3.同理纵向部分

        Args:
            img: 2D保护区域
            hight_class : 3D保护区域
        Returns:

        '''
        # 对保护区域的点云投影到xoz平面，用来筛选线和地面点（因为区域太大高程覆盖广，需要按x轴切分）
        idx_line = np.where(hight_class == 7)[0]
        xx_line = xx[idx_line]
        yy_line = yy[idx_line]

        # 可以按照1500*1500区域进行划分
        part_size = 400  #300#1500#300  # 1500
        for i in tqdm(np.arange(0, img.shape[0], part_size)):
            for j in np.arange(0, img.shape[1], part_size):
                x_min = i
                x_max = i + part_size
                y_min = j
                y_max = j + part_size

                # 将2D坐标转换至点云坐标,latitude and longitude （经纬度）
                # 这里需要判决b,c,e,f的正负值情况
                if b >= 0:
                    if c >= 0:
                        lo_min = a + b * x_min + c * y_min
                        lo_max = a + b * x_max + c * y_max
                    else:
                        lo_min = a + b * x_min + c * y_max
                        lo_max = a + b * x_max + c * y_min
                else:
                    if c >= 0:
                        lo_min = a + b * x_max + c * y_min
                        lo_max = a + b * x_min + c * y_max
                    else:
                        lo_min = a + b * x_max + c * y_max
                        lo_max = a + b * x_min + c * y_min

                if e >= 0:
                    if f >= 0:
                        la_min = d + e * x_min + f * y_min
                        la_max = d + e * x_max + f * y_max
                    else:
                        la_min = d + e * x_min + f * y_max
                        la_max = d + e * x_max + f * y_min
                else:
                    if f >= 0:
                        la_min = d + e * x_max + f * y_min
                        la_max = d + e * x_min + f * y_max
                    else:
                        la_min = d + e * x_max + f * y_max
                        la_max = d + e * x_min + f * y_min

                # 平面分块区域对应的点云idx
                # idx_list = np.where((hight_class == 7) & (xx > lo_min) & (xx < lo_max) & (yy > la_min) & (yy < la_max))[
                #     0]
                idx_list = idx_line[np.where((xx_line > lo_min)
                                             & (xx_line < lo_max)
                                             & (yy_line > la_min)
                                             & (yy_line < la_max))[0]]

                # 将这些点投影到xoz平面
                # 只有这个区域有满足条件的点，才进行投影操作，否则跳过
                if len(idx_list) > 0:
                    ddd = np.concatenate([
                        xx[idx_list][:, np.newaxis], zz[idx_list][:,
                                                                  np.newaxis]
                    ], 1)

                    # all_point = np.array(ddd.tolist())
                    # X = np.array(all_point)
                    # idx_position = self.divide_layer_filter_v3(ddd)
                    # idx_position 非导线点
                    # print(len(ddd))
                    idx_position = self.divide_layer_filter_v5(ddd,margin=2)
                    # idx_position = self.divide_layer_filter_v4(ddd)
                    # idx_position = self.divide_layer_filter(ddd)

                    # r = len(idx_position)/len(ddd)
                    line_indices = [idx for idx in range(len(ddd)) if idx not in idx_position]
                    if len(line_indices)==0:
                        hight_class[idx_list[idx_position]] = 0
                        continue
                    min_line_h = min(ddd[line_indices,1])
                    min_ground_h = min(ddd[:,1])
                    # if min_line_h-min_ground_h>=5:
                    hight_class[idx_list[idx_position]] = 0
                    # else:
                    #     hight_class[idx_list[idx_position]] = 10
                    
                    # save_folder = '/data/zhaoxin_data/debug/pathch_line'
                    # mmcv.mkdir_or_exist(save_folder)
                    # tmp_labels = hight_class[idx_list]
                    # if 7 not in tmp_labels: continue
                    # tmp_pts = np.column_stack([xx[idx_list],yy[idx_list],zz[idx_list],tmp_labels])
                    # np.savetxt(os.path.join(save_folder,f'{i}_{j}.txt'),tmp_pts)


    def save_new_las(self, my_data, my_classification, out_las_file):
        # 1. Create a new header
        header = laspy.LasHeader(point_format=3, version="1.2")
        # header.add_extra_dim(laspy.ExtraBytesParams(name="random", type=np.int32))
        header.add_extra_dim(
            laspy.ExtraBytesParams(name="classification", type=np.int32))
        header.add_extra_dim(laspy.ExtraBytesParams(name="dd", type=np.int32))
        header.offsets = np.min(my_data, axis=0)
        header.scales = np.array([0.1, 0.1, 0.1])

        # 2. Create a Las
        las = laspy.LasData(header)

        las.x = my_data[:, 0]
        las.y = my_data[:, 1]
        las.z = my_data[:, 2]
        # las.random = np.random.randint(-1503, 6546, len(las.points), np.int32)
        # las.intensity = np.random.randint(0, 100, len(las.points), np.int32)
        las.classification = my_classification  #np.random.randint(0, 100, len(las.points), np.int32)
        las.dd = my_classification  #np.random.randint(0, 100, len(las.points), np.int32)

        las.write(out_las_file)  #("/data/libin/part15/new_file3gopro.las")

    def write_json(self, list_var, out_file):
        import os
        f = open(out_file, 'a+')
        for item in list_var:
            f.writelines(item + os.linesep)
            # f.writelines(os.path.splitext(item)[0])

    def save_seg_and_label(self, slice_point, slice_classification,
                           save_xyz_file, save_label_file):
        '''

        Args:
            slice_point: 切片的3D点云xyz坐标
            slice_classification: 切片的label
            save_xyz_file: 保存坐标的文件
            save_label_file: 保存label的文件
        Returns:

        '''
        slice_point_list = []
        slice_label_list = []
        for idx in range(slice_point.shape[0]):
            cur_str = '%.5f %.5f %.5f' % (
                slice_point[idx, 0], slice_point[idx, 1], slice_point[idx, 2])
            cur_label = '%d' % slice_classification[idx]
            slice_point_list.append(cur_str)
            slice_label_list.append(cur_label)
        self.write_json(slice_point_list, save_xyz_file)
        self.write_json(slice_label_list, save_label_file)

    def xoz_slice(self, img, a, b, c, d, e, f, xx, yy, zz, hight_class,
                  classification, cloud_point, title_name):
        '''
        1.对保护区域提取横向和纵向部分，分开处理（防止纵向部分在截取后跨度范围太大）--直方图？按均值以上进行切分？遇到了困难
        2.横向部分，按x方向截取；（这里的x方式不是飞行方向，而是影像的x轴）
        2.1 然后投影到y轴，通过聚类方法将平行保护区分开；
        2.2 对分开的区域分别做DBSCAN，把地面区分离开
        3.同理纵向部分
        hight_class : 保护区域
        Returns:

        '''
        # 对保护区域的点云投影到xoz平面，用来筛选线和地面点（因为区域太大高程覆盖广，需要按x轴切分）
        idx_line = np.where(hight_class == 7)[0]
        xx_line = xx[idx_line]
        yy_line = yy[idx_line]

        # 可以按照1500*1500区域进行划分
        part_size = 300  #1500#300  # 1500
        for i in np.arange(0, img.shape[0], part_size):
            for j in np.arange(0, img.shape[1], part_size):
                x_min = i
                x_max = i + part_size
                y_min = j
                y_max = j + part_size

                # 这里需要判决b,c,e,f的正负值情况
                if b >= 0:
                    if c >= 0:
                        lo_min = a + b * x_min + c * y_min
                        lo_max = a + b * x_max + c * y_max
                    else:
                        lo_min = a + b * x_min + c * y_max
                        lo_max = a + b * x_max + c * y_min
                else:
                    if c >= 0:
                        lo_min = a + b * x_max + c * y_min
                        lo_max = a + b * x_min + c * y_max
                    else:
                        lo_min = a + b * x_max + c * y_max
                        lo_max = a + b * x_min + c * y_min

                if e >= 0:
                    if f >= 0:
                        la_min = d + e * x_min + f * y_min
                        la_max = d + e * x_max + f * y_max
                    else:
                        la_min = d + e * x_min + f * y_max
                        la_max = d + e * x_max + f * y_min
                else:
                    if f >= 0:
                        la_min = d + e * x_max + f * y_min
                        la_max = d + e * x_min + f * y_max
                    else:
                        la_min = d + e * x_max + f * y_max
                        la_max = d + e * x_min + f * y_min

                # 平面分块区域对应的点云idx
                # idx_list = np.where((hight_class == 7) & (xx > lo_min) & (xx < lo_max) & (yy > la_min) & (yy < la_max))[
                #     0]
                idx_list = idx_line[np.where((xx_line > lo_min)
                                             & (xx_line < lo_max)
                                             & (yy_line > la_min)
                                             & (yy_line < la_max))[0]]

                # 将这些点投影到xoz平面
                # 只有这个区域有满足条件的点，才进行投影操作，否则跳过
                if len(idx_list) > 1000:
                    slice_classification = classification[idx_list]
                    if (10 in slice_classification) or (
                            11 in slice_classification) or (
                                12 in slice_classification):
                        slice_point = cloud_point[idx_list]
                        idx_x = i
                        idx_y = j

                        save_xyz_file = "/data/libin/pointnet/songdianline3/%s/points/%s_slice%s_%s.pts" % (
                            title_name, title_name, idx_x, idx_y)
                        root_xyz_dir = os.path.dirname(save_xyz_file)
                        save_label_file = "/data/libin/pointnet/songdianline3/%s/points_label/%s_slice%s_%s.pts" % (
                            title_name, title_name, idx_x, idx_y)
                        root_label_dir = os.path.dirname(save_label_file)
                        save_file = "/data/libin/pointnet/songdianline3/%s/seglas/%s_slice%s_%s.las" % (
                            title_name, title_name, idx_x, idx_y)
                        root_dir = os.path.dirname(save_file)

                        if not os.path.exists(root_dir):
                            os.makedirs(root_dir)
                        if not os.path.exists(root_xyz_dir):
                            os.makedirs(root_xyz_dir)
                        if not os.path.exists(root_label_dir):
                            os.makedirs(root_label_dir)

                        self.save_new_las(slice_point, slice_classification,
                                          save_file)
                        self.save_seg_and_label(slice_point,
                                                slice_classification,
                                                save_xyz_file, save_label_file)

    #@jit(nopython=True)
    def batch_find_patch(self, img, part_size, a, b, c, d, e, f, xx_line,
                         yy_line, idx_line, xx, yy, hight_class):
        _batch_find_patch2(img, part_size, a, b, c, d, e, f, xx_line, yy_line,
                           idx_line, xx, yy, hight_class)

    def xoz_filter_modify_accelerate_v2(self, img, a, b, c, d, e, f, xx, yy,
                                        zz, hight_class):
        '''
        1.对保护区域提取横向和纵向部分，分开处理（防止纵向部分在截取后跨度范围太大）--直方图？按均值以上进行切分？遇到了困难
        2.横向部分，按x方向截取；（这里的x方式不是飞行方向，而是影像的x轴）
        2.1 然后投影到y轴，通过聚类方法将平行保护区分开；
        2.2 对分开的区域分别做DBSCAN，把地面区分离开
        3.同理纵向部分
        hight_class : 保护区域
        Returns:

        '''
        # 对保护区域的点云投影到xoz平面，用来筛选线和地面点（因为区域太大高程覆盖广，需要按x轴切分）
        idx_line = np.where(hight_class == 7)[0]
        xx_line = xx[idx_line]
        yy_line = yy[idx_line]
        # 可以按照1500*1500区域进行划分
        part_size = 300  #1500#300  # 1500
        # pack_idx_list = List()
        # pack_idx_list.append(np.array([0]))
        self.batch_find_patch(img, part_size, a, b, c, d, e, f, xx_line,
                              yy_line, idx_line, xx, yy, hight_class)


# @jit(nopython=True)
def tower_process(xx, yy, zz, a, b, c, d, e, f, height_classes_sort_invert, x1,
                  x2, y1, y2):
    '''
    更新height_classes_sort_invert,将塔内点云高度低于阈值的点置为地面点
    '''
    tower_classes = np.where(height_classes_sort_invert == 6)[0]
    if (len(x1) > 0) and (len(tower_classes) > 0):
        saver_contain = np.zeros([len(x1), 1]).tolist()
        for idx_tower in tower_classes:
            lo = xx[idx_tower]
            la = yy[idx_tower]
            x = int((f * lo - c * la - a * f + c * d) / (b * f - c * e))
            y = int((e * lo - b * la - a * e + b * d) / (c * e - b * f))
            for item in range(len(x1)):
                if (x < x2[item] and x >= x1[item] and y < y2[item]
                        and y >= y1[item]):
                    # 增加一个判决，如果两个区域对应同一个x,y；那么赋值为1的不能被覆盖掉
                    saver_contain[item].append(idx_tower)
                    # 尽早出外层循环
                    # break
        for i_saver in range(len(saver_contain)):
            # 第一个数据始终为0, 计算出塔内所有点高度
            patch_tower = zz[saver_contain[i_saver][1:]]
            i_tower_min = np.min(patch_tower)
            # 将低于高度阈值的点都置为地面点
            ground_idx_list = np.array(
                saver_contain[i_saver][1:])[patch_tower < (i_tower_min + 2.5)]
            height_classes_sort_invert[ground_idx_list] = 0


# 第二版整体的模型（这里tower还只是通过影像分割得到，道路和塔加入第二类优化，只加入了电线区域保护的版本）
def test_v2_findtower2_big_merge_full_v5(las_file, in_file_list, r_model_path,
                                         r_model2_path, out_path, outdir_name):
    
    if not os.path.exists(outdir_name):
        os.makedirs(outdir_name)
    # laspy加载las点云文件
    las_ori = laspy.read(las_file)
    header = laspy.LasHeader(
        point_format=las_ori.header.point_format,
        version=las_ori.header.version)
    header.add_extra_dim(
        laspy.ExtraBytesParams(name="height_classes", type=np.int32))
    output_file = laspy.LasData(header)
    height_classes = np.zeros(np.array(las_ori.z).shape)
    height_classes2 = np.zeros(np.array(las_ori.z).shape)
    # 选择按row还是col排序
    sort_z = np.array(las_ori.z)
    zz = np.concatenate([sort_z[1:], sort_z[-2:-1]])
    # 可以选择找上升沿或者下降沿，或者两个都找
    now1 = datetime.datetime.now()
    ########################################################################
    # 第一部分：点云梯度
    ########################################################################
    hight_neibor_diff_layer(sort_z, height_classes, zz)
    hight_neibor_diff_layer2(sort_z, height_classes2, zz)
    now2 = datetime.datetime.now()
    print('gradient extract time : ', now2 - now1)
    del zz
    height_classes_sort_invert_all = np.zeros(height_classes.shape)
    xx = np.array(las_ori.x)
    yy = np.array(las_ori.y)
    zzz = np.array(las_ori.z)
    del las_ori
    # in_file_list = []
    file_label = 1

    ########################################################################
    # 第二部分：点云映射二维平面
    ########################################################################
    for in_file in in_file_list:
        imgname = os.path.splitext(in_file)[0].split('/')[-1]
        height_classes_sort_invert = copy.deepcopy(height_classes)
        # 释放无用的内存
        filePath = in_file  # '/data/libin/part15/guangwangZ132_o.tif'
        dataset = gdal.Open(filePath)
        # filePathTfw = filePath.replace(
        #     'tif', 'tfw')  # '/data/libin/part16/Z124-1_o.tfw'
        filePathTfw = os.path.splitext(filePath)[0]+'.tfw'
        print(filePathTfw)
        if os.path.exists(filePathTfw):
            file1 = open(filePathTfw)
            lines = file1.readlines()
            geo_information = [float(i) for i in lines]
            a = geo_information[4]
            b = geo_information[0]
            c = geo_information[2]
            d = geo_information[5]
            e = geo_information[1]
            f = geo_information[3]
        else:
            dataset = gdal.Open(filePath)
            geo_information = dataset.GetGeoTransform()
            a = geo_information[0]
            b = geo_information[1]
            c = geo_information[2]
            d = geo_information[3]
            e = geo_information[4]
            f = geo_information[5]

        # 这里只要把维度读取进来就行
        return_array = np.zeros([dataset.RasterYSize, dataset.RasterXSize, 1])
        return_array = return_array.transpose([1, 0, 2])
        idx_list = np.where(height_classes_sort_invert == 1)[0]
        # 选择所有数据idx 点云到平面映射
        Point2plane(xx, yy, zzz, a, b, c, d, e, f, return_array,
                    height_classes_sort_invert, idx_list)
        now3 = datetime.datetime.now()
        print('point2plane time : ', now3 - now2)

        # TODO
        # pts = np.column_stack([xx,yy,zzz,height_classes])
        # np.savetxt('work_dirs/diWuShiBie/test_data/input2/sampled_height_pcd.txt',pts)
        
        # 当前没有高程滤波的方案，可以将return_array最后一个维度变为单维（节省内存占用）
        edges2 = copy.deepcopy(return_array[:, :, 0])
        edges2, thresh2 = cv2.threshold(edges2, 0, 255, cv2.THRESH_BINARY)
        thresh3 = thresh2.transpose([1, 0])

        # thresh3为二值图像，所有具备一定高程差的点都为1
        # tmp_file = os.path.splitext(in_file)[0] + '_thresh3.png'
        tmp_file = os.path.join(outdir_name,imgname+'_thresh3.jpg')
        cv2.imwrite(tmp_file, thresh3)
        # pdb.set_trace()

        ########################################################################
        # 第三部分：影像分割模型
        ########################################################################
        # 如果这个文件存在则直接使用，如果不存在则需要重新模型推理
        # debug_file = '/data/libin/aa.txt'
        # debug_file = os.path.splitext(in_file)[0] + '_mask_solo.png'
        debug_file = os.path.join(outdir_name,imgname+'_mask_solo.png')
        if os.path.exists(debug_file):
            model = Segment2D()
            mask_solo = cv2.imread(debug_file)
            mask_solo = mask_solo[:, :, 0]
            mask_solo = mask_solo[:, :, np.newaxis]

        else:
            # 影像分割模型推理
            print('start seg model infer')
            model = Segment2D()
            mask_solo = model.demo_onnx_infer_large_slide_8class(
                r_model_path, r_model2_path, in_file)
            mask_solo = mask_solo[:, :, np.newaxis]
            cv2.imwrite(debug_file, mask_solo)
        # return
        now4 = datetime.datetime.now()
        print('segment time : ', now4 - now3)
        # return

        segment_res = copy.deepcopy(mask_solo)
        segment_res = segment_res[:, :, :1]

        ########################################################################
        # 第四部分：电线走廊区域保护
        ########################################################################

        # 电线区域保护 out是保护区域的点，protect_all_out是踢除塔后的保护区mask
        
        region_algorithm = RegionProtect()
        '''
        out, protect_all_out, x1_lst, x2_lst, y1_lst, y2_lst = region_algorithm.region_protect_notower(
            thresh3, mask_solo, segment_res)

        # out_img_path = os.path.splitext(in_file)[0] + '_out.png'
        # protect_all_out_path = os.path.splitext(
        #     in_file)[0] + '_protect_all_out.png'
        out_img_path = os.path.join(outdir_name,imgname+'_out.png')
        protect_all_out_path= os.path.join(outdir_name,imgname+'_protect_all_out.png')
        cv2.imwrite(out_img_path, out)
        cv2.imwrite(protect_all_out_path, protect_all_out)
        '''

        x1_lst, x2_lst, y1_lst, y2_lst, x1_n_lst, x2_n_lst, y1_n_lst, y2_n_lst, min_rect_list = region_algorithm.find_rectangular_in_array_merge(
            mask_solo, thresh3, ' ')

        return_array[:, :, :] = 0
        debug_file2 = os.path.splitext(in_file)[0] + '_mask.png'

        ########################################################################
        # 第五部分：点云映射二维平面
        ########################################################################
        idx_list = np.arange(0, zzz.shape[0])
        # 将所有点云映射为高度图
        Point2planeZz(xx, yy, zzz, a, b, c, d, e, f, return_array,
                      height_classes_sort_invert, idx_list)

        return_array = return_array.transpose([1, 0, 2])
        ########################################################################
        # 增加部分：地物dwg输出
        ########################################################################
        cont_class_object_build_v3(
            segment_res,
            return_array,
            a,
            b,
            c,
            d,
            e,
            f,
            outdir=outdir_name,
            file_label=file_label)

        cont_class_object_road_v3(
            segment_res,
            return_array,
            a,
            b,
            c,
            d,
            e,
            f,
            outdir=outdir_name,
            file_label=file_label)
        cont_class_object_water_v3(
            segment_res,
            return_array,
            a,
            b,
            c,
            d,
            e,
            f,
            outdir=outdir_name,
            file_label=file_label)
        for i_object in [6, 2, 5]:
            cont_class_object_tower_tree_plant_v3(
                segment_res,
                return_array,
                a,
                b,
                c,
                d,
                e,
                f,
                i_object,
                outdir=outdir_name,
                file_label=file_label)
        return_array = return_array.transpose([1, 0, 2])
        segment_res = segment_res.transpose([1, 0, 2])
        
        now5 = datetime.datetime.now()
        print('region protect time : ', now5 - now4)
        # return
        file_label += 1
        # continue

        ########################################################################
        # 第六部分：XOZ滤波
        ########################################################################
        '''
        reset_powerline_all = protect_all_out[:, :, np.newaxis]
        reset_powerline_all[reset_powerline_all == 255] = 1
        reset_powerline_all = np.transpose(reset_powerline_all, (1, 0, 2))

        # 对判断为ground的区域复制为影像预测的结果，这里的idx是所有的点
        zero_idx = np.where((height_classes_sort_invert >= 0))[0]
        # height_classes_sort_invert更新保护区域
        # reset_powerline_all: 2D图片保护区; height_classes_sort_invert: 3D 点云保护区
        re_set_zero(xx, yy, np.array(zzz), a, b, c, d, e, f,
                    reset_powerline_all, height_classes_sort_invert, zero_idx)
        now7 = datetime.datetime.now()
        print('set zero time : ', now7 - now5)

        # 改进版本的xoz平面滤波
        # # 更新保护区域，滤除height_classes_sort_invert中地面点
        xoz_filter_model = XozFilter()
        xoz_filter_model.xoz_filter_modify_accelerate(
            reset_powerline_all, a, b, c, d, e, f, xx, yy, zzz,
            height_classes_sort_invert)
        now6 = datetime.datetime.now()
        print('xoz filter time : ', now6 - now5)
        print('%s all time : ' % out_path, now6 - now1)

        # debug 记录xoz滤波得出的导线
        # pdb.set_trace()
        '''

        # 使用新算法获取所有点云中输电线
        from projects.diWuShiBie.scripts.process_data import seg_powerline
        pcd = np.column_stack([xx,yy,zzz]).astype(np.int32)
        
        line_mask = seg_powerline(pcd)
        now6 = datetime.datetime.now()
        print('line seg time: ', now6-now5)
        print(sum(line_mask))
        # pdb.set_trace()
        height_classes_sort_invert = line_mask*7
        


        ########################################################################
        # 第七部分：铁塔区域细节处理
        ########################################################################
        # 把所有未赋值点补齐
        zero_idx = np.where((height_classes_sort_invert == 0))[0]
        re_set_7class(xx, yy, np.array(zzz), a, b, c, d, e, f, segment_res,
                      height_classes_sort_invert, zero_idx)

        # 需要加速
        tower_process(xx, yy, zzz, a, b, c, d, e, f,
                      height_classes_sort_invert, x1_lst, x2_lst, y1_lst,
                      y2_lst)
        #如果梯度很小却被认为是tower，这是不合理的，需要修正
        height_classes_sort_invert[(height_classes2 == 0)
                                   & (height_classes_sort_invert == 6)] = 0

        # return
        # copy_set = (height_classes_sort_invert != 0) & (
        #     height_classes_sort_invert_all != 7)
        # height_classes_sort_invert_all[copy_set] = height_classes_sort_invert[
        #     copy_set]
        height_classes_sort_invert_all = height_classes_sort_invert

        ########################################################################
        # 增加部分：铁塔dwg输出
        ########################################################################

        # return_array = return_array.transpose([1, 0, 2])

        return_array[:, :, :] = 0
        # 更新return_array， 将点云类别转至图像，其中height_classes_sort_invert的值为类别
        Point2plane(xx, yy, zzz, a, b, c, d, e, f, return_array,
                    height_classes_sort_invert, idx_list)
        return_array = return_array.transpose([1, 0, 2])
        # extract_power_line_v5(return_array, return_height_array, outdir=outdir_name)

        extract_power_line_v5(
            return_array,
            height_classes_sort_invert,
            xx,
            yy,
            zzz,
            a,
            b,
            c,
            d,
            e,
            f,
            outdir=outdir_name,
            file_label=file_label)

        file_label += 1

        # del copy_set
        # 释放内存
        del return_array
        del mask_solo
        # del reset_powerline_all, segment_res
        del zero_idx
        del edges2
        del thresh3
        del thresh2
        # del xoz_filter_model
        # del protect_all_out, out, region_algorithm
        del height_classes_sort_invert
        del a, b, c, d, e, f

    ########################################################################
    # 最后：las文件输出
    ########################################################################

    output_file.x = xx
    output_file.y = yy
    output_file.z = zzz
    # output_file.intensity = las_ori.intensity
    # output_file.classification = class_label#las_ori.classification
    output_file.height_classes = height_classes_sort_invert_all
    pred_las_path = os.path.join(outdir_name,'pred_'+os.path.basename(las_file))
    output_file.write(pred_las_path)
    print('pred las save in ',pred_las_path)


def change_file(las_file):
    las_file = '/data/libin/part15/output/full_z203_v8/z124-pred_20220909_v16.las'
    las_ori = laspy.read(las_file)
    header = laspy.LasHeader(
        point_format=las_ori.header.point_format,
        version=las_ori.header.version)
    # header.add_extra_dim(laspy.ExtraBytesParams(name="height_classes", type=np.int32))
    output_file = laspy.LasData(header)
    output_file.x = las_ori.x
    output_file.y = las_ori.y
    output_file.z = las_ori.z
    output_file.classification = las_ori.height_classes
    output_file.write("/data/libin/part15/z124-pred_20221020_v16_dd.las")


def test_dd():
    las_file = '/data/libin/part17/las/Z203-CGCS2000-114-85G.las'
    las_ori = laspy.read(las_file)
    xx = np.array(las_ori.x)
    yy = np.array(las_ori.y)
    zzz = np.array(las_ori.z)

    in_file = '/data/libin/part17/pylon3/tmp/Z203.jpg'
    filePath = in_file
    dataset = gdal.Open(filePath)
    filePathTfw = filePath.replace('jpg',
                                   'tfw')  # '/data/libin/part16/Z124-1_o.tfw'
    print(filePathTfw)
    if os.path.exists(filePathTfw):
        file1 = open(filePathTfw)
        lines = file1.readlines()
        geo_information = [float(i) for i in lines]
        a = geo_information[4]
        b = geo_information[0]
        c = geo_information[2]
        d = geo_information[5]
        e = geo_information[1]
        f = geo_information[3]
    else:
        dataset = gdal.Open(filePath)
        geo_information = dataset.GetGeoTransform()
        a = geo_information[0]
        b = geo_information[1]
        c = geo_information[2]
        d = geo_information[3]
        e = geo_information[4]
        f = geo_information[5]

    # 这里只要把维度读取进来就行
    return_array = np.zeros([dataset.RasterYSize, dataset.RasterXSize, 1])
    return_array = return_array.transpose([1, 0, 2])

    height_classes_sort_invert = np.load(
        '/home/libin/zhaojiyuan/data/height_classes_sort_invert.npy')
    return_array[:, :, :] = 0
    idx_list = np.arange(0, zzz.shape[0])
    Point2plane(xx, yy, zzz, a, b, c, d, e, f, return_array,
                height_classes_sort_invert, idx_list)
    return_array = return_array.transpose([1, 0, 2])
    # extract_power_line_v5(return_array, return_height_array, outdir=outdir_name)
    extract_power_line_v5(
        return_array,
        height_classes_sort_invert,
        xx,
        yy,
        zzz,
        a,
        b,
        c,
        d,
        e,
        f,
        outdir='/data/libin/part15/output/full_z204_v2',
        file_label=1)


def change_file_shudian(las_file):
    las_file = '/home/libin/coding/shudian/merge_line_label.las'
    las_ori = laspy.read(las_file)
    header = laspy.LasHeader(
        point_format=las_ori.header.point_format,
        version=las_ori.header.version)
    # header.add_extra_dim(laspy.ExtraBytesParams(name="height_classes", type=np.int32))
    output_file = laspy.LasData(header)

    min_x = np.min(las_ori.x)
    max_x = np.max(las_ori.x)
    delta_x = (max_x - min_x) / 10

    min_y = np.min(las_ori.y)
    max_y = np.max(las_ori.y)
    delta_y = (max_y - min_y) / 10

    output_file.x = las_ori.x  #[:1000]
    output_file.y = las_ori.y  #[:1000]
    output_file.z = las_ori.z  #[:1000]

    idx = np.where((las_ori.x > min_x) & (las_ori.x < (min_x + delta_x))
                   & (las_ori.y > min_y) & (las_ori.y < (min_y + delta_y)))
    las_ori.label[idx] = 3

    output_file.label = las_ori.label  #[:1000]
    output_file.write("/home/libin/coding/shudian/merge_line_label2.las")


def change_file_shudian2(las_file):
    las_ground = '/home/libin/coding/shudian/86728005043634400_20220902092952_1_255_label.las'
    las_line = '/home/libin/coding/shudian/merge_label2.las'

    ground_las = laspy.read(las_ground)
    line_las = laspy.read(las_line)
    header = laspy.LasHeader(
        point_format=line_las.header.point_format,
        version=line_las.header.version)
    output_file = laspy.LasData(header)

    idx_line = np.where(line_las.label == 1)
    idx_ground = np.where(ground_las.label == 0)

    output_file.x = np.concatenate(
        [ground_las.x[idx_ground], line_las.x[idx_line]])
    output_file.y = np.concatenate([
        ground_las.y[idx_ground], line_las.y[idx_line]
    ])  #ground_las.y[idx_ground] + line_las.y[idx_line]
    output_file.z = np.concatenate([
        ground_las.z[idx_ground], line_las.z[idx_line]
    ])  #ground_las.z[idx_ground] + line_las.z[idx_line]
    output_file.label = np.concatenate([
        ground_las.label[idx_ground], line_las.label[idx_line]
    ])  #ground_las.label[idx_ground] + line_las.label[idx_line]

    # # las_file = '/home/libin/coding/shudian/merge_line_label.las'
    # # las_ori = laspy.read(las_file)
    # header = laspy.LasHeader(point_format=las_ori.header.point_format, version=las_ori.header.version)
    # # header.add_extra_dim(laspy.ExtraBytesParams(name="height_classes", type=np.int32))
    # output_file = laspy.LasData(header)
    #
    # min_x = np.min(las_ori.x)
    # max_x = np.max(las_ori.x)
    # delta_x = (max_x-min_x)/10
    #
    #
    # min_y = np.min(las_ori.y)
    # max_y = np.max(las_ori.y)
    # delta_y = (max_y - min_y) / 10
    #
    #
    # output_file.x = las_ori.x#[:1000]
    # output_file.y = las_ori.y#[:1000]
    # output_file.z = las_ori.z#[:1000]
    #
    # idx = np.where((las_ori.x>min_x) & (las_ori.x<(min_x+delta_x)) & (las_ori.y>min_y) & (las_ori.y<(min_y+delta_y)))
    # las_ori.label[idx] = 3
    #
    #
    # output_file.label = las_ori.label#[:1000]
    output_file.write("/home/libin/coding/shudian/merge_line_label6.las")


def change_file_shudian3(las_file):
    las_ground = '/home/libin/coding/shudian/86728005043634400_20220902132952_1_255_label_3class.las'  #86728005043634400_20220902092952_1_255_label.las'
    las_line = '/home/libin/coding/shudian/merge_label2.las'

    ground_las = laspy.read(las_ground)
    line_las = laspy.read(las_line)
    header = laspy.LasHeader(
        point_format=line_las.header.point_format,
        version=line_las.header.version)
    output_file = laspy.LasData(header)

    idx_line = np.where(line_las.label == 1)
    idx_ground = np.where(ground_las.label == 0)

    output_file.x = np.concatenate(
        [ground_las.x[idx_ground], line_las.x[idx_line]])
    output_file.y = np.concatenate([
        ground_las.y[idx_ground], line_las.y[idx_line]
    ])  #ground_las.y[idx_ground] + line_las.y[idx_line]
    output_file.z = np.concatenate([
        ground_las.z[idx_ground], line_las.z[idx_line]
    ])  #ground_las.z[idx_ground] + line_las.z[idx_line]
    output_file.label = np.concatenate([
        ground_las.label[idx_ground], line_las.label[idx_line]
    ])  #ground_las.label[idx_ground] + line_las.label[idx_line]

    # # las_file = '/home/libin/coding/shudian/merge_line_label.las'
    # # las_ori = laspy.read(las_file)
    # header = laspy.LasHeader(point_format=las_ori.header.point_format, version=las_ori.header.version)
    # # header.add_extra_dim(laspy.ExtraBytesParams(name="height_classes", type=np.int32))
    # output_file = laspy.LasData(header)
    #
    # min_x = np.min(las_ori.x)
    # max_x = np.max(las_ori.x)
    # delta_x = (max_x-min_x)/10
    #
    #
    # min_y = np.min(las_ori.y)
    # max_y = np.max(las_ori.y)
    # delta_y = (max_y - min_y) / 10
    #
    #
    # output_file.x = las_ori.x#[:1000]
    # output_file.y = las_ori.y#[:1000]
    # output_file.z = las_ori.z#[:1000]
    #
    # idx = np.where((las_ori.x>min_x) & (las_ori.x<(min_x+delta_x)) & (las_ori.y>min_y) & (las_ori.y<(min_y+delta_y)))
    # las_ori.label[idx] = 3
    #
    #
    # output_file.label = las_ori.label#[:1000]
    output_file.write("/home/libin/coding/shudian/merge_line_label7.las")


def batch_inference():
    # root_dir = '/home/zhaoxin/datasets/project_aerial_images/project_guangDongDianLiYuan/test_data/input2'
    # root_dir = '/home/zhaoxin/datasets/project_aerial_images/project_guangDongDianLiYuan/part17/pylon'

    tfw_list = ['/home/zhaoxin/datasets/project_aerial_images/project_guangDongDianLiYuan/test_data/img/105_01.tfw']
    # tfw_list = [ii for ii in os.listdir(root_dir) if ((ii.split('.')[-1] == 'tfw') and ('Z124-6' in ii))]
    single_file = False

    if single_file:
        for item in tfw_list:
            tif_file = os.path.join(root_dir, item).replace('tfw', 'jpg')
            las_file = os.path.join('/data/libin/part17/las/',
                                    item[:4].upper() + '-CGCS2000-114-85G.las')
            onnx_file = '/home/libin/coding/mmsegment/demo/work_dirs_v9/psphrnet_8class_640x640_noignore_lr001_yescityscapesresume_2gpu_tr_val_nopackwayfinetune_v17/tmp_v17_argmax2.onnx'
            out_file = os.path.join(
                '/data/libin/part17/total_protect_region_thresh12',
                item.replace('tfw', 'png'))
            test_v2_findtower2_big_merge_full_v4(las_file, tif_file, onnx_file,
                                                 out_file)
            if not os.path.exists(out_file):
                try:
                    test_v2_findtower2_big_merge_full_v4(
                        las_file, tif_file, onnx_file, out_file)
                except:
                    print('bad input')
            else:
                print('file exist')
    else:
        tif_file_list = ['/home/zhaoxin/datasets/project_aerial_images/project_guangDongDianLiYuan/test_data/img/105_03.tif']
        las_file = '/home/zhaoxin/datasets/project_aerial_images/project_guangDongDianLiYuan/test_data/las/105_03.las'
        # dwg输出目录
        outdir_name = 'work_dirs/diWuShiBie/test_data/new/105_03'

        # 7分类模型onnx文件
        onnx_file = 'projects/diWuShiBie/tmp_v17_argmax2.onnx'
        # building, road模型onnx文件
        onnx2_file = 'projects/diWuShiBie/tmp_task1_v01.onnx'
        
        
        mmcv.mkdir_or_exist(outdir_name)
        out_file = os.path.join(outdir_name,os.path.basename(tfw_list[0]).replace('tfw', 'png'))
        test_v2_findtower2_big_merge_full_v5(las_file, tif_file_list,
                                             onnx_file, onnx2_file, out_file,
                                             outdir_name)


def show_seg_mask(seg=None,
                  img=None,
                  opacity=0.5,
                  palette=[[53, 119, 181], [255, 0, 0], [0, 255, 0],
                           [160, 32, 240], [69, 0, 255], [255, 127, 36],
                           [255, 255, 0], [255, 0, 255]]):
    color_seg = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)
    for label, color in enumerate(palette):
        color_seg[seg == label, :] = color
    # convert to BGR
    color_seg = color_seg[..., ::-1]

    img = img * (1 - opacity) + color_seg * opacity
    img = img.astype(np.uint8)
    return img

def infer_img_vis():
    def get_val_imgs(img_root, val_file):
        f = open(val_file, 'r')
        lines = [
            os.path.join(img_root,
                        line.strip().split(' ')[0]) for line in f.readlines()
        ]
        f.close()
        return lines

    # img_path = 'projects/diWuShiBie/data/imgs/8-4-2_B1.jpg'
    # 7分类模型onnx文件
    onnx_file = 'projects/diWuShiBie/tmp_v17_argmax2.onnx'
    # building, road模型onnx文件
    onnx2_file = 'projects/diWuShiBie/tmp_task1_v01.onnx'
    img_folder = '/data/zhaoxin_data/dataset/aerial_images/project_guangDongDianLiYuan/segmentation/7classes/patches'
    save_folder = 'projects/diWuShiBie/results/seg_results/model_libin/patches_val'

    img_paths = get_val_imgs(
        img_folder,
        '/data/zhaoxin_data/dataset/aerial_images/project_guangDongDianLiYuan/segmentation/7classes/patches/val.txt'
    )
    model = Segment2D()
    model7 = ONNXModel(onnx_file)
    model2 = ONNXModel(onnx2_file)
    for img_path in img_paths:
        print(img_path)
        mask_solo = model.demo_onnx_infer_large_slide_8class(
            model7, model2, img_path, wPostProcess=False)
        img = cv2.imread(img_path)
        res = show_seg_mask(mask_solo, img)
        save_path = os.path.join(save_folder, os.path.basename(img_path))
        cv2.imwrite(save_path, res)



def test_xoz_filter():
    a, b, c, d, e, f = read_tfw('/home/zhaoxin/datasets/project_aerial_images/project_guangDongDianLiYuan/test_data/img/105_02.tfw')
    protect_all_out = cv2.imread('/home/zhaoxin/workspace/mmsegmentation/work_dirs/diWuShiBie/test_data/105_02/105_02_protect_all_out.png')
    las_ori = laspy.read('/home/zhaoxin/datasets/project_aerial_images/project_guangDongDianLiYuan/test_data/las/105_02_sampled.las')
    xx = np.array(las_ori.x)
    yy = np.array(las_ori.y)
    zzz = np.array(las_ori.z)
    # pdb.set_trace()
    reset_powerline_all = protect_all_out[:, :, 0:1]
    reset_powerline_all[reset_powerline_all == 255] = 1
    reset_powerline_all = np.transpose(reset_powerline_all, (1, 0, 2))
    height_classes_sort_invert = np.zeros(zzz.shape)
    # 对判断为ground的区域复制为影像预测的结果，这里的idx是所有的点
    zero_idx = np.where((height_classes_sort_invert >= 0))[0]
    # height_classes_sort_invert更新保护区域
    # reset_powerline_all: 2D图片保护区; height_classes_sort_invert: 3D 点云保护区
    re_set_zero(xx, yy, np.array(zzz), a, b, c, d, e, f,
                reset_powerline_all, height_classes_sort_invert, zero_idx)
    print('reset done')

    # 改进版本的xoz平面滤波
    # # 更新保护区域，滤除height_classes_sort_invert中地面点
    xoz_filter_model = XozFilter()
    xoz_filter_model.xoz_filter_modify_accelerate(
        reset_powerline_all, a, b, c, d, e, f, xx, yy, zzz,
        height_classes_sort_invert)
    # print('filter done')
    pts = np.column_stack([xx,yy,zzz,height_classes_sort_invert])
    np.savetxt('/data/zhaoxin_data/debug/02_line.txt',pts)

if __name__ == '__main__':
    batch_inference()
    # infer_img_vis()

    # test_xoz_filter()