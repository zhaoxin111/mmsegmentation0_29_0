import copy
import cv2
from numba import jit
import numpy as np
import os


def simplify_contour3(contours, coff=0.003):
    '''

    Args:
        contours:
        coff: 默认参数适用于建筑物这类物体，道路这种长度较长的物体需要将系数设置的更小

    Returns:

    '''
    new2 = []
    for cont in contours:
        epsilon = coff * cv2.arcLength(cont, True)
        box = cv2.approxPolyDP(cont, epsilon, True)
        new2.append(box)
    return new2


def write_object_json2(coordinate_array,
                       object_name,
                       out_geojson='/data/libin/part15/jj10.geojson',
                       Not_line=True):
    object_dict = {}
    object_dict["type"] = "FeatureCollection"
    object_dict["features"] = []

    # multipolygon 存储为三层括号
    # 存储方式需要按照逆时针方向
    coordinate_list = []
    for idx_coordinate in coordinate_array:
        tmp_coor = idx_coordinate[:, 0, :].tolist()
        if Not_line:
            tmp_coor.append(tmp_coor[0])
        coordinate_list.append(tmp_coor)

    # LineString 存储为单个括号
    cont = 0
    for idx_coordinate in coordinate_list:
        inner_dict = {}
        inner_dict["type"] = "Feature"
        inner_dict["name"] = object_name.upper() + str(cont)
        inner_dict["geometry"] = {
            "type": "LineString",
            "coordinates": idx_coordinate
        }
        object_dict["features"].append(inner_dict)
        cont += 1
    f2 = open(out_geojson, 'w', encoding='UTF-8')
    f2.write(str(object_dict).replace('\'', '\"'))
    f2.close()


def write_json(list_var, out_file):
    import os
    f = open(out_file, 'a+')
    for item in list_var:
        f.writelines(item + os.linesep)


@jit(nopython=True)
def copy_acc2(return_array, x_back, y_back, ave_back, cont_back):
    '''
    累积区域内高度
    '''
    for i_back in range(len(x_back)):
        if return_array[y_back[i_back], x_back[i_back], 0] > 0:
            ave_back += return_array[y_back[i_back], x_back[i_back], 0]
            cont_back += 1
    return ave_back, cont_back


@jit(nopython=True)
def copy_acc2_back(return_array, x_back, y_back, ave_back, cont_back):
    '''
    计算当前建筑的地面高度
    Args:
        return_array: 高度图
        x_back: 分割模型预测出的背景点x索引
    Returns:
        ave_back: 当前建筑的地面高度,若没找到则返回0
        cont_back: 若找到地面高度则返回1,否则0
    '''
    ave_back = 1000
    for i_back in range(len(x_back)):
        if return_array[y_back[i_back], x_back[i_back], 0] != 0:
            # ave_back += return_array[y_back[i_back], x_back[i_back], 0]
            # cont_back += 1
            # 找最低地面点
            if ave_back > return_array[y_back[i_back], x_back[i_back], 0]:
                ave_back = return_array[y_back[i_back], x_back[i_back], 0]
                cont_back = 1
    if ave_back == 1000:
        ave_back = 0
    return ave_back, cont_back


# building
def cont_class_object(
        img,
        img_ori,
        imgg,
        return_array,
        a,
        b,
        c,
        d,
        e,
        f,
        build_list,
        dwg_file='/data/libin/part17/total_protect_region_thresh12/z203-d.dwg',
        object_name='TPFW'):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 1)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # img3[(img_ori == 255).repeat(3, axis=-1)] = 0
    # img3[(img_ori == 0).repeat(3, axis=-1)] = 0

    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)

    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    # new1 = simplify_contour2(contours)
    new1 = simplify_contour3(contours)
    thresh2 = thresh2[:, :, np.newaxis].repeat(3, axis=-1)
    cont_num = 1
    new2 = []
    for points in new1:  #contours:
        tmp_img = np.zeros(img3.shape, np.uint8)
        # points = shape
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

            # cv2.fillPoly(tmp_img, [box_array], (255, 255, 255))

            y_back, x_back = np.where((img[y:y + h, x:x + w, 0] == 0))
            y_building, x_building = np.where((img[y:y + h, x:x + w, 0] == 1))

            # # 这里只是back和building合，后面可以road和building合
            ave_back = 0
            cont_back = 0
            # ave_back, cont_back = copy_acc2(return_array[y:y + h, x:x + w, :], x_back, y_back, ave_back, cont_back)
            ave_back, cont_back = copy_acc2_back(
                return_array[y:y + h, x:x + w, :], x_back, y_back, ave_back,
                cont_back)
            if cont_back > 0:
                ave_back /= cont_back

            ave_building = 0
            cont_building = 0
            # print('1')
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
            # print('2')

            # cv2.fillPoly(imgg, [points_array], (0, 0, 0))
            if (ave_building == 0) and (ave_back == 0):
                # cv2.fillPoly(imgg, [points_array], (0, 255, 255))
                # cv2.fillPoly(imgg, [points_array], (0, 255, 0))
                new2.append(points)

            if np.abs(ave_building - ave_back) > 1:
                # cv2.fillPoly(imgg, [box_array], (0, 255, 0))
                # cv2.fillPoly(imgg, [points_array], (0, 255, 0))
                new2.append(points)
            # 对小杂点滤除
        if (region_sqare < 800) and (region_length < 800):
            # cv2.fillPoly(imgg, [points_array], (0, 0, 0))
            new2 = new2[:-1]
        for ii in range(len(box)):
            lo = a + b * box[ii][0] + c * box[ii][1]
            la = d + e * box[ii][0] + f * box[ii][1]

            # build_item = object_name+str(cont_num).rjust(3, '0')+'-'+str(ii+1)+'-'+'3'+' '+str(lo)+' '+str(la)+' '+str(5)
            # build_list.append(build_item)

            build_item = object_name + str(cont_num).rjust(
                3,
                '0') + '-' + str(ii + 1) + '-' + str(height_build) + ' ' + str(
                    lo) + ' ' + str(la) + ' ' + str(ave_building)
            build_list.append(build_item)

        cont_num += 1
    write_object_json2(new2, 'JZ', '/data/libin/part15/JZ.geojson')
    # write_json(build_list, dwg_file)


def cont_class_object_road(
        img,
        img_ori,
        imgg,
        return_array,
        a,
        b,
        c,
        d,
        e,
        f,
        build_list,
        dwg_file='/data/libin/part17/total_protect_region_thresh12/z203-d.dwg',
        object_name='TPFW'):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 4)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # img3[(img_ori == 255).repeat(3, axis=-1)] = 0
    # img3[(img_ori == 0).repeat(3, axis=-1)] = 0

    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)

    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.0005)
    thresh2 = thresh2[:, :, np.newaxis].repeat(3, axis=-1)
    cont_num = 1
    for points in new1:  #contours:
        # print(len(contours[cont_num-1]), len(new1[cont_num-1]))
        tmp_img = np.zeros(img3.shape, np.uint8)
        # points = shape
        points_array = np.array(points, dtype=np.int32)
        # https://blog.csdn.net/weixin_43525427/article/details/105317567

        region_length = cv2.arcLength(points, False)
        region_sqare = cv2.contourArea(points)
        rect = cv2.minAreaRect(points)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        box_sqare = cv2.contourArea(box)

        # cv2.fillPoly(imgg, [points_array], (255, 255, 0))

        # build_item = object_name + str(cont_num).rjust(3, '0') + '-' + str(ii + 1) + '-' + str(
        #     height_build) + ' ' + str(
        #     lo) + ' ' + str(la) + ' ' + str(ave_building)
        # build_list.append(build_item)
        # cv2.drawContours(imgg, [points_array], -1, (255, 255, 0), 15)

        cont_num += 1
    write_object_json2(new1, 'DLU', "/data/libin/part15/DLU.geojson")
    # write_json(build_list, dwg_file)


def cont_class_object_water(
        img,
        img_ori,
        imgg,
        return_array,
        a,
        b,
        c,
        d,
        e,
        f,
        build_list,
        dwg_file='/data/libin/part17/total_protect_region_thresh12/z203-d.dwg',
        object_name='TPFW'):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 3)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # img3[(img_ori == 255).repeat(3, axis=-1)] = 0
    # img3[(img_ori == 0).repeat(3, axis=-1)] = 0

    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)

    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.008)
    # thresh2 = thresh2[:, :, np.newaxis].repeat(3, axis=-1)
    # cont_num = 1
    # for points in new1:#contours:
    #     # print(len(contours[cont_num-1]), len(new1[cont_num-1]))
    #     tmp_img = np.zeros(img3.shape, np.uint8)
    #     # points = shape
    #     points_array = np.array(points, dtype=np.int32)
    #     # https://blog.csdn.net/weixin_43525427/article/details/105317567
    #
    #     region_length = cv2.arcLength(points, False)
    #     region_sqare = cv2.contourArea(points)
    #     rect = cv2.minAreaRect(points)
    #     box = cv2.boxPoints(rect)
    #     box = np.int0(box)
    #     box_sqare = cv2.contourArea(box)
    #     # cv2.fillPoly(imgg, [points_array], (255, 255, 0))
    #     # cv2.drawContours(imgg, [points_array], -1, (255, 255, 0), 15)
    #     cont_num += 1

    write_object_json2(new1, 'HE', "/data/libin/part15/HE.geojson")
    # write_json(build_list, dwg_file)


def cont_class_object_tower_tree_plant(
        img,
        img_ori,
        imgg,
        return_array,
        a,
        b,
        c,
        d,
        e,
        f,
        build_list,
        dwg_file='/data/libin/part17/total_protect_region_thresh12/z203-d.dwg',
        object_name='TPFW',
        object_type=6):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == object_type)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # img3[(img_ori == 255).repeat(3, axis=-1)] = 0
    # img3[(img_ori == 0).repeat(3, axis=-1)] = 0

    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)

    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.008)
    # thresh2 = thresh2[:, :, np.newaxis].repeat(3, axis=-1)
    # cont_num = 1
    # for points in new1:#contours:
    #     # print(len(contours[cont_num-1]), len(new1[cont_num-1]))
    #     tmp_img = np.zeros(img3.shape, np.uint8)
    #     # points = shape
    #     points_array = np.array(points, dtype=np.int32)
    #     # https://blog.csdn.net/weixin_43525427/article/details/105317567
    #
    #     region_length = cv2.arcLength(points, False)
    #     region_sqare = cv2.contourArea(points)
    #     rect = cv2.minAreaRect(points)
    #     box = cv2.boxPoints(rect)
    #     box = np.int0(box)
    #     box_sqare = cv2.contourArea(box)
    #
    #     # cv2.fillPoly(imgg, [points_array], (255, 255, 0))
    #
    #     # build_item = object_name + str(cont_num).rjust(3, '0') + '-' + str(ii + 1) + '-' + str(
    #     #     height_build) + ' ' + str(
    #     #     lo) + ' ' + str(la) + ' ' + str(ave_building)
    #     # build_list.append(build_item)
    #     cv2.drawContours(imgg, [points_array], -1, (255, 255, 0), 15)
    #     cont_num += 1

    if object_type == 6:
        write_object_json2(new1, 'TIETA', "/data/libin/part15/TIETA.geojson")
    elif object_type == 2:
        write_object_json2(new1, 'SHU', "/data/libin/part15/SHU.geojson")
    elif object_type == 5:
        write_object_json2(new1, 'ZB', "/data/libin/part15/ZB.geojson")
    else:
        pass
    # write_json(build_list, dwg_file)


# building
# def cont_class_object_build_v2(img, return_array, a, b, c, d, e, f, build_list, dwg_file = '/data/libin/part17/total_protect_region_thresh12/z203-d.dwg', object_name = 'TPFW'):
def cont_class_object_build_v2(img,
                               return_array,
                               outdir='/data/libin/part15/output/full'):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 1)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # img3[(img_ori == 255).repeat(3, axis=-1)] = 0
    # img3[(img_ori == 0).repeat(3, axis=-1)] = 0
    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)

    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    # new1 = simplify_contour2(contours)
    new1 = simplify_contour3(contours)
    thresh2 = thresh2[:, :, np.newaxis].repeat(3, axis=-1)
    cont_num = 1
    new2 = []
    for points in new1:  #contours:
        tmp_img = np.zeros(img3.shape, np.uint8)
        # points = shape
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
            # cv2.fillPoly(tmp_img, [box_array], (255, 255, 255))
            y_back, x_back = np.where((img[y:y + h, x:x + w, 0] == 0))
            y_building, x_building = np.where((img[y:y + h, x:x + w, 0] == 1))

            # # 这里只是back和building合，后面可以road和building合
            ave_back = 0
            cont_back = 0
            # ave_back, cont_back = copy_acc2(return_array[y:y + h, x:x + w, :], x_back, y_back, ave_back, cont_back)
            ave_back, cont_back = copy_acc2_back(
                return_array[y:y + h, x:x + w, :], x_back, y_back, ave_back,
                cont_back)
            if cont_back > 0:
                ave_back /= cont_back

            ave_building = 0
            cont_building = 0
            # print('1')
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
            # print('2')

            # cv2.fillPoly(imgg, [points_array], (0, 0, 0))
            if (ave_building == 0) and (ave_back == 0):
                # cv2.fillPoly(imgg, [points_array], (0, 255, 255))
                # cv2.fillPoly(imgg, [points_array], (0, 255, 0))
                new2.append(points)

            if np.abs(ave_building - ave_back) > 1:
                # cv2.fillPoly(imgg, [box_array], (0, 255, 0))
                # cv2.fillPoly(imgg, [points_array], (0, 255, 0))
                new2.append(points)
            # 对小杂点滤除
            if (region_sqare < 1000) and (region_length < 1000):
                # cv2.fillPoly(imgg, [points_array], (0, 0, 0))
                new2 = new2[:-1]
            # for ii in range(len(box)):
            #     lo = a + b * box[ii][0] + c * box[ii][1]
            #     la = d + e * box[ii][0] + f * box[ii][1]
            #     build_item = object_name + str(cont_num).rjust(3, '0') + '-' + str(ii + 1) + '-' + str(
            #         height_build) + ' ' + str(
            #         lo) + ' ' + str(la) + ' ' + str(ave_building)
            #     build_list.append(build_item)
        cont_num += 1

    write_object_json2(new2, 'JZ', os.path.join(outdir, 'JZ.geojson'))
    # write_json(build_list, dwg_file)


def cont_class_object_build_v3(img,
                               return_array,
                               a,
                               b,
                               c,
                               d,
                               e,
                               f,
                               object_name='TPFW',
                               outdir='/data/libin/part15/output/full',
                               file_label=1):
    '''
    将建筑信息输出geojson与txt文件 用于构建DWG文件
    Args:
        img: 7分类分割结果
        return_array: 高度图
        object_name: 含义未知,但都用的默认值
        outdir: 输出文件路径
        file_label: 输出文件索引
    '''
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 1)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # img3[(img_ori == 255).repeat(3, axis=-1)] = 0
    # img3[(img_ori == 0).repeat(3, axis=-1)] = 0
    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)

    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    # new1 = simplify_contour2(contours)
    new1 = simplify_contour3(contours)
    thresh2 = thresh2[:, :, np.newaxis].repeat(3, axis=-1)
    cont_num = 1
    new2 = []
    build_list = []
    for points in new1:  #contours:
        tmp_img = np.zeros(img3.shape, np.uint8)
        # points = shape
        points_array = np.array(points, dtype=np.int32)
        # https://blog.csdn.net/weixin_43525427/article/details/105317567

        region_length = cv2.arcLength(points, False)
        region_sqare = cv2.contourArea(points)
        rect = cv2.minAreaRect(points)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        box_sqare = cv2.contourArea(box)

        x, y, w, h = cv2.boundingRect(points)  # 计算点集最外面的矩形边界
        # 因为这里面包含了，图像本身那个最大的框，所以用了if，来剔除那个图像本身的值
        if x != 0 or y != 0 or w != thresh2.shape[1] or h != thresh2.shape[0]:
            # box_array = np.array([[x,y],[x+w,y],[x+w,y+w],[x+w,y]])
            box_array = np.array([[x, y], [x + w, y], [x + w, y + h],
                                  [x, y + h]])
            # cv2.fillPoly(tmp_img, [box_array], (255, 255, 255))
            y_back, x_back = np.where((img[y:y + h, x:x + w, 0] == 0))
            y_building, x_building = np.where((img[y:y + h, x:x + w, 0] == 1))

            # # 这里只是back和building合，后面可以road和building合
            ave_back = 0
            cont_back = 0
            # 计算当前建筑的地面高度
            ave_back, cont_back = copy_acc2_back(
                return_array[y:y + h, x:x + w, :], x_back, y_back, ave_back,
                cont_back)
            if cont_back > 0:
                ave_back /= cont_back

            ave_building = 0
            cont_building = 0

            # 统计区域内高度和,以平均高度作为当前建筑所处海拔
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
            # print('2')

            # before_len = len(new2)
            new2_flag = 0
            new2.append(points)
            # # cv2.fillPoly(imgg, [points_array], (0, 0, 0))
            # if (ave_building == 0) and (ave_back == 0):
            #     # cv2.fillPoly(imgg, [points_array], (0, 255, 255))
            #     # cv2.fillPoly(imgg, [points_array], (0, 255, 0))
            #     new2.append(points)
            #     new2_flag = 1
            #
            # if np.abs(ave_building - ave_back) > 1:
            #     # cv2.fillPoly(imgg, [box_array], (0, 255, 0))
            #     # cv2.fillPoly(imgg, [points_array], (0, 255, 0))
            #     new2.append(points)
            #     new2_flag = 1
            # # 对小杂点滤除
            # if (region_sqare < 1000) and (region_length < 1000):
            #     # cv2.fillPoly(imgg, [points_array], (0, 0, 0))
            #     new2 = new2[:-1]
            #     new2_flag = 0
            # if (len(new2) == 118):
            #     print('aa')

            # after_len = len(new2)

            # if new2_flag==1:#after_len>before_len:
            #     print(len(new2))
            #     print(cont_num)
            #     if (len(new2)!= cont_num):
            #         print('debug')

            # 将表示建筑的点记录下来
            box = points[:, 0, :]
            for ii in range(len(box)):
                # 转换为图像坐标
                lo = a + b * box[ii][0] + c * box[ii][1]
                la = d + e * box[ii][0] + f * box[ii][1]
                # 记录建筑高度，海拔，经纬度信息
                build_item = object_name + str(cont_num).rjust(
                    3, '0') + '-' + str(ii + 1) + '-' + str(
                        height_build) + ' ' + str(lo) + ' ' + str(
                            la) + ' ' + str(ave_building)
                build_list.append(build_item)
            cont_num += 1

    new2_lola = copy.deepcopy(new2)
    for i_len in range(len(new2_lola)):
        # new2_lola[i_len].dtype = np.float32
        new2_lola[i_len] = new2_lola[i_len].astype(np.float32)
        #  转换为图像坐标
        new2_lola[i_len][:, :,
                         0] = a + b * new2[i_len][:, :,
                                                  0] + c * new2[i_len][:, :, 1]
        new2_lola[i_len][:, :,
                         1] = d + e * new2[i_len][:, :,
                                                  0] + f * new2[i_len][:, :, 1]

    # JZ: 建筑
    write_object_json2(new2, 'JZ',
                       os.path.join(outdir, 'JZ%s.geojson' % str(file_label)))
    # 如果按这种方式呈现需要加入z坐标信息（另外路宽等其他信息如何加入需要另外讨论）
    write_object_json2(
        new2_lola, 'JZ',
        os.path.join(outdir, 'JZLOLA%s.geojson' % str(file_label)))
    write_json(build_list, os.path.join(outdir, 'JZ%s.txt' % str(file_label)))
    # print('debug')


def cont_class_object_road_v2(img, outdir='/data/libin/part15/output/full'):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 4)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)
    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.0005)

    write_object_json2(new1, 'DLU', os.path.join(outdir, "DLU.geojson"))


def cont_class_object_road_v3_build(img,
                                    return_array,
                                    a,
                                    b,
                                    c,
                                    d,
                                    e,
                                    f,
                                    outdir='/data/libin/part15/output/full',
                                    file_label=1):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 2)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)
    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.0005)
    road_list = []
    object_name = "DLU"
    cont_num = 1
    for i_new in new1:
        # h, w, c = src.shape
        # 手工绘制ROI区域
        mask = np.zeros(return_array.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [i_new], (255))
        result = return_array[mask == 255]

        result_valid = result[result > 0]
        if len(result_valid) > 0:
            z_tower = np.max(result_valid)
            height_tower = z_tower - np.min(result_valid)
        else:
            height_tower = 0
            z_tower = 0
        height_tower = int(np.ceil(height_tower))

        for ii in range(len(i_new)):
            lo = a + b * i_new[ii][0][0] + c * i_new[ii][0][1]
            la = d + e * i_new[ii][0][0] + f * i_new[ii][0][1]
            # build_item = object_name+str(cont_num).rjust(3, '0')+'-'+str(ii+1)+'-'+'3'+' '+str(lo)+' '+str(la)+' '+str(5)
            # build_list.append(build_item)
            # name001-1-15
            # 名字 编号-点号-塔高 x y z
            build_item = object_name + str(cont_num).rjust(
                3,
                '0') + '-' + str(ii + 1) + '-' + str(height_tower) + ' ' + str(
                    lo) + ' ' + str(la) + ' ' + str(z_tower)
            road_list.append(build_item)
        cont_num += 1

    new2_lola = copy.deepcopy(new1)
    for i_len in range(len(new2_lola)):
        # new2_lola[i_len].dtype = np.float32
        new2_lola[i_len] = new2_lola[i_len].astype(np.float32)
        new2_lola[i_len][:, :,
                         0] = a + b * new1[i_len][:, :,
                                                  0] + c * new1[i_len][:, :, 1]
        new2_lola[i_len][:, :,
                         1] = d + e * new1[i_len][:, :,
                                                  0] + f * new1[i_len][:, :, 1]

    write_object_json2(
        new2_lola, 'DLU',
        os.path.join(outdir, 'DLULOLA%s.geojson' % str(file_label)))

    write_object_json2(new1, 'DLU',
                       os.path.join(outdir, "DLU%s.geojson" % str(file_label)))
    write_json(road_list, os.path.join(outdir, 'DLU%s.txt' % str(file_label)))


def cont_class_object_road_v3(img,
                              return_array,
                              a,
                              b,
                              c,
                              d,
                              e,
                              f,
                              outdir='/data/libin/part15/output/full',
                              file_label=1):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 4)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)
    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.0005)
    road_list = []
    object_name = "DLU"
    cont_num = 1
    for i_new in new1:
        # h, w, c = src.shape
        # 手工绘制ROI区域
        mask = np.zeros(return_array.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [i_new], (255))
        result = return_array[mask == 255]

        result_valid = result[result > 0]
        if len(result_valid) > 0:
            z_tower = np.max(result_valid)
            height_tower = z_tower - np.min(result_valid)
        else:
            height_tower = 0
            z_tower = 0
        height_tower = int(np.ceil(height_tower))

        for ii in range(len(i_new)):
            lo = a + b * i_new[ii][0][0] + c * i_new[ii][0][1]
            la = d + e * i_new[ii][0][0] + f * i_new[ii][0][1]
            # build_item = object_name+str(cont_num).rjust(3, '0')+'-'+str(ii+1)+'-'+'3'+' '+str(lo)+' '+str(la)+' '+str(5)
            # build_list.append(build_item)
            # name001-1-15
            # 名字 编号-点号-海拔 x y z
            build_item = object_name + str(cont_num).rjust(
                3,
                '0') + '-' + str(ii + 1) + '-' + str(height_tower) + ' ' + str(
                    lo) + ' ' + str(la) + ' ' + str(z_tower)
            road_list.append(build_item)
        cont_num += 1

    new2_lola = copy.deepcopy(new1)
    for i_len in range(len(new2_lola)):
        # new2_lola[i_len].dtype = np.float32
        new2_lola[i_len] = new2_lola[i_len].astype(np.float32)
        new2_lola[i_len][:, :,
                         0] = a + b * new1[i_len][:, :,
                                                  0] + c * new1[i_len][:, :, 1]
        new2_lola[i_len][:, :,
                         1] = d + e * new1[i_len][:, :,
                                                  0] + f * new1[i_len][:, :, 1]

    write_object_json2(
        new2_lola, 'DLU',
        os.path.join(outdir, 'DLULOLA%s.geojson' % str(file_label)))

    write_object_json2(new1, 'DLU',
                       os.path.join(outdir, "DLU%s.geojson" % str(file_label)))
    write_json(road_list, os.path.join(outdir, 'DLU%s.txt' % str(file_label)))


def cont_class_object_water_v2(img, outdir='/data/libin/part15/output/full'):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 3)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)
    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.008)
    write_object_json2(new1, 'HE', os.path.join(outdir, "HE.geojson"))


def cont_class_object_water_v3(img,
                               return_array,
                               a,
                               b,
                               c,
                               d,
                               e,
                               f,
                               outdir='/data/libin/part15/output/full',
                               file_label=1):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == 3)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 将边界区域去除，防止findcontour时将连通区域赋值
    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    # cv2.imwrite('/data/libin/part20/tmp2/tmp/z202-1-test-building-open.png', thresh2)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)
    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.008)
    # 河流部分如果simplify会导致缺失的面积较大，因此暂时去掉，后面也可以通过调整阈值开启
    # new1 = contours

    water_list = []
    object_name = "HE"
    cont_num = 1
    for i_new in new1:
        # h, w, c = src.shape
        # 手工绘制ROI区域
        mask = np.zeros(return_array.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [i_new], (255))
        result = return_array[mask == 255]

        result_valid = result[result > 0]
        if len(result_valid) > 0:
            z_tower = np.max(result_valid)
            height_tower = z_tower - np.min(result_valid)
        else:
            height_tower = 0
            z_tower = 0
        height_tower = int(np.ceil(height_tower))

        for ii in range(len(i_new)):
            lo = a + b * i_new[ii][0][0] + c * i_new[ii][0][1]
            la = d + e * i_new[ii][0][0] + f * i_new[ii][0][1]
            # build_item = object_name+str(cont_num).rjust(3, '0')+'-'+str(ii+1)+'-'+'3'+' '+str(lo)+' '+str(la)+' '+str(5)
            # build_list.append(build_item)
            # name001-1-15
            # 名字 编号-点号-海拔 x y z
            build_item = object_name + str(cont_num).rjust(
                3,
                '0') + '-' + str(ii + 1) + '-' + str(height_tower) + ' ' + str(
                    lo) + ' ' + str(la) + ' ' + str(z_tower)
            water_list.append(build_item)
        cont_num += 1

    new2_lola = copy.deepcopy(new1)
    for i_len in range(len(new2_lola)):
        # new2_lola[i_len].dtype = np.float32
        new2_lola[i_len] = new2_lola[i_len].astype(np.float32)
        new2_lola[i_len][:, :,
                         0] = a + b * new1[i_len][:, :,
                                                  0] + c * new1[i_len][:, :, 1]
        new2_lola[i_len][:, :,
                         1] = d + e * new1[i_len][:, :,
                                                  0] + f * new1[i_len][:, :, 1]

    write_object_json2(
        new2_lola, 'HE',
        os.path.join(outdir, 'HELOLA%s.geojson' % str(file_label)))

    write_object_json2(new1, 'HE',
                       os.path.join(outdir, "HE%s.geojson" % str(file_label)))
    write_json(water_list, os.path.join(outdir, 'HE%s.txt' % str(file_label)))


def cont_class_object_tower_tree_plant_v2(
        img, object_type=6, outdir='/data/libin/part15/output/full'):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == object_type)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)
    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.008)
    if object_type == 6:
        # 铁塔
        write_object_json2(new1, 'TIETA', os.path.join(outdir,
                                                       "TIETA.geojson"))
    elif object_type == 2:
        # 树
        write_object_json2(new1, 'SHU', os.path.join(outdir, "SHU.geojson"))
    elif object_type == 5:
        # 植被
        write_object_json2(new1, 'ZB', os.path.join(outdir, "ZB.geojson"))
    else:
        pass


def cont_class_object_tower_tree_plant_v3(
        img,
        return_array,
        a,
        b,
        c,
        d,
        e,
        f,
        object_type=6,
        outdir='/data/libin/part15/output/full',
        file_label=1):
    img3 = copy.deepcopy(img)
    # 需要根据输入图像边界区域进行去除
    # 这一步将道路和background合并
    img3[(img3 == object_type)] = 255  # | (img3 == 0)
    img3[img3 != 255] = 0
    # 这里先腐蚀、膨胀（去除孤立很小的杂点，减少findcontour计算复杂度）
    # 主要去除了边界线，内部区域基本保持不变
    kernel = np.ones((5, 5), np.uint8)
    thresh2 = cv2.morphologyEx(img3[:, :, :1], cv2.MORPH_OPEN, kernel)
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)
    # contour循环的过程对这片区域重新赋值，然后可以计算road在这片区域中占比
    contours, hierarchy = cv2.findContours(thresh2, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    new1 = simplify_contour3(contours, 0.008)
    if object_type == 6:
        tower_list = []
        object_name = "TIETA"
        cont_num = 1
        for i_new in new1:
            # h, w, c = src.shape
            # 手工绘制ROI区域
            mask = np.zeros(return_array.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [i_new], (255))
            result = return_array[mask == 255]

            result_valid = result[result > 0]
            if len(result_valid) > 0:
                z_tower = np.max(result_valid)
                height_tower = z_tower - np.min(result_valid)
            else:
                height_tower = 0
                z_tower = 0
            height_tower = int(np.ceil(height_tower))

            for ii in range(len(i_new)):
                lo = a + b * i_new[ii][0][0] + c * i_new[ii][0][1]
                la = d + e * i_new[ii][0][0] + f * i_new[ii][0][1]
                # build_item = object_name+str(cont_num).rjust(3, '0')+'-'+str(ii+1)+'-'+'3'+' '+str(lo)+' '+str(la)+' '+str(5)
                # build_list.append(build_item)
                # name001-1-15
                # 名字 编号-点号-塔高 x y z
                build_item = object_name + str(cont_num).rjust(
                    3, '0') + '-' + str(ii + 1) + '-' + str(
                        height_tower) + ' ' + str(lo) + ' ' + str(
                            la) + ' ' + str(z_tower)
                tower_list.append(build_item)
            cont_num += 1

        new2_lola = copy.deepcopy(new1)
        for i_len in range(len(new2_lola)):
            # new2_lola[i_len].dtype = np.float32
            new2_lola[i_len] = new2_lola[i_len].astype(np.float32)
            new2_lola[i_len][:, :, 0] = a + b * new1[
                i_len][:, :, 0] + c * new1[i_len][:, :, 1]
            new2_lola[i_len][:, :, 1] = d + e * new1[
                i_len][:, :, 0] + f * new1[i_len][:, :, 1]

        write_object_json2(
            new2_lola, 'TIETA',
            os.path.join(outdir, 'TIETALOLA%s.geojson' % str(file_label)))

        write_object_json2(
            new1, 'TIETA',
            os.path.join(outdir, "TIETA%s.geojson" % str(file_label)))
        write_json(tower_list,
                   os.path.join(outdir, 'TIETA%s.txt' % str(file_label)))
    elif object_type == 2:
        shu_list = []
        object_name = "SHU"
        cont_num = 1
        for i_new in new1:
            # h, w, c = src.shape
            # 手工绘制ROI区域
            mask = np.zeros(return_array.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [i_new], (255))
            result = return_array[mask == 255]

            result_valid = result[result > 0]
            if len(result_valid) > 0:
                z_tower = np.max(result_valid)
                height_tower = z_tower - np.min(result_valid)
            else:
                height_tower = 0
                z_tower = 0
            height_tower = int(np.ceil(height_tower))

            for ii in range(len(i_new)):
                lo = a + b * i_new[ii][0][0] + c * i_new[ii][0][1]
                la = d + e * i_new[ii][0][0] + f * i_new[ii][0][1]
                # build_item = object_name+str(cont_num).rjust(3, '0')+'-'+str(ii+1)+'-'+'3'+' '+str(lo)+' '+str(la)+' '+str(5)
                # build_list.append(build_item)
                # name001-1-15
                # 名字 编号-点号-塔高 x y z
                build_item = object_name + str(cont_num).rjust(
                    3, '0') + '-' + str(ii + 1) + '-' + str(
                        height_tower) + ' ' + str(lo) + ' ' + str(
                            la) + ' ' + str(z_tower)
                shu_list.append(build_item)
            cont_num += 1

        new2_lola = copy.deepcopy(new1)
        for i_len in range(len(new2_lola)):
            # new2_lola[i_len].dtype = np.float32
            new2_lola[i_len] = new2_lola[i_len].astype(np.float32)
            new2_lola[i_len][:, :, 0] = a + b * new1[
                i_len][:, :, 0] + c * new1[i_len][:, :, 1]
            new2_lola[i_len][:, :, 1] = d + e * new1[
                i_len][:, :, 0] + f * new1[i_len][:, :, 1]

        write_object_json2(
            new2_lola, 'SHU',
            os.path.join(outdir, 'SHULOLA%s.geojson' % str(file_label)))

        write_object_json2(
            new1, 'SHU', os.path.join(outdir,
                                      "SHU%s.geojson" % str(file_label)))
        write_json(shu_list, os.path.join(outdir,
                                          'SHU%s.txt' % str(file_label)))
    elif object_type == 5:
        zb_list = []
        object_name = "ZB"
        cont_num = 1
        for i_new in new1:
            # h, w, c = src.shape
            # 手工绘制ROI区域
            mask = np.zeros(return_array.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [i_new], (255))
            result = return_array[mask == 255]

            result_valid = result[result > 0]
            if len(result_valid) > 0:
                z_tower = np.max(result_valid)
                height_tower = z_tower - np.min(result_valid)
            else:
                height_tower = 0
                z_tower = 0
            height_tower = int(np.ceil(height_tower))

            for ii in range(len(i_new)):
                lo = a + b * i_new[ii][0][0] + c * i_new[ii][0][1]
                la = d + e * i_new[ii][0][0] + f * i_new[ii][0][1]
                # build_item = object_name+str(cont_num).rjust(3, '0')+'-'+str(ii+1)+'-'+'3'+' '+str(lo)+' '+str(la)+' '+str(5)
                # build_list.append(build_item)
                # name001-1-15
                # 名字 编号-点号-塔高 x y z
                build_item = object_name + str(cont_num).rjust(
                    3, '0') + '-' + str(ii + 1) + '-' + str(
                        height_tower) + ' ' + str(lo) + ' ' + str(
                            la) + ' ' + str(z_tower)
                zb_list.append(build_item)
            cont_num += 1

        new2_lola = copy.deepcopy(new1)
        for i_len in range(len(new2_lola)):
            # new2_lola[i_len].dtype = np.float32
            new2_lola[i_len] = new2_lola[i_len].astype(np.float32)
            new2_lola[i_len][:, :, 0] = a + b * new1[
                i_len][:, :, 0] + c * new1[i_len][:, :, 1]
            new2_lola[i_len][:, :, 1] = d + e * new1[
                i_len][:, :, 0] + f * new1[i_len][:, :, 1]

        write_object_json2(
            new2_lola, 'ZB',
            os.path.join(outdir, 'ZBLOLA%s.geojson' % str(file_label)))

        write_object_json2(
            new1, 'ZB', os.path.join(outdir, "ZB%s.geojson" % str(file_label)))
        write_json(zb_list, os.path.join(outdir, 'ZB%s.txt' % str(file_label)))
    else:
        pass


def extract_power_line(return_array, outdir='/data/libin/part15/output/full'):

    # return_array = return_array.transpose([1, 0, 2])
    return_array[return_array == 7] = 255
    return_array[return_array != 255] = 0

    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(return_array, cv2.MORPH_CLOSE, kernel)
    # return_array = thresh2
    # cv2.imwrite('/data/libin/part15/ngv3.png', return_array)
    # return_array = return_array[:, :, np.newaxis]
    # return_array = return_array.astype(np.uint8)
    # return_array = cv2.Canny(return_array, 0, 250, (3, 3))
    # cv2.imwrite('/data/libin/part15/ngv5.png', return_array)
    # print('aa')
    # print(return_array.shape)
    # return_array = return_array[:, :, np.newaxis]

    # img_array = return_array.repeat(3, -1)
    # img_array = img_array.astype(np.uint8)

    contours, hierarchy = cv2.findContours(
        np.uint8(thresh2), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    real_line_contours = []
    generate_line_contours = []
    for item in contours:
        if len(item) > 4:
            region_length = cv2.arcLength(item, False)
            region_sqare = cv2.contourArea(item)
            if region_length > 300 and region_sqare > 200:
                # real_line_contours.append(item)
                # cv2.drawContours(img_array, [item], 0, (0, 0, 255), 2)

                coff = 0.0007
                epsilon = coff * cv2.arcLength(item, True)
                box = cv2.approxPolyDP(item, epsilon, True)
                real_line_contours.append(box)

                rect = cv2.minAreaRect(box)
                box_min = cv2.boxPoints(rect)
                box_min = box_min[:, np.newaxis, :]
                box_min = np.int0(box_min)

                A = box_min[0, 0, :]
                B = box_min[1, 0, :]
                C = box_min[2, 0, :]
                D = box_min[3, 0, :]
                dis_AB = np.sqrt((B[1] - A[1])**2 + (B[0] - A[0])**2)
                dis_BC = np.sqrt((B[1] - C[1])**2 + (B[0] - C[0])**2)
                point_l1_list = []
                point_l2_list = []
                Divid = 10
                if dis_AB > dis_BC:
                    #最长的边是AB, DC
                    # 对每段线段10等分
                    point_l1_list.append([A[0], A[1]])
                    point_l2_list.append([D[0], D[1]])
                    for i_point in range(1, 10):
                        y_ep = np.int0(A[1] + (B[1] - A[1]) * i_point / Divid)
                        x_ep = np.int0(A[0] + (B[0] - A[0]) * i_point / Divid)
                        point_l1_list.append([x_ep, y_ep])

                        y_ep2 = np.int0(D[1] + (C[1] - D[1]) * i_point / Divid)
                        x_ep2 = np.int0(D[0] + (C[0] - D[0]) * i_point / Divid)
                        point_l2_list.append([x_ep2, y_ep2])
                    point_l1_list.append([B[0], B[1]])
                    point_l2_list.append([C[0], C[1]])

                else:
                    # 最长的边是BC, AD
                    point_l1_list.append([B[0], B[1]])
                    point_l2_list.append([A[0], A[1]])
                    for i_point in range(1, 10):
                        y_ep = np.int0(B[1] + (C[1] - B[1]) * i_point / Divid)
                        x_ep = np.int0(B[0] + (C[0] - B[0]) * i_point / Divid)
                        point_l1_list.append([x_ep, y_ep])

                        y_ep2 = np.int0(A[1] + (D[1] - A[1]) * i_point / Divid)
                        x_ep2 = np.int0(A[0] + (D[0] - A[0]) * i_point / Divid)
                        point_l2_list.append([x_ep2, y_ep2])
                    point_l1_list.append([C[0], C[1]])
                    point_l2_list.append([D[0], D[1]])
                # for ii in range(len(point_l1_list)):
                #     cv2.circle(img_array, (point_l1_list[ii][0], point_l1_list[ii][1]), 8, (255, 0, 255), 4)
                #     cv2.circle(img_array, (point_l2_list[ii][0], point_l2_list[ii][1]), 8, (255, 0, 255), 4)
                generate_line_contours.append(
                    np.array(point_l1_list)[:, np.newaxis, :])
                generate_line_contours.append(
                    np.array(point_l2_list)[:, np.newaxis, :])
                # cv2.drawContours(img_array, [box_min], 0, (0, 0, 255), 2)
                # cv2.drawContours(img_array, [box], 0, (0, 255, 255), 2)
    write_object_json2(
        generate_line_contours,
        'DLX',
        os.path.join(outdir, "DLX.geojson"),
        Not_line=False)
    # cv2.imwrite('/data/libin/part15/ngv11.png', img_array)


def extract_power_line_v3(return_array,
                          return_height_array,
                          height_vector,
                          xx,
                          yy,
                          zz,
                          a,
                          b,
                          c,
                          d,
                          e,
                          f,
                          outdir='/data/libin/part15/output/full'):

    # return_array = return_array.transpose([1, 0, 2])
    return_array[return_array == 7] = 255
    return_array[return_array != 255] = 0

    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(return_array, cv2.MORPH_CLOSE, kernel)
    # return_array = thresh2
    # cv2.imwrite('/data/libin/part15/ngv3.png', return_array)
    # return_array = return_array[:, :, np.newaxis]
    # return_array = return_array.astype(np.uint8)
    # return_array = cv2.Canny(return_array, 0, 250, (3, 3))
    # cv2.imwrite('/data/libin/part15/ngv5.png', return_array)
    # print('aa')
    # print(return_array.shape)
    # return_array = return_array[:, :, np.newaxis]

    # img_array = return_array.repeat(3, -1)
    # img_array = img_array.astype(np.uint8)

    contours, hierarchy = cv2.findContours(
        np.uint8(thresh2), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    real_line_contours = []
    generate_line_contours = []
    roi_contours = []
    for item in contours:
        if len(item) > 4:
            region_length = cv2.arcLength(item, False)
            region_sqare = cv2.contourArea(item)
            if region_length > 300 and region_sqare > 200:
                # real_line_contours.append(item)
                # cv2.drawContours(img_array, [item], 0, (0, 0, 255), 2)

                coff = 0.0007
                epsilon = coff * cv2.arcLength(item, True)
                box = cv2.approxPolyDP(item, epsilon, True)
                real_line_contours.append(box)

                rect = cv2.minAreaRect(box)
                box_min = cv2.boxPoints(rect)
                box_min = box_min[:, np.newaxis, :]
                box_min = np.int0(box_min)

                A = box_min[0, 0, :]
                B = box_min[1, 0, :]
                C = box_min[2, 0, :]
                D = box_min[3, 0, :]
                dis_AB = np.sqrt((B[1] - A[1])**2 + (B[0] - A[0])**2)
                dis_BC = np.sqrt((B[1] - C[1])**2 + (B[0] - C[0])**2)
                point_l1_list = []
                point_l2_list = []
                Divid = 10
                if dis_AB > dis_BC:
                    #最长的边是AB, DC
                    # 对每段线段10等分
                    point_l1_list.append([A[0], A[1]])
                    point_l2_list.append([D[0], D[1]])
                    for i_point in range(1, 10):
                        y_ep = np.int0(A[1] + (B[1] - A[1]) * i_point / Divid)
                        x_ep = np.int0(A[0] + (B[0] - A[0]) * i_point / Divid)
                        point_l1_list.append([x_ep, y_ep])

                        y_ep2 = np.int0(D[1] + (C[1] - D[1]) * i_point / Divid)
                        x_ep2 = np.int0(D[0] + (C[0] - D[0]) * i_point / Divid)
                        point_l2_list.append([x_ep2, y_ep2])
                    point_l1_list.append([B[0], B[1]])
                    point_l2_list.append([C[0], C[1]])

                    #
                    # [A, [x_ep, y_ep], [x_ep2, y_ep2], D]

                else:
                    # 最长的边是BC, AD
                    point_l1_list.append([B[0], B[1]])
                    point_l2_list.append([A[0], A[1]])
                    for i_point in range(1, 10):
                        y_ep = np.int0(B[1] + (C[1] - B[1]) * i_point / Divid)
                        x_ep = np.int0(B[0] + (C[0] - B[0]) * i_point / Divid)
                        point_l1_list.append([x_ep, y_ep])

                        y_ep2 = np.int0(A[1] + (D[1] - A[1]) * i_point / Divid)
                        x_ep2 = np.int0(A[0] + (D[0] - A[0]) * i_point / Divid)
                        point_l2_list.append([x_ep2, y_ep2])
                    point_l1_list.append([C[0], C[1]])
                    point_l2_list.append([D[0], D[1]])

                    # [A, B, [x_ep, y_ep], [x_ep2, y_ep2]]

                height_list = []
                # 需要将数组映射回点云空间，找所有对应的高度，可以使用外接矩形，在取点的时候只选择标签为7的点
                # 不能用外接矩形，两条近的线会被矩形框 框在一起
                # height_vector 已经是7的数据了
                for i_vector in height_vector:
                    lo = xx[i_vector]
                    la = yy[i_vector]
                    x = int(
                        (f * lo - c * la - a * f + c * d) / (b * f - c * e))
                    y = int(
                        (e * lo - b * la - a * e + b * d) / (c * e - b * f))
                    height_list.append([x, y])

                # for ii in range(len(point_l1_list)):
                #     cv2.circle(img_array, (point_l1_list[ii][0], point_l1_list[ii][1]), 8, (255, 0, 255), 4)
                #     cv2.circle(img_array, (point_l2_list[ii][0], point_l2_list[ii][1]), 8, (255, 0, 255), 4)
                generate_line_contours.append(
                    np.array(point_l1_list)[:, np.newaxis, :])
                generate_line_contours.append(
                    np.array(point_l2_list)[:, np.newaxis, :])
                # cv2.drawContours(img_array, [box_min], 0, (0, 0, 255), 2)
                # cv2.drawContours(img_array, [box], 0, (0, 255, 255), 2)
    write_object_json2(
        generate_line_contours,
        'DLX',
        os.path.join(outdir, "DLX.geojson"),
        Not_line=False)


def extract_power_line_v4(return_array,
                          return_height_array,
                          height_vector,
                          xx,
                          yy,
                          zz,
                          a,
                          b,
                          c,
                          d,
                          e,
                          f,
                          outdir='/data/libin/part15/output/full'):
    # return_array = return_array.transpose([1, 0, 2])
    return_array[return_array == 7] = 255
    return_array[return_array != 255] = 0

    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(return_array, cv2.MORPH_CLOSE, kernel)

    contours, hierarchy = cv2.findContours(
        np.uint8(thresh2), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    real_line_contours = []
    generate_line_contours = []
    roi_contours = []
    for item in contours:
        if len(item) > 4:
            region_length = cv2.arcLength(item, False)
            region_sqare = cv2.contourArea(item)
            if region_length > 300 and region_sqare > 200:
                # real_line_contours.append(item)
                # cv2.drawContours(img_array, [item], 0, (0, 0, 255), 2)

                coff = 0.0007
                epsilon = coff * cv2.arcLength(item, True)
                box = cv2.approxPolyDP(item, epsilon, True)
                real_line_contours.append(box)

                rect = cv2.minAreaRect(box)
                box_min = cv2.boxPoints(rect)
                box_min = box_min[:, np.newaxis, :]
                box_min = np.int0(box_min)

                A = box_min[0, 0, :]
                B = box_min[1, 0, :]
                C = box_min[2, 0, :]
                D = box_min[3, 0, :]
                dis_AB = np.sqrt((B[1] - A[1])**2 + (B[0] - A[0])**2)
                dis_BC = np.sqrt((B[1] - C[1])**2 + (B[0] - C[0])**2)
                point_l1_list = []
                point_l2_list = []
                point_center_list = []
                Divid = 10
                if dis_AB > dis_BC:
                    # 最长的边是AB, DC
                    # 对每段线段10等分
                    point_l1_list.append([A[0], A[1]])
                    point_l2_list.append([D[0], D[1]])
                    point_center_list.append([(A[0] + D[0]) // 2,
                                              (A[1] + D[1]) // 2])

                    for i_point in range(1, 10):
                        y_ep = np.int0(A[1] + (B[1] - A[1]) * i_point / Divid)
                        x_ep = np.int0(A[0] + (B[0] - A[0]) * i_point / Divid)
                        point_l1_list.append([x_ep, y_ep])

                        y_ep2 = np.int0(D[1] + (C[1] - D[1]) * i_point / Divid)
                        x_ep2 = np.int0(D[0] + (C[0] - D[0]) * i_point / Divid)
                        point_l2_list.append([x_ep2, y_ep2])
                        point_center_list.append([(x_ep + x_ep2) // 2,
                                                  (y_ep + y_ep2) // 2])

                    point_l1_list.append([B[0], B[1]])
                    point_l2_list.append([C[0], C[1]])
                    point_center_list.append([(B[0] + C[0]) // 2,
                                              (B[1] + C[1]) // 2])

                else:
                    # 最长的边是BC, AD
                    point_l1_list.append([B[0], B[1]])
                    point_l2_list.append([A[0], A[1]])

                    point_center_list.append([(B[0] + A[0]) // 2,
                                              (B[1] + A[1]) // 2])
                    for i_point in range(1, 10):
                        y_ep = np.int0(B[1] + (C[1] - B[1]) * i_point / Divid)
                        x_ep = np.int0(B[0] + (C[0] - B[0]) * i_point / Divid)
                        point_l1_list.append([x_ep, y_ep])

                        y_ep2 = np.int0(A[1] + (D[1] - A[1]) * i_point / Divid)
                        x_ep2 = np.int0(A[0] + (D[0] - A[0]) * i_point / Divid)
                        point_l2_list.append([x_ep2, y_ep2])

                        point_center_list.append([(x_ep + x_ep2) // 2,
                                                  (y_ep + y_ep2) // 2])

                    point_l1_list.append([C[0], C[1]])
                    point_l2_list.append([D[0], D[1]])
                    point_center_list.append([(C[0] + D[0]) // 2,
                                              (C[1] + D[1]) // 2])

                height_list = []
                # 需要将数组映射回点云空间，找所有对应的高度，可以使用外接矩形，在取点的时候只选择标签为7的点
                # 不能用外接矩形，两条近的线会被矩形框 框在一起
                # height_vector 已经是7的数据了
                for i_vector in height_vector:
                    lo = xx[i_vector]
                    la = yy[i_vector]
                    x = int(
                        (f * lo - c * la - a * f + c * d) / (b * f - c * e))
                    y = int(
                        (e * lo - b * la - a * e + b * d) / (c * e - b * f))
                    height_list.append([x, y])

                # for ii in range(len(point_l1_list)):
                #     cv2.circle(img_array, (point_l1_list[ii][0], point_l1_list[ii][1]), 8, (255, 0, 255), 4)
                #     cv2.circle(img_array, (point_l2_list[ii][0], point_l2_list[ii][1]), 8, (255, 0, 255), 4)
                generate_line_contours.append(
                    np.array(point_l1_list)[:, np.newaxis, :])
                generate_line_contours.append(
                    np.array(point_l2_list)[:, np.newaxis, :])
                # cv2.drawContours(img_array, [box_min], 0, (0, 0, 255), 2)
                # cv2.drawContours(img_array, [box], 0, (0, 255, 255), 2)
    write_object_json2(
        generate_line_contours,
        'DLX',
        os.path.join(outdir, "DLX.geojson"),
        Not_line=False)


def extract_power_line_v5(return_array,
                          height_class,
                          xx,
                          yy,
                          zzz,
                          a,
                          b,
                          c,
                          d,
                          e,
                          f,
                          outdir,
                          file_label=1):
    '''
    提取电力线骨干
    1. 找出所有线
    2. 找出线的最小外接矩形然后计算出骨干线

    return_array: 2D分割结果图
    height_class: 点云类别
    '''
    # print('7 size:', np.sum(return_array == 7))
    return_array[return_array == 7] = 255
    return_array[return_array != 255] = 0
    kernel = np.ones((9, 9), np.uint8)
    thresh2 = cv2.morphologyEx(return_array, cv2.MORPH_CLOSE, kernel)

    contours, hierarchy = cv2.findContours(
        np.uint8(thresh2), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    print('the length of contours', len(contours))
    real_line_contours = []
    generate_line_contours = []
    generate_line_center_contours = []
    object_name = 'DLX'  # 电力线
    cont_num = 1
    line_list = []
    for item in contours:
        if len(item) > 4:
            region_length = cv2.arcLength(item, False)  # 计算轮廓周长
            region_sqare = cv2.contourArea(item)  # 计算轮廓面积
            # 这个参数不同的las文件应该不太一样，需要调整
            if region_length > 300 and region_sqare > 200:
                coff = 0.0007
                epsilon = coff * cv2.arcLength(item, True)
                # cv.approxPolyDP() 的参数1是源图像的某个轮廓；参数2(epsilon)是一个距离值，表示多边形的轮廓接近实际轮廓的程度，值越小，越精确；参数3表示是否闭合
                box = cv2.approxPolyDP(item, epsilon, True)
                real_line_contours.append(box)

                rect = cv2.minAreaRect(box)
                # 找出矩形框四个角点, 顺序应该是右下→左下→左上→右上(但可能不是，但应该是顺时针或逆时针按来的)
                box_min = cv2.boxPoints(rect)
                box_min = box_min[:, np.newaxis, :]
                box_min = np.int0(box_min)

                A = box_min[0, 0, :]
                B = box_min[1, 0, :]
                C = box_min[2, 0, :]
                D = box_min[3, 0, :]
                dis_AB = np.sqrt((B[1] - A[1])**2 + (B[0] - A[0])**2)
                dis_BC = np.sqrt((B[1] - C[1])**2 + (B[0] - C[0])**2)
                point_l1_list = []  # 记录长边1上的点
                point_l2_list = []  # 记录长边2上的点
                point_center_list = []  # 记录长边方向中心点
                point_center_hight_list = []
                Divid = 10
                if dis_AB > dis_BC:
                    # 最长的边是AB, DC
                    # 对每段线段10等分
                    point_l1_list.append([A[0], A[1]])
                    point_l2_list.append([D[0], D[1]])
                    point_center_list.append([(A[0] + D[0]) // 2,
                                              (A[1] + D[1]) // 2])
                    for i_point in range(1, 10):
                        y_ep = np.int0(A[1] + (B[1] - A[1]) * i_point / Divid)
                        x_ep = np.int0(A[0] + (B[0] - A[0]) * i_point / Divid)
                        point_l1_list.append([x_ep, y_ep])

                        y_ep2 = np.int0(D[1] + (C[1] - D[1]) * i_point / Divid)
                        x_ep2 = np.int0(D[0] + (C[0] - D[0]) * i_point / Divid)
                        point_l2_list.append([x_ep2, y_ep2])
                        point_center_list.append([(x_ep + x_ep2) // 2,
                                                  (y_ep + y_ep2) // 2])

                    point_l1_list.append([B[0], B[1]])
                    point_l2_list.append([C[0], C[1]])
                    point_center_list.append([(B[0] + C[0]) // 2,
                                              (B[1] + C[1]) // 2])
                else:
                    # 最长的边是BC, AD
                    point_l1_list.append([B[0], B[1]])
                    point_l2_list.append([A[0], A[1]])
                    point_center_list.append([(B[0] + A[0]) // 2,
                                              (B[1] + A[1]) // 2])
                    for i_point in range(1, 10):
                        y_ep = np.int0(B[1] + (C[1] - B[1]) * i_point / Divid)
                        x_ep = np.int0(B[0] + (C[0] - B[0]) * i_point / Divid)
                        point_l1_list.append([x_ep, y_ep])
                        y_ep2 = np.int0(A[1] + (D[1] - A[1]) * i_point / Divid)
                        x_ep2 = np.int0(A[0] + (D[0] - A[0]) * i_point / Divid)
                        point_l2_list.append([x_ep2, y_ep2])
                        point_center_list.append([(x_ep + x_ep2) // 2,
                                                  (y_ep + y_ep2) // 2])

                    point_l1_list.append([C[0], C[1]])
                    point_l2_list.append([D[0], D[1]])
                    point_center_list.append([(C[0] + D[0]) // 2,
                                              (C[1] + D[1]) // 2])

                for ii in range(len(point_l1_list)):
                    # cv2.circle(img_array, (point_l1_list[ii][0], point_l1_list[ii][1]), 8, (255, 0, 255), 4)
                    # cv2.circle(img_array, (point_l2_list[ii][0], point_l2_list[ii][1]), 8, (255, 0, 255), 4)
                    # cv2.circle(img_array, (point_center_list[ii][0], point_center_list[ii][1]), 30, (255, 0, 255), 4)
                    idx_line = np.where(height_class == 7)[0]
                    xx_line = xx[idx_line]
                    yy_line = yy[idx_line]
                    x_min = point_center_list[ii][0] - 30
                    x_max = point_center_list[ii][0] + 30
                    y_min = point_center_list[ii][1] - 30
                    y_max = point_center_list[ii][1] + 30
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

                    idx_list = idx_line[np.where((xx_line > lo_min)
                                                 & (xx_line < lo_max)
                                                 & (yy_line > la_min)
                                                 & (yy_line < la_max))[0]]
                    # 防止出现?
                    if len(idx_list) > 0:
                        z_max_idx = np.argmax(zzz[idx_list])
                        point_center_hight_list.append([
                            xx[idx_list][z_max_idx], yy[idx_list][z_max_idx],
                            np.max(zzz[idx_list])
                        ])

                        line_item = object_name + str(cont_num).rjust(
                            3, '0') + '-' + str(ii + 1) + ' ' + str(
                                point_center_hight_list[-1][0]) + ' ' + str(
                                    point_center_hight_list[-1][1]
                                ) + ' ' + str(point_center_hight_list[-1][2])
                        line_list.append(line_item)
                cont_num += 1

                # generate_line_contours.append(np.array(point_l1_list)[:, np.newaxis, :])
                # generate_line_contours.append(np.array(point_l2_list)[:, np.newaxis, :])
                generate_line_contours.append(
                    np.array(point_center_list)[:, np.newaxis, :])
                generate_line_center_contours.append(point_center_hight_list)

                # cv2.drawContours(img_array, [box_min], 0, (0, 0, 255), 2)
                # cv2.drawContours(img_array, [box], 0, (0, 255, 255), 2)

    new2_lola = copy.deepcopy(generate_line_contours)
    for i_len in range(len(new2_lola)):
        new2_lola[i_len] = new2_lola[i_len].astype(np.float32)
        # 将2D坐标转换至3D坐标
        new2_lola[i_len][:, :, 0] = a + b * generate_line_contours[
            i_len][:, :, 0] + c * generate_line_contours[i_len][:, :, 1]
        new2_lola[i_len][:, :, 1] = d + e * generate_line_contours[
            i_len][:, :, 0] + f * generate_line_contours[i_len][:, :, 1]

    write_object_json2(
        new2_lola,
        'DLX',
        os.path.join(outdir, 'DLXLOLA%s.geojson' % str(file_label)),
        Not_line=False)

    write_object_json2(
        generate_line_contours,
        'DLX',
        os.path.join(outdir, "DLX%s.geojson" % file_label),
        Not_line=False)
    write_json(line_list, os.path.join(outdir, 'DLX%s.txt' % file_label))
