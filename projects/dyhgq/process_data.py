import cv2
import mmcv
import os
import numpy as np
from tqdm import tqdm
from glob import glob
import shutil


def expand_bbox(bboxes, img_h, img_w, expand_ratio=1.5):
    cts = (bboxes[:, 0:2] + bboxes[:, 2:4]) / 2
    whs = (bboxes[:, 2:4] - bboxes[:, 0:2]) * expand_ratio
    pt1 = cts - whs / 2
    pt2 = cts + whs / 2
    out = np.concatenate((pt1, pt2), -1)
    out[:, 0::2] = np.clip(out[:, 0::2], 0, img_w)
    out[:, 1::2] = np.clip(out[:, 1::2], 0, img_h)
    return out.astype(np.int32)


def crop_img(img, bbox):
    return img[bbox[1]:bbox[3], bbox[0]:bbox[2]]


def get_xyxy(bbox):
    '''
    将labelme标的框转换成左上右下形式坐标
    '''
    if bbox[0][0] > bbox[1][0]:
        bbox[0], bbox[1] = bbox[1], bbox[0]
    if bbox[0][1] > bbox[1][1]:
        bbox[0][1], bbox[1][1] = bbox[1][1], bbox[0][1]
    return bbox


def load_val_names():
    txt = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/val_file.txt"
    with open(txt, 'r') as f:
        lines = [os.path.splitext(line.strip())[0] for line in f.readlines()]

    return lines


def gen_instance_img_mask():
    img_dir = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/ori_data/dyhgq_ori_data/"
    sub_img_dir = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/imgs"
    sub_mask_dir = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/masks"
    json_dir = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/dyhgq_distribute_20221012184349"
    expand_ratio = 1.2
    mmcv.mkdir_or_exist(sub_img_dir)
    mmcv.mkdir_or_exist(sub_mask_dir)
    color_dict = {
        'dyhgq_dg': (1, 1, 1),
        'dyhgq_jyz': (2, 2, 2),
        'dyhgq_yx': (3, 3, 3)
    }
    cnt_img = 0
    # for json_name in tqdm(os.listdir(json_dir)):
    for root, dirs, files in os.walk(json_dir):
        for json_name in files:
            if not json_name.endswith('json'): continue
            cnt_img += 1
            if cnt_img % 100 == 0: print(cnt_img)
            try:
                json_path = os.path.join(root, json_name)
                json_f = mmcv.load(json_path)
            except:
                print('load error: ', json_path)
                continue
            img_h = json_f['imageHeight']
            img_w = json_f['imageWidth']
            img_name = json_f['imagePath'].split('\\')[-1]
            img_path = os.path.join(img_dir, img_name)

            mask = np.zeros((img_h, img_w, 3), np.uint8)
            error = 0
            for shape in json_f['shapes']:
                if shape['shape_type'] != 'polygon': continue
                label = shape['label']
                if label not in color_dict:
                    print('error in parse mask: ', json_path)
                    error = 1
                    break

                color = color_dict[label]
                pts = np.asarray(shape['points'], np.int32)
                mask = cv2.fillPoly(mask, [pts], color)
            if error == 1: continue
            index = 0
            img_name = os.path.splitext(img_name)[0]
            if np.all(mask == 0): continue
            img = cv2.imread(img_path)
            for shape in json_f['shapes']:
                if shape['shape_type'] != 'rectangle': continue
                index += 1
                label = shape['label']
                if label != 'dyhgq': continue
                # pts = np.asarray(shape['points'], np.int32)
                bbox = np.asarray(get_xyxy(shape['points'])).reshape(-1, 4)
                bbox = expand_bbox(
                    bboxes=bbox,
                    img_h=img_h,
                    img_w=img_w,
                    expand_ratio=expand_ratio)[0]
                sub_img = crop_img(img, bbox)
                sub_mask = crop_img(mask, bbox)
                cv2.imwrite(
                    os.path.join(sub_img_dir, f'{img_name}_subImg{index}.png'),
                    sub_img)
                cv2.imwrite(
                    os.path.join(sub_mask_dir,
                                 f'{img_name}_subMask{index}.png'),
                    cv2.cvtColor(sub_mask, cv2.COLOR_BGR2GRAY))


def gen_train_val_file():
    train_txt = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/train.txt"
    val_txt = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/val.txt"

    sub_img_dir = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/imgs"
    sub_mask_dir = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/masks"
    val_img_name_list = load_val_names()
    train_f = open(train_txt, 'w')
    val_f = open(val_txt, 'w')
    for img_name in os.listdir(sub_img_dir):
        mask_name = img_name.replace('subImg', 'subMask')
        line = f'imgs/{img_name} masks/{mask_name}\n'
        if img_name.split('_')[0] not in val_img_name_list:
            train_f.write(line)
        else:
            val_f.write(line)


def extract_val_img_mask():
    img_root = '/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/imgs'
    mask_root = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/masks"
    val_img_dir = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/val_dataset/imgs"
    val_mask_dir = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/val_dataset/masks"
    val_txt = "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/val.txt"
    mmcv.mkdir_or_exist(val_img_dir)
    mmcv.mkdir_or_exist(val_mask_dir)

    val_img_name_list = load_val_names()
    for img_name in os.listdir(img_root):
        mask_name = img_name.replace('subImg', 'subMask')
        if img_name.split('_')[0] in val_img_name_list:
            shutil.copy(os.path.join(img_root, img_name), val_img_dir)
            shutil.copy(os.path.join(mask_root, mask_name), val_mask_dir)


# gen_instance_img_mask()
# gen_train_val_file()
extract_val_img_mask()
