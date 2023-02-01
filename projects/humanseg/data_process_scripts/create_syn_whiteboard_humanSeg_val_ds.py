import os
import mmcv
import cv2
import numpy as np
from glob import glob
import random

from copy_paste import copy_paste


def gen_valid_ds():
    whiteboard_img_dir1 = "/home/zhaoxin/datasets/whiteboard/20220315/floor1/sub_images/"
    whiteboard_img_dir2 = "/home/zhaoxin/datasets/whiteboard/20220315/floor2/sub_images/"
    whiteboard_img_dir3 = "/home/zhaoxin/datasets/whiteboard/20220315/floor3/sub_images/"

    supervisely_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/'
    supervisely_img_mask_pair_file = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/train_file.txt'

    save_img_dir = '/home/zhaoxin/datasets/whiteboard/syn_human_seg_val_ds/img'
    save_mask_dir = '/home/zhaoxin/datasets/whiteboard/syn_human_seg_val_ds/mask'

    mmcv.mkdir_or_exist(save_img_dir)
    mmcv.mkdir_or_exist(save_mask_dir)

    with open(supervisely_img_mask_pair_file, 'r') as f:
        lines = f.readlines()

    wb_img_paths = glob(os.path.join(whiteboard_img_dir1, '*')) + glob(
        os.path.join(whiteboard_img_dir2, '*')) + glob(
            os.path.join(whiteboard_img_dir3, '*'))

    for wb_img_path in wb_img_paths:
        wb_img_name = '_'.join(wb_img_path.split('/')[-4:])
        wb_img = cv2.imread(wb_img_path).astype(np.uint8)
        h, w, c = wb_img.shape
        if h / w > 2 or h / w < 0.2: continue
        line = random.choice(lines)
        img_path, mask_path = line.strip().split(' ')
        human_img_path = os.path.join(supervisely_dir, img_path)
        human_mask_path = os.path.join(supervisely_dir, mask_path)
        human_img = cv2.imread(human_img_path).astype(np.uint8)
        human_mask = cv2.imread(human_mask_path).astype(np.uint8)
        human_mask = cv2.cvtColor(human_mask, cv2.COLOR_BGR2GRAY)
        wb_mask = np.zeros_like(wb_img)[..., 0]
        mask, img = copy_paste(human_mask, human_img, wb_mask, wb_img, True)
        cv2.imwrite(os.path.join(save_img_dir, wb_img_name), img)
        cv2.imwrite(os.path.join(save_mask_dir, wb_img_name), mask)


def gen_val_file():
    save_img_dir = '/home/zhaoxin/datasets/whiteboard/syn_human_seg_val_ds/img'
    save_file = '/home/zhaoxin/datasets/whiteboard/syn_human_seg_val_ds/img_mask.txt'
    f = open(save_file, 'w')
    for img_name in os.listdir(save_img_dir):
        txt = f'img/{img_name} mask/{img_name}\n'
        f.write(txt)

    f.close()


gen_val_file()