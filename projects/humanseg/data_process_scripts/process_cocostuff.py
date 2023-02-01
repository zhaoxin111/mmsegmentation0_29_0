import shutil
import cv2
from glob import glob
import os
import mmcv
import pdb
'''
处理coco-stuff10k/164k数据集
'''


def shift_classes():
    '''
    将类从0开始,255为背景
    '''
    img_root = "/home/zhaoxin/datasets/cocostuff_10k/prepared/annotations/test2014/"
    save_root = "/home/zhaoxin/datasets/cocostuff_10k/prepared/annotations/test2014_new"

    for img_name in os.listdir(img_root):
        img = cv2.imread(os.path.join(img_root, img_name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = img - 1
        cv2.imwrite(os.path.join(save_root, img_name), img)


def find_person():
    img_root = "/data/zhaoxin_data/dataset/human/human_segmentation/cocostuff164k/prepared/images/val2017/"
    ann_root = "/data/zhaoxin_data/dataset/human/human_segmentation/cocostuff164k/prepared/annotations/val2017/"
    save_img_root = '/data/zhaoxin_data/dataset/human/human_segmentation/cocostuff164k/prepared/person/images/val2017'
    save_anno_root = '/data/zhaoxin_data/dataset/human/human_segmentation/cocostuff164k/prepared/person/annotations/val2017'
    mmcv.mkdir_or_exist(save_img_root)
    mmcv.mkdir_or_exist(save_anno_root)
    num_all = 0
    num_valid = 0
    for img_name in os.listdir(ann_root):
        #if 'COCO_train2014_000000001168' in img_name:
        #    pdb.set_trace()
        img = cv2.imread(os.path.join(ann_root, img_name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        valid = img == 0  # 10k person is 1; 164k person is 0
        num_all += 1
        if valid.sum() > 900:
            num_valid += 1
            # pdb.set_trace()
            # img[valid] = 1
            img[valid] = 1
            img[~valid] = 0
            img_path = os.path.join(
                img_root, img_name.replace('_labelTrainIds.png', '.jpg'))

            # ann_path = os.path.join(ann_root, img_name)
            shutil.copy(img_path, save_img_root)
            # shutil.copy(ann_path, save_anno_root)
            save_ann_path = os.path.join(save_anno_root, img_name)
            cv2.imwrite(save_ann_path, img)
    print(num_valid, num_all)


def filter_person():
    ann_root = '/data/zhaoxin_data/dataset/human/human_segmentation/cocostuff164k/prepared/person/annotations/train2017'
    result_file = '/data/zhaoxin_data/dataset/human/human_segmentation/cocostuff164k/prepared/person/train_file.txt'
    num_invalid_mask = 0
    num_total = 0
    f = open(result_file, 'w')
    for img_name in os.listdir(ann_root):
        img = cv2.imread(os.path.join(ann_root, img_name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        valid = img == 1
        h, w = img.shape[:2]
        if 0.2 < valid.sum() / (h * w) < 0.9:
            num_invalid_mask += 1
            jpg_name = img_name.replace('_labelTrainIds.png', '.jpg')
            txt = f'images/train2017/{jpg_name} annotations/train2017/{img_name}\n'
            f.write(txt)
        num_total += 1

    f.close()
    print(num_invalid_mask, num_total, num_invalid_mask / num_total)


if __name__ == "__main__":
    # find_person()
    filter_person()
