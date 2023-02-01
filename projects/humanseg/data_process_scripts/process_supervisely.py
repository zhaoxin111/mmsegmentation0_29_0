import os
import numpy as np
import cv2
from tqdm import tqdm
import supervisely_lib as sly
from matplotlib import pyplot as plt
from glob import glob
import mmcv


def genMask(
        dataset_root_dir="/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/Supervisely_Person_Dataset/",
        output_dir="/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/mask/",
        label_color=[1, 1, 1]):
    ''' 生成Mask
        dataset_root_dir: 数据集根目录
        output_dir: 生成mask的保存目录
        label_color: mask 标注的颜色[R, G, B]
    '''
    project = sly.Project(dataset_root_dir, sly.OpenMode.READ)

    # 打印数据集信息
    print(f"Project name     : {project.name}")
    print(f"Project directory: {project.directory}")
    print(f"Total images     : {project.total_items}")
    print(f"Dataset names    : {project.datasets.keys()}")
    print()
    print(project.meta)

    pbar = tqdm.tqdm(total=project.total_items)
    for dataset in project:
        for item_name in dataset:
            # 更新进度条
            pbar.update(1)
            # 获取原始图像和标注文件路径
            item_paths = dataset.get_item_paths(item_name)
            # 加载注释文件
            ann = sly.Annotation.load_json_file(item_paths.ann_path,
                                                project.meta)
            # 创建一个用于渲染标注的3通道黑色画布，
            ann_render = np.zeros(ann.img_size + (3, ), dtype=np.uint8)
            # 渲染所有的标注（该数据集只有人）
            ann.draw(ann_render, color=label_color)
            # ann_render shape: (h, w, c), pixel: (R, G, B)
            # RGB -> BGR，用于Opencv
            ann_render = ann_render[..., ::-1]
            # mask 保存目录不存在，则创建
            save_dir = os.path.join(output_dir, dataset.name)
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            # 保存mask
            mask_path = os.path.join(save_dir, item_name)
            ann_render = cv2.cvtColor(ann_render, cv2.COLOR_BGR2GRAY)
            cv2.imwrite(mask_path, ann_render)
    pbar.close()


def gen_img_mask_file():
    img_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/Supervisely_Person_Dataset/'
    # mask_dir = ''
    save_file = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/train_file.txt'
    f = open(save_file, 'w')
    for dsname in os.listdir(img_dir):
        img_names = os.listdir(os.path.join(img_dir, dsname, 'img'))

        for name in img_names:
            name_prefix = name.split('.')[0]
            f.write(
                f'Supervisely_Person_Dataset/{dsname}/img/{name} pesudo_masks/mix_masks/{name_prefix}.png\n'
            )
    f.close()


def get_Supervisely_ds():
    img_mask_txt = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/train_file.txt'
    with open(img_mask_txt, 'r') as f:
        lines = [line.strip() for line in f.readlines()]
    lines = [line.split(' ')[1] for line in lines]
    return lines


def merge_masks():
    '''
    将基于全图预测与人体图预测的mask合并
    '''
    mask1 = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/'
    mask2 = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/pesudo_masks/masks/'
    mask_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/pesudo_masks/mix_masks/'
    mmcv.mkdir_or_exist(mask_dir)
    names = get_Supervisely_ds()
    for img_name in tqdm(names):
        m1 = cv2.cvtColor(
            cv2.imread(os.path.join(mask1, img_name)), cv2.COLOR_BGR2GRAY)
        m2 = cv2.cvtColor(
            cv2.imread(
                os.path.join(mask2,
                             os.path.basename(img_name).split('.')[0] +
                             '.png')), cv2.COLOR_BGR2GRAY)
        mask = (m1 + m2) >= 1
        cv2.imwrite(
            os.path.join(mask_dir,
                         os.path.basename(img_name).split('.')[0] + '.png'),
            mask.astype(np.uint8))


if __name__ == '__main__':
    # genMask()
    gen_img_mask_file()
    # merge_masks()