from ochumanApi.ochuman import OCHuman
import cv2, os
import ochumanApi.vis as vistool
from ochumanApi.ochuman import Poly2Mask
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import mmcv

plt.rcParams['figure.figsize'] = (15, 15)

ochuman = OCHuman(
    AnnoFile="/home/zhaoxin/datasets/human_seg/OCHuman/ochuman.json",
    Filter='kpt&segm')
image_ids = ochuman.getImgIds()
print('Total images: %d' % len(image_ids))

ImgDir = "/home/zhaoxin/datasets/human_seg/OCHuman/images/"
binary_mask_save_dir = '/home/zhaoxin/datasets/human_seg/OCHuman/binary_mask'
mmcv.mkdir_or_exist(binary_mask_save_dir)


def vis_mask():
    for img_id in image_ids:
        if '000017' == img_id:
            print()
        data = ochuman.loadImgs(imgIds=[img_id])[0]

        img = cv2.imread(os.path.join(ImgDir, data['file_name']))
        height, width = data['height'], data['width']

        colors = [[255, 0, 0], [255, 255, 0], [0, 255, 0], [0, 255, 255],
                  [0, 0, 255], [255, 0, 255]]
        mask = None
        for i, anno in enumerate(data['annotations']):
            bbox = anno['bbox']
            kpt = anno['keypoints']
            segm = anno['segms']
            max_iou = anno['max_iou']

            if segm is not None:
                if mask is None:
                    mask = Poly2Mask(segm)
                else:
                    mask += Poly2Mask(segm)
        kernel = np.ones((11, 11), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        img = vistool.draw_mask(img, mask, thickness=3, color=colors[0])

        cv2.imwrite(
            f'/home/zhaoxin/datasets/human_seg/OCHuman/vis/mask{img_id}.jpg',
            img)


def convert2binarymask():
    for img_id in image_ids:
        data = ochuman.loadImgs(imgIds=[img_id])[0]

        mask = None
        for i, anno in enumerate(data['annotations']):
            segm = anno['segms']
            if segm is not None:
                if mask is None:
                    mask = Poly2Mask(segm)
                else:
                    mask += Poly2Mask(segm)
        kernel = np.ones((11, 11), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        filename = os.path.splitext(data['file_name'])[0]
        cv2.imwrite(
            os.path.join(binary_mask_save_dir, f'{filename}.png'), mask)


def gen_train_file():
    mask_root = "/home/zhaoxin/datasets/human_seg/OCHuman/binary_mask/"

    file_path = "/home/zhaoxin/datasets/human_seg/OCHuman/train_pair.txt"
    f = open(file_path, 'w')
    for img_name in os.listdir(mask_root):
        img_name = os.path.splitext(img_name)[0]
        mask_path = f'binary_mask/{img_name}.png'
        img_path = f'images/{img_name}.jpg'
        txt = f'{img_path} {mask_path}\n'
        f.write(txt)
    f.close()


if __name__ == "__main__":
    # convert2binarymask()
    # gen_train_file()
    vis_mask()