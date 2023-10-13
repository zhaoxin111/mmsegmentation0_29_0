import os
import cv2
from modelscope.pipelines import pipeline
import mmcv
from tqdm import tqdm
import numpy as np
import math
from modelscope.utils.constant import Tasks


def gen_img_mask_file():
    img_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/images/'
    img_mask_file = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/img_mask_file.txt'
    f = open(img_mask_file, 'w')
    for img_name in os.listdir(img_dir):
        mask_name = img_name.replace('jpg', 'png')
        txt = f'images/{img_name} pesudo_labels/modelScope_pesudo_mask/TTA_instance_merged_masks/{mask_name}\n'
        f.write(txt)
    f.close()


def infer_split_imgs(model, img):
    high, width, _ = img.shape
    block = 1024
    high_pad = math.ceil(high / block) * block
    width_pad = math.ceil(width / block) * block
    img_pad = mmcv.impad(img, shape=(high_pad, width_pad, 3), pad_val=0)

    # pad around the img 320
    img_pad = mmcv.impad(
        img_pad,
        padding=(block // 4, block // 4, block // 4, block // 4),
        pad_val=0)

    result = np.zeros([high_pad, width_pad, 4])
    for i in range(0, img_pad.shape[0] // block * 2):
        for j in range(0, img_pad.shape[1] // block * 2):
            pic = img_pad[i * block // 2:(i + 2) * block // 2,
                          j * block // 2:(j + 2) * block // 2, ...]
            out = model(pic)['output_img']
            result[i * block // 2:(i + 1) * block // 2,
                   j * block // 2:(j + 1) * block // 2,
                   ...] = out[(block // 4):-(block // 4),
                              (block // 4):(-block // 4), ...]
    result = result[:high, :width]
    return result


def expand_bbox(bboxes, img_h, img_w, expand_ratio=1.5):
    cts = (bboxes[:, 0:2] + bboxes[:, 2:4]) / 2
    whs = (bboxes[:, 2:4] - bboxes[:, 0:2]) * expand_ratio
    pt1 = cts - whs / 2
    pt2 = cts + whs / 2
    out = np.concatenate((pt1, pt2), -1)
    out[:, 0::2] = np.clip(out[:, 0::2], 0, img_w)
    out[:, 1::2] = np.clip(out[:, 1::2], 0, img_h)
    return out


def infer_seg(det_bboxes, model_person_seg, img):
    det_bboxes = np.asarray(det_bboxes)
    h, w = img.shape[:2]
    mask = np.zeros((h, w))
    if len(det_bboxes) == 0: return np.zeros((h, w, 3), np.uint8)
    det_bboxes = expand_bbox(det_bboxes, h, w, 1.5).astype(np.int32)

    for box in det_bboxes:
        sub_img = img[box[1]:box[3], box[0]:box[2], :]
        seg_out = model_person_seg(sub_img)['output_img']
        sub_mask = mask[box[1]:box[3], box[0]:box[2]]
        sub_mask = np.where(sub_mask > seg_out[:, :, 3], sub_mask,
                            seg_out[:, :, 3])
        mask[box[1]:box[3], box[0]:box[2]] = sub_mask
        # result[box[1]:box[3], box[0]:box[2], :] = seg_out
    mask = np.tile(mask[..., None], (1, 1, 3)) >= 128
    return mask.astype(np.uint8)


def gen_perosnMask_by_instance(part_index=0):
    print('cur index: ', part_index)
    img_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/masked_person/imgs/'
    result_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/masked_person/pesudo_labels/modelScope_pesudo_mask/instance_results/results'
    mask_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/masked_person/pesudo_labels/modelScope_pesudo_mask/instance_results/masks'
    det_json = '/data/zhaoxin_data/dataset/human/human_segmentation/masked_person/pesudo_labels/person_det_result.json'
    det_dict = mmcv.load(det_json)
    num_part = 3200

    img_names = os.listdir(img_dir)
    img_names = img_names[part_index * num_part:(part_index + 1) * num_part]
    mmcv.mkdir_or_exist(result_dir)
    mmcv.mkdir_or_exist(mask_dir)
    portrait_matting = pipeline(
        'portrait-matting',
        model='/home/zhaoxin/workspace/damo/cv_unet_image-matting')
    for img_name in tqdm(img_names):
        img_path = os.path.join(img_dir, img_name)
        img = cv2.imread(img_path)
        mask = infer_seg(
            det_bboxes=det_dict[img_name],
            model_person_seg=portrait_matting,
            img=img)
        mask = mask[..., 0]
        color_seg = np.zeros_like(img)
        color_seg[mask == 1, ...] = (0, 0, 255)
        result = 0.5 * img + 0.5 * color_seg

        res_path = os.path.join(result_dir,
                                os.path.splitext(img_name)[0] + '.png')
        mask_path = os.path.join(mask_dir,
                                 os.path.splitext(img_name)[0] + '.png')
        cv2.imwrite(res_path, result)
        cv2.imwrite(mask_path, mask)


def get_Supervisely_ds():
    img_mask_txt = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/train_file.txt'
    with open(img_mask_txt, 'r') as f:
        lines = [line.strip() for line in f.readlines()]
    lines = [line.split(' ')[0] for line in lines]
    return lines


def gen_perosnMask_by_modelScope():
    img_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/'
    result_dir = "/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/pesudo_masks/results"
    mask_dir = "/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/pesudo_masks/masks"

    # img_dir = '/home/zhaoxin/workspace/PaddleSeg/contrib/PP-HumanSeg/test_data/000406059'
    # pesudo_mask_dir = 'projects/humanseg/results/000406059'
    mmcv.mkdir_or_exist(result_dir)
    mmcv.mkdir_or_exist(mask_dir)
    portrait_matting = pipeline(
        'portrait-matting',
        model='/home/zhaoxin/workspace/damo/cv_unet_image-matting')

    # names = os.listdir(img_dir)
    names = get_Supervisely_ds()
    for img_name in tqdm(names):
        # pdb.set_trace()
        if img_name.endswith('xml'): continue
        img_path = os.path.join(img_dir, img_name)
        img = cv2.imread(img_path)
        result = portrait_matting(img)['output_img']
        # result = infer_split_imgs(portrait_matting, img)
        mask = (result[..., -1] >= 128).astype(np.uint8)
        color_seg = np.zeros_like(img)
        color_seg[mask == 1, ...] = (0, 0, 255)
        result = 0.5 * img + 0.5 * color_seg

        res_path = os.path.join(
            result_dir,
            os.path.splitext(os.path.basename(img_name))[0] + '.png')
        mask_path = os.path.join(
            mask_dir,
            os.path.splitext(os.path.basename(img_name))[0] + '.png')
        cv2.imwrite(res_path, result)
        cv2.imwrite(mask_path, mask)


def vis_pesudo_imgs():
    img_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/images/'
    res_dir1 = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/pesudo_labels/TTA_pesudo_mask/pesudo_results/'
    res_dir2 = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/pesudo_labels/modelScope_pesudo_mask/results/'
    out_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/tmp/tta_MS'
    mmcv.mkdir_or_exist(out_dir)
    for img_name in tqdm(os.listdir(img_dir)):
        img_path = os.path.join(img_dir, img_name)
        img = cv2.imread(img_path)
        img1 = os.path.join(res_dir1, os.path.splitext(img_name)[0] + '.png')
        img1 = cv2.imread(img1)
        img2 = os.path.join(res_dir2, os.path.splitext(img_name)[0] + '.png')
        img2 = cv2.imread(img2, cv2.IMREAD_UNCHANGED)
        alpha = img2[:, :, 3:4]
        img2 = img * (alpha / 255.0)

        out = np.concatenate([img, img1, img2], 1)
        cv2.imwrite(os.path.join(out_dir, img_name), out)


def gen_person_det():
    img_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/masked_person/imgs'
    det_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/masked_person/pesudo_labels/det_results'
    mmcv.mkdir_or_exist(det_dir)
    res = dict()
    model_person_det = pipeline(
        Tasks.human_detection,
        model='/home/zhaoxin/workspace/damo/cv_resnet18_human-detection')
    for img_name in tqdm(os.listdir(img_dir)):
        img_path = os.path.join(img_dir, img_name)
        img = cv2.imread(img_path)
        det_bboxes = model_person_det(img)['boxes']
        res[img_name] = det_bboxes
        # img = mmcv.imshow_bboxes(img, det_bboxes, 'red', show=False)
        # cv2.imwrite(os.path.join(det_dir, img_name), img)
    mmcv.dump(
        res,
        '/data/zhaoxin_data/dataset/human/human_segmentation/masked_person/pesudo_labels/person_det_result.json'
    )


def merge_masks():
    '''
    将基于全图预测与人体图预测的mask合并
    '''
    mask1 = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/pesudo_labels/modelScope_pesudo_mask/instance_results/masks/'
    mask2 = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/pesudo_labels/modelScope_pesudo_mask/TTA_pesudo_mask/pesudo_human_masks/'
    mask_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/pesudo_labels/modelScope_pesudo_mask/TTA_instance_merged_masks/'
    mmcv.mkdir_or_exist(mask_dir)
    for img_name in tqdm(os.listdir(mask1)):
        m1 = cv2.cvtColor(
            cv2.imread(os.path.join(mask1, img_name)), cv2.COLOR_BGR2GRAY)
        m2 = cv2.cvtColor(
            cv2.imread(os.path.join(mask2, img_name)), cv2.COLOR_BGR2GRAY)
        mask = (m1 + m2) >= 1
        cv2.imwrite(os.path.join(mask_dir, img_name), mask.astype(np.uint8))


def show_seg_result(img,
                    seg,
                    opacity=0.5,
                    palette=[[255, 255, 255], [0, 0, 255]]):

    color_seg = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)
    for label, color in enumerate(palette):
        color_seg[seg == label, :] = color

    img = img * (1 - opacity) + color_seg * opacity
    img = img.astype(np.uint8)
    return img


def refine_person_by_grabcut():
    from time import time
    img_path = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/images/000050999.jpg'
    mask_path = '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/pesudo_labels/modelScope_pesudo_mask/instance_results/masks/000050999.png'
    det_results = mmcv.load(
        '/data/zhaoxin_data/dataset/human/human_segmentation/mpii_human_pose_v1/pesudo_labels/person_det_result.json'
    )
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path, 0) * 255
    h, w = img.shape[:2]
    mask_all = np.zeros(img.shape[:2], np.uint8)

    # rect = (1, 1, w - 1, h - 1)
    t1 = time()
    bboxes = np.asarray(det_results[os.path.basename(img_path)])
    bboxes = expand_bbox(bboxes, h, w, 2).astype(np.int32)
    for box in bboxes:
        mask = np.zeros(img.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        rect = (box[0], box[1], box[2] - box[0], box[3] - box[1])
        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5,
                    cv2.GC_INIT_WITH_RECT)
        mask_all = mask_all + mask

    t2 = time()
    print(t2 - t1)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    # img = img * mask2[:, :, np.newaxis]
    img = show_seg_result(img, mask2)
    cv2.imwrite(
        f'projects/humanseg/results/grabcut/{os.path.basename(img_path)}', img)


if __name__ == "__main__":
    # gen_person_det()
    # gen_perosnMask_by_modelScope()
    # vis_pesudo_imgs()
    # gen_perosnMask_by_instance(3)
    # merge_masks()
    # gen_img_mask_file()
    refine_person_by_grabcut()
