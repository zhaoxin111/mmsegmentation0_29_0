# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser
from glob import glob
import os
import mmcv
import torch

from mmseg.apis import inference_segmentor, init_segmentor, show_result_pyplot
from mmseg.core.evaluation import get_palette
import imageio
import cv2
from tqdm import tqdm
import numpy as np


def get_val_imgs(img_root, val_file):
    f = open(val_file, 'r')
    lines = [
        os.path.join(img_root,
                     line.strip().split(' ')[0]) for line in f.readlines()
    ]
    f.close()
    return lines


def main():
    img_root = 'projects/diWuShiBie/data/imgs'
    config = 'work_dirs/diWuShiBie/7classes_exp3/cfg_7classes.py'
    checkpoint = 'work_dirs/diWuShiBie/7classes_exp3/iter_120000.pth'
    save_root = 'work_dirs/diWuShiBie/7classes_exp3/test_imgs'
    mask_dir = 'work_dirs/v1011_f2t/0230/mask'
    opacity = 0.5
    device = 'cuda:0'
    PALETTE = [[53, 119, 181], [255, 0, 0], [0, 255, 0], [160, 32, 240],
               [69, 0, 255], [255, 127, 36], [255, 255, 0], [255, 0, 255]]

    mmcv.mkdir_or_exist(save_root)
    mmcv.mkdir_or_exist(mask_dir)
    # build the model from a config file and a checkpoint file
    model = init_segmentor(config, checkpoint, device=device)

    # img_paths = glob(os.path.join(img_root, '*'))
    img_paths = ['projects/diWuShiBie/data/imgs/2585.png']
    # img_paths = get_val_imgs(
    #     img_root,
    #     '/data/zhaoxin_data/dataset/aerial_images/project_guangDongDianLiYuan/segmentation/7classes/patches/val.txt'
    # )

    for img_path in tqdm(img_paths):
        print(img_path)
        # test a single image
        result = inference_segmentor(model, img_path)
        out_file = os.path.join(save_root, os.path.basename(img_path))
        # show the results
        show_result_pyplot(
            model,
            img_path,
            result,
            PALETTE,
            opacity=opacity,
            out_file=out_file)
        # cv2.imwrite(
        #     os.path.join(mask_dir, os.path.basename(img_path)),
        #     result[0] * 255)


def test_model():
    device = 'cuda:0'
    config = 'projects/humanseg/configs/hr_v2_w18.py'
    model = init_segmentor(config, None, device)
    model.forward = model.forward_dummy
    x = torch.randn((1, 3, 192, 192)).to(device)
    out = model(x)


def show_seg_result(model, result, palette, opacity, img):
    if hasattr(model, 'module'):
        model = model.module
    img = model.show_result(
        img, result, palette=palette, show=False, opacity=opacity)
    return img


def test_video():
    video_path = 'projects/humanseg/test_data/videos/方寸前景消除测试影片_1080P_20230117.mp4'
    out_dir = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/test_data'
    mask_dir = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/test_data/方寸前景消除测试影片_1080P_20230117_mask'
    config = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/hr_v2_w18.py'
    checkpoint = 'work_dirs/v1011_coco19kP3mSupMpiiv3_hrw18_FCN/latest.pth'
    name = os.path.basename(video_path)
    mmcv.mkdir_or_exist(out_dir)
    mmcv.mkdir_or_exist(mask_dir)
    result_path = f'{out_dir}/{name}'

    device = 'cuda:0'

    opacity = 0.5
    # build the model from a config file and a checkpoint file
    model = init_segmentor(config, checkpoint, device=device)

    reader = imageio.get_reader(video_path)
    fps = reader.get_meta_data()['fps']
    duration = reader.get_meta_data()['duration']
    writer = imageio.get_writer(result_path, fps=fps)
    nframes = int(duration * fps)
    pb = mmcv.ProgressBar(nframes)
    for i in range(nframes):
        img = reader.get_data(i)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        result = inference_segmentor(model, img)
        img = show_seg_result(model, result, None, opacity, img)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        writer.append_data(img)

        cv2.imwrite(os.path.join(mask_dir, f'{i}.png'), result[0] * 255)
        pb.update()


def cat_video():
    v1 = '/home/zhaoxin/workspace/mmsegmentation/work_dirs/coco19kP3mSupMpii_hr18s_ema_resizeFBlur/test_data/3c35b976f2147522775188a4cd3b094e_ppserver.mp4'
    v2 = '/home/zhaoxin/workspace/mmsegmentation/work_dirs/coco19kP3mSupMpii_hr18s_ema_resizeFBlur/test_data/3c35b976f2147522775188a4cd3b094e_ppserver_flow.mp4'
    v1 = imageio.get_reader(v1)
    v2 = imageio.get_reader(v2)
    out = imageio.get_writer(
        '/home/zhaoxin/workspace/mmsegmentation/work_dirs/coco19kP3mSupMpii_hr18s_ema_resizeFBlur/test_data/flow_compare.mp4',
        fps=v1.get_meta_data()['fps'])
    infos = v1.get_meta_data()
    fps = float(infos['fps'])
    duration = infos['duration']
    nframes = int(duration - 1) * int(fps)
    # for im1, im2 in zip(v1, v2):
    for i in range(nframes):
        im1 = v1.get_data(i)
        im2 = v2.get_data(i)
        out.append_data(np.concatenate([im1, im2], 1))


if __name__ == '__main__':
    main()
    # test_video()
