import os
import mmcv
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm
import random
import albumentations as albu
import pdb


def align_wb(img, wb_pts, target_h=480, target_w=640):
    # 计算矫正矩阵
    dst_rect = np.array([[0, 0], [target_w - 1, 0],
                         [target_w - 1, target_h - 1], [0, target_h - 1]],
                        dtype="float32")
    M = cv2.getPerspectiveTransform(wb_pts.astype(np.float32), dst_rect)

    # 获取矫正后的白板图像和人体mask
    warped_img = cv2.warpPerspective(img, M, (target_w, target_h))
    # warped_mask = cv2.warpPerspective(
    #     mask, M, (target_w, target_h), flags=cv2.INTER_LINEAR)
    return warped_img


def scale_person_img_mask(person_img, person_mask, wb_h, wb_w):
    '''
    缩放人像至白板区域内
    person_img: 仅包含人的图片
    '''
    h, w = person_img.shape[:2]
    new_h = h
    new_w = w
    # 若人像太宽了，限制宽至白板宽
    if w >= wb_w:
        scale = wb_w * np.random.randint(50, 98) / 100 / w
        new_h = int(scale * h)
        new_w = int(scale * w)
    # 限制人像高度在白板内
    if new_h >= wb_h:
        scale = wb_h * np.random.randint(70, 98) / 100 / new_h
        new_h = int(new_h * scale)
        new_w = int(new_w * scale)
    person_img = cv2.resize(person_img, (new_w, new_h))
    person_mask = cv2.resize(person_mask, (new_w, new_h))
    return person_img, person_mask


def past_person_on_wb(wb_img, person_img, person_mask):
    '''
    person_mask: [0,1] 1: person
    '''
    wb_h, wb_w = wb_img.shape[:2]
    ps_h, ps_w = person_img.shape[:2]
    pt_x = np.random.randint(0, wb_w - ps_w)
    pt_y = np.random.randint(0, wb_h - ps_h)
    wb_mask = np.zeros((wb_h, wb_w))
    patch = wb_img[pt_y:pt_y + ps_h, pt_x:pt_x + ps_w]
    sub_1 = cv2.add(
        patch, np.zeros(np.shape(patch), dtype=np.uint8), mask=person_mask)
    sub_2 = cv2.add(
        person_img,
        np.zeros(np.shape(person_img), dtype=np.uint8),
        mask=person_mask)
    patch = patch - sub_1 + sub_2
    wb_mask[pt_y:pt_y + ps_h, pt_x:pt_x + ps_w] = person_mask
    wb_mask = 1 - wb_mask
    wb_img[pt_y:pt_y + ps_h, pt_x:pt_x + ps_w] = patch
    return wb_img, wb_mask


def mix_wb(bg_path,
           person_img_path,
           person_mask_path,
           wb_img,
           margin_ratio=0.1):
    bg_img = cv2.imread(bg_path)
    person_img = cv2.imread(person_img_path)
    person_mask = cv2.imread(person_mask_path)
    # if person_mask.max() == 1:
    #     person_mask *= 255
    if len(person_mask.shape) == 3:
        person_mask = person_mask[..., 0]

    bg_h, bg_w = bg_img.shape[:2]
    wb_img_h, wb_img_w = wb_img.shape[:2]
    margin = int(min(wb_img_h, wb_img_w) * margin_ratio)
    margin = margin // 2 * 2

    new_bg_h = bg_h
    new_bg_w = bg_w
    # 若背景图比白板小，放大之
    if bg_h <= wb_img_h + 2 * margin:
        new_bg_h = wb_img_h + 3 * margin
        new_bg_w = int(new_bg_h / bg_h * bg_w)
    bg_h = new_bg_h
    bg_w = new_bg_w
    if bg_w <= wb_img_w + 2 * margin:
        new_bg_w = wb_img_w + 3 * margin
        new_bg_h = int(new_bg_w / bg_w * bg_h)
    bg_img = cv2.resize(bg_img, (new_bg_w, new_bg_h))

    # paste person on bg
    person_img, person_mask = scale_person_img_mask(person_img, person_mask,
                                                    wb_img_h, wb_img_w)
    p_h, p_w = person_img.shape[:2]
    if p_h > wb_img_h or p_w > wb_img_w:
        print()
        # pdb.set_trace()
    wb_img, wb_mask = past_person_on_wb(
        wb_img=wb_img, person_img=person_img, person_mask=person_mask)
    # cv2.imwrite('projects/whiteBoardSeg/results/tmp/wb_img.jpg', wb_img)
    # cv2.imwrite('projects/whiteBoardSeg/results/tmp/wb_mask.jpg',
    #             wb_mask * 255)
    # paste wb on bg
    p1_x = np.random.randint(margin // 2, new_bg_w - wb_img_w - margin // 2)
    p1_y = np.random.randint(margin // 2, new_bg_h - wb_img_h - margin // 2)
    bg_img[p1_y:p1_y + wb_img_h, p1_x:p1_x + wb_img_w] = wb_img
    patch = bg_img[p1_y - margin // 2:p1_y - margin // 2 + wb_img_h + margin,
                   p1_x - margin // 2:p1_x - margin // 2 + wb_img_w + margin]
    patch_mask = mmcv.impad(wb_mask, padding=margin // 2, pad_val=0)
    return patch, patch_mask


def get_wb(json_path):
    data = mmcv.load(json_path)
    corners = {}
    keys = ['bb1_lt', 'bb1_rt', 'bb1_rb', 'bb1_lb']
    for shape in data['shapes']:
        label = shape['label']
        if label in keys:
            corners[label] = shape['points'][0]
        else:
            print(label)
    if len(corners.keys()) != 4:
        print(json_path)
        return None
    pt_list = []
    for key in keys:
        pt_list.append(corners[key])
    pts = np.asarray(pt_list)
    return pts


def gen_mask(img_h, img_w, pts):
    mask = np.zeros((img_h, img_w, 3))
    pts = pts.astype(np.int64)
    mask = cv2.fillPoly(mask, [pts], (255, 255, 255))
    return mask


def gen_aligned_wbs():
    '''
    生成并保存所有矫正后的白板
    '''
    # img_dir = '/home/zhaoxin/datasets/whiteboard/20220330/floor3_zhedang/images'
    # json_dir = '/home/zhaoxin/datasets/whiteboard/20220330/floor3_zhedang/jsons_labelme'
    img_dir = 'projects/whiteBoardSeg/TXY'
    json_dir = 'projects/whiteBoardSeg/TXY'

    wb_img_dir = 'projects/whiteBoardSeg/TXY/warped_imgs'
    mmcv.mkdir_or_exist(wb_img_dir)

    img_paths = glob(os.path.join(img_dir, '*'))
    for img_path in tqdm(img_paths):
        name = os.path.basename(img_path).split('.')[0]
        json_path = os.path.join(json_dir, name + '.json')
        pts = get_wb(json_path)
        if pts is None:
            continue
        img = cv2.imread(img_path)
        warped_img = align_wb(img, pts)
        cv2.imwrite(os.path.join(wb_img_dir, name + '.png'), warped_img)


def gen_person_instances():
    '''
    生成所有人体图片与对应mask
    '''
    img_mask_file = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/train_file.txt'
    data_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/'

    instance_img_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/instance/imgs'
    instance_mask_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/instance/masks'
    mmcv.mkdir_or_exist(instance_img_dir)
    mmcv.mkdir_or_exist(instance_mask_dir)
    with open(img_mask_file, 'r') as f:
        lines = [line.strip() for line in f.readlines()]
    kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for line in tqdm(lines):
        items = line.split(' ')
        img_path = os.path.join(data_dir, items[0])
        name = os.path.splitext(img_path)[0].split('/')[-1]
        mask_path = os.path.join(data_dir, items[1])
        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel5)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
        # if len(contours) > 1:
        #     print(img_path, len(contours))
        for i, contour in enumerate(contours):
            if cv2.contourArea(contour) < 100**2: continue
            x, y, w, h = cv2.boundingRect(contour)
            sub_img = img[y:y + h, x:x + w]
            sub_mask = mask[y:y + h, x:x + w]
            assert sub_img.shape[:2] == sub_mask.shape
            cv2.imwrite(
                os.path.join(instance_img_dir, f'{name}_{i}.png'), sub_img)
            cv2.imwrite(
                os.path.join(instance_mask_dir, f'{name}_{i}.png'), sub_mask)


def sh_test_pipeline():
    img_path = '/home/zhaoxin/datasets/whiteboard/20220315/floor1/images_woPerson/IMG20220223165744.jpg'
    json_path = '/home/zhaoxin/datasets/whiteboard/20220315/floor1/jsons_labelme/IMG20220223165744.json'

    bg_img_path = '/data/zhaoxin_data/dataset/human/cocoPerson/images/val2017/000000000885.jpg'
    person_img_path = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/Supervisely_Person_Dataset/ds1/img/bodybuilder-weight-training-stress-38630.png'
    person_mask_path = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/mask/ds1/bodybuilder-weight-training-stress-38630.png'
    pts = get_wb(json_path)
    img = cv2.imread(img_path)
    # h, w = img.shape[:2]
    # mask = gen_mask(h, w, pts)
    warped_img = align_wb(img, pts)
    cv2.imwrite('projects/whiteBoardSeg/results/tmp/img.jpg', warped_img)
    # cv2.imwrite('projects/whiteBoardSeg/results/tmp/mask.jpg', warped_mask)

    patch_img, patch_mask = mix_wb(
        bg_path=bg_img_path,
        person_img_path=person_img_path,
        person_mask_path=person_mask_path,
        wb_img=warped_img)
    cv2.imwrite('projects/whiteBoardSeg/results/tmp/patch_img.jpg', patch_img)
    cv2.imwrite('projects/whiteBoardSeg/results/tmp/patch_mask.jpg',
                patch_mask * 255)


def syn_wb_text(img_wb, img_txt_paths):
    num_txt = np.random.randint(5, 20)
    img_wb_h, img_wb_w = img_wb.shape[:2]
    for i in range(num_txt):
        img_txt_path = random.choice(img_txt_paths)
        img_txt = cv2.imread(img_txt_path)
        h, w = img_txt.shape[:2]
        tl_y = np.random.randint(img_wb_h // 20, img_wb_h - h - 1)
        if w > img_wb_w:
            tl_x = 0
            img_txt = img_txt[:, :img_wb_w]
            h, w = img_txt.shape[:2]
        else:
            tl_x = np.random.randint(img_wb_w // 20, img_wb_w - w - 1)
        mask_txt = np.ones_like(img_txt) * 255
        img_wb = cv2.seamlessClone(img_txt, img_wb, mask_txt,
                                   (tl_x + w // 2, tl_y + h // 2),
                                   cv2.MIXED_CLONE)
    return img_wb


def syn_random_draw(img_wb):
    colors = np.random.randint(0, 255, (10000, 3))
    img_h, img_w = img_wb.shape[:2]
    random_img = np.ones_like(img_wb) * 255
    # 随机画线
    num_draw = np.random.randint(2, 10)
    for i in range(num_draw):
        pt1 = (np.random.randint(0, img_w), np.random.randint(0, img_h))
        pt2 = (np.random.randint(0, img_w), np.random.randint(0, img_h))
        thickness = np.random.randint(1, 10)
        color_index = np.random.randint(0, 10000)
        random_img = cv2.line(
            random_img,
            pt1=pt1,
            pt2=pt2,
            color=tuple(colors[color_index].tolist()),
            thickness=thickness)
    # 随机画矩形
    num_draw = np.random.randint(2, 10)
    for i in range(num_draw):
        pt1 = (np.random.randint(0, img_w), np.random.randint(0, img_h))
        pt2 = (np.random.randint(0, img_w), np.random.randint(0, img_h))
        thickness = np.random.randint(1, 10)
        color_index = np.random.randint(0, 10000)
        random_img = cv2.rectangle(
            random_img,
            pt1=pt1,
            pt2=pt2,
            color=tuple(colors[color_index].tolist()),
            thickness=thickness)
    # 随机画圆
    num_draw = np.random.randint(2, 10)
    for i in range(num_draw):
        center = (np.random.randint(0, img_w), np.random.randint(0, img_h))
        radius = np.random.randint(10, min(img_h, img_w) // 2)
        thickness = np.random.randint(1, 10)
        color_index = np.random.randint(0, 10000)
        random_img = cv2.circle(
            random_img,
            center=center,
            radius=radius,
            color=tuple(colors[color_index].tolist()),
            thickness=thickness)
    # mask1 = random_img[:, :, 0:1] != 255
    # mask2 = random_img[:, :, 1:2] != 255
    # mask3 = random_img[:, :, 2:3] != 255
    # mask = mask1 & mask2 & mask3

    # mask = np.tile(mask, (1, 1, 3)).astype(np.uint8) * 255
    # cv2.imwrite('projects/whiteBoardSeg/results/tmp/tmp.jpg', mask)
    mask = np.ones_like(random_img) * 255
    img_wb = cv2.seamlessClone(random_img, img_wb, mask,
                               (img_w // 2, img_h // 2), cv2.MIXED_CLONE)
    return img_wb


def gen_mix_wb():
    bg_dir = '/home/zhaoxin/datasets/cocostuff_10k/images/'
    wb_dir = '/home/zhaoxin/datasets/whiteboard/20220315/floor1/warped_imgs/'
    person_img_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/instance/imgs/'
    person_mask_dir = '/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/instance/masks'
    txt_img_dir = '/home/zhaoxin/workspace/text_renderer/output/wb_20000_color/default/'
    save_img_dir = '/home/zhaoxin/datasets/whiteboard/whiteBoard_seg/syn_wb_person_v4/imgs'
    save_mask_dir = '/home/zhaoxin/datasets/whiteboard/whiteBoard_seg/syn_wb_person_v4/masks'

    mmcv.mkdir_or_exist(save_img_dir)
    mmcv.mkdir_or_exist(save_mask_dir)

    bg_img_paths = glob(os.path.join(bg_dir, '*'))
    wb_img_paths = glob(os.path.join(wb_dir, '*'))
    txt_img_paths = glob(os.path.join(txt_img_dir, '*jpg'))
    person_names = os.listdir(person_img_dir)

    transform = albu.Compose([
        albu.HorizontalFlip(p=0.5),
        albu.VerticalFlip(),
        albu.RandomBrightnessContrast(p=0.6),
    ])
    for i in tqdm(range(20000)):
        bg_path = random.choice(bg_img_paths)
        wb_path = random.choice(wb_img_paths)
        person_name = random.choice(person_names)
        person_img_path = os.path.join(person_img_dir, person_name)
        person_mask_path = os.path.join(person_mask_dir, person_name)
        warped_img = cv2.imread(wb_path)
        warped_img = syn_wb_text(warped_img, txt_img_paths)
        warped_img = syn_random_draw(warped_img)
        warped_img = cv2.cvtColor(warped_img, cv2.COLOR_BGR2RGB)
        warped_img = transform(image=warped_img)['image']
        warped_img = cv2.cvtColor(warped_img, cv2.COLOR_RGB2BGR)
        margin_ratio = np.random.randint(2, 30) / 100
        # margin_ratio = 4 / 100
        patch_img, patch_mask = mix_wb(
            bg_path=bg_path,
            person_img_path=person_img_path,
            person_mask_path=person_mask_path,
            wb_img=warped_img,
            margin_ratio=margin_ratio)
        assert patch_img.shape[:2] == patch_mask.shape
        cv2.imwrite(f'{save_img_dir}/{i}.png', patch_img)
        cv2.imwrite(f'{save_mask_dir}/{i}.png', patch_mask)


def gen_img_mask_file():
    data_dir = '/home/zhaoxin/datasets/whiteboard/whiteBoard_seg/syn_wb_person_v4/imgs'
    save_file = '/home/zhaoxin/datasets/whiteboard/whiteBoard_seg/syn_wb_person_v4/train_img_mask_list.txt'
    with open(save_file, 'w') as f:
        for name in os.listdir(data_dir):
            line = f'imgs/{name} masks/{name}\n'
            f.write(line)


def sh_seamlessClone():
    src_path = '/home/zhaoxin/workspace/text_renderer/output/wb2/default/00000053.jpg'
    dst_path = 'projects/whiteBoardSeg/results/tmp/img.jpg'
    img_src = cv2.imread(src_path)
    img_dst = cv2.imread(dst_path)
    mask_src = np.ones_like(img_src) * 255
    output1 = cv2.seamlessClone(img_src, img_dst, mask_src, (400, 30),
                                cv2.MIXED_CLONE)
    cv2.imwrite(
        'projects/whiteBoardSeg/results/eamlessclone/eamlessClone2.jpg',
        output1)


if __name__ == "__main__":
    gen_aligned_wbs()
    # gen_person_instances()
    # gen_mix_wb()
    # gen_img_mask_file()

    # sh_seamlessClone()