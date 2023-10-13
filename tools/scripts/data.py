from glob import glob
import os
import mmcv


def count_labelme_classes():
    '''
    统计labelme中所有分割类别
    '''
    json_folder = '/home/zhaoxin/datasets/project_aerial_images/project_guangDongDianLiYuan/segmentation/building_road/train'
    jsons = glob(os.path.join(json_folder, '*json'))
    class_dict = {}
    for json_path in jsons:
        data = mmcv.load(json_path)
        for shape in data['shapes']:
            if shape['shape_type'] != 'polygon': continue
            label = shape['label']
            if label in class_dict:
                class_dict[label] += 1
            else:
                class_dict[label] = 1
    print(class_dict)


if __name__ == "__main__":
    count_labelme_classes()