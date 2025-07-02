from data_process import cablejson2mask
import os
import cv2
from src.predict import Predictor
from glob import glob
import json
import numpy as np
import random
import xml.etree.ElementTree as ET

colors = [(0,0,255), (255,0,0), (0,255,0), (255,255,0), (128,0,0), (128,128,128), (128,128,0), (128,0,128),\
            (0,128,0), (0,0,128), (0,128,128), (60,60,122), (30,30,30), (90,90,90), (220,220,220)]
name_dict = {
'0': 'JYZ_ZC',
'1': 'GLKG',
'2': 'ZSKG',
'3': 'TM',
'4': 'BYQ',
'5': 'DLSRDQ',
'6': 'GANTA',
'7': 'GANTOU',
'8': 'TATOU',
'9': 'NX',
'10': 'JYZ_XS',
'11': 'GHP',
'12': 'SMCG',
'13': 'BLQ',
'14': 'DAOXIAN'
}
def draw_bboxs(img, result,colors,cls_names):
    for i in range(len(result)):
        bboxes = result[i]
        for bbox in bboxes:
            cv2.rectangle(img, (int(bbox[0]), int(bbox[1])), \
                (int(bbox[2]), int(bbox[3])), colors[i], 4)
            cv2.putText(img, cls_names[i], (int(bbox[0]), int(bbox[1])),fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=colors[i],
                        thickness=4)
    return img

def extract_diaoxian_bndboxes(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    diaoxian_bndboxes = []
    
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name == 'DAOXIAN':
            bndbox = obj.find('bndbox')
            # bbox = {
            #     'xmin': int(bndbox.find('xmin').text),
            #     'ymin': int(bndbox.find('ymin').text),
            #     'xmax': int(bndbox.find('xmax').text),
            #     'ymax': int(bndbox.find('ymax').text)
            # }
            x1 = int(bndbox.find('xmin').text)
            y1 = int(bndbox.find('ymin').text)
            x2 = int(bndbox.find('xmax').text)
            y2 = int(bndbox.find('ymax').text)
            diaoxian_bndboxes.append([x1,y1,x2,y2])
    
    return diaoxian_bndboxes

def gen_cable_img_mask():
    LINE_W = 25
    # data_folder = '/data/zhaoxin_data/dataset/Cable/peiWang/imgs'
    json_folder = '/data/zhaoxin_data/dataset/Cable/peiWang/jsons'
    xml_folder = '/data/zhaoxin_data/dataset/Cable/peiWang/xml_orig_renamed_v4.1.0'
    json_paths = glob(os.path.join(json_folder, '*/*json'))
    
    save_patch_img_folder = '/data/zhaoxin_data/dataset/Cable/peiWang/patch/imgs'
    save_patch_mask_folder = '/data/zhaoxin_data/dataset/Cable/peiWang/patch/masks'
    save_patch_vis_folder = '/data/zhaoxin_data/dataset/Cable/peiWang/patch/vis'
    
    # config_f = '/home/zhaoxin/workspace/airiacv_predict/projects/project_peiWang/config_yolov8_autoinspection.py'
    # det_predictor = Predictor(config_f)
    
    
    for json_path in json_paths:
        with open(json_path,'r') as f:
            data = json.load(f)
        # if '江北新区_10kV永锦路线三二支线_009_DJI_0864_W' not in json_path: continue
            
        if '\\' in data['imagePath']:
            split_char = '\\'
        else:
            # raise Exception()
            # import pdb;pdb.set_trace()   
            split_char = '/' 
        img_name = os.path.splitext(data['imagePath'])[0].split(split_char)[-1]
        xml_name = img_name+'.xml'
        xml_path = os.path.join(xml_folder,xml_name)
        cable_boxes = extract_diaoxian_bndboxes(xml_path)
        
        
        img_name = img_name.replace(' ','_')
        img_h,img_w = data['imageHeight'],data['imageWidth']
        mask = cablejson2mask(json_path=json_path,mask_path=None,LINE_W=LINE_W)
        # img_path = os.path.join(data_folder,img_name)
        img_path = json_path[:-5].replace('json','img')+'.JPG'
        img = cv2.imread(img_path)
        img_h,img_w = img.shape[:2]
        # result = det_predictor(img)[0]
        
        # cable_boxes = result[14]
        for idx, box in enumerate(cable_boxes):
            x1,y1,x2,y2 = box
            # x1,y1,x2,y2,prob = box
            x1 = max(x1,0)
            y1 = max(y1,0)
            x2 = min(x2,img_w)
            y2 = min(y2,img_h)
            
            cable_img = img[int(y1):int(y2),int(x1):int(x2)]
            cable_mask = mask[int(y1):int(y2),int(x1):int(x2)]
            
            indices_list = np.where(cable_mask!=0)
            if len(indices_list[0])==0 or len(indices_list[1])==0: continue
            if np.max(indices_list[0])-np.min(indices_list[0])<cable_mask.shape[0]/3: continue
            if np.max(indices_list[1])-np.min(indices_list[1])<cable_mask.shape[1]/3: continue
            cv2.imwrite(os.path.join(save_patch_img_folder,img_name+f'_{idx}.png'),cable_img)
            cv2.imwrite(os.path.join(save_patch_mask_folder,img_name+f'_{idx}.png'),cable_mask)
            
            # vis mask on img
            cable_vis_mask = np.zeros_like(cable_img)
            cable_vis_mask[cable_mask==1] = (0,0,255)
            cable_img = cv2.addWeighted(cable_img,0.5,cable_vis_mask,0.5,0)
            cv2.imwrite(os.path.join(save_patch_vis_folder,img_name+f'_{idx}.png'),cable_img)
            
            # debug
        #     img[int(y1):int(y2),int(x1):int(x2)] = cable_img
        #     cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 8)
        # cv2.imwrite(os.path.join(save_patch_img_folder,os.path.basename(img_path)),img)

def gen_train_val_file():
    train_txt = "/data/zhaoxin_data/dataset/Cable/peiWang/patch/train.txt"
    val_txt = "/data/zhaoxin_data/dataset/Cable/peiWang/patch/val.txt"

    mask_folder = "/data/zhaoxin_data/dataset/Cable/peiWang/patch/masks"
    img_names = os.listdir(mask_folder)
    num_imgs = len(img_names)
    train_f = open(train_txt, 'w')
    val_f = open(val_txt, 'w')
    # indices = np.random.choice(num_imgs,replace=False)
    # json_names = json_names[indices]
    random.shuffle(img_names)
    
    for i,img_name in enumerate(img_names):
        line = f'imgs/{img_name} masks/{img_name}\n'
        if i<0.75*num_imgs:
            train_f.write(line)
        else:
            val_f.write(line)
    train_f.close()
    val_f.close()

def det_cable():
    config_f = '/home/zhaoxin/workspace/airiacv_predict/projects/project_peiWang/config_yolov8_autoinspection.py'
    det_predictor = Predictor(config_f)
    
    img_path = 'projects/cableSeg/data/DJI/DJI_0404.JPG'
    save_patch_folder = 'projects/cableSeg/data/cable_patches'
    
    img = cv2.imread(img_path)
    img_h,img_w = img.shape[:2]
    result = det_predictor(img)[0]
        
    cable_boxes = result[14]
    for idx, box in enumerate(cable_boxes):
        # x1,y1,x2,y2 = box
        x1,y1,x2,y2,prob = box
        x1 = max(x1,0)
        y1 = max(y1,0)
        x2 = min(x2,img_w)
        y2 = min(y2,img_h)
        
        cable_img = img[int(y1):int(y2),int(x1):int(x2)]
    
        cv2.imwrite(os.path.join(save_patch_folder,f'DJI_0404_{idx}.png'),cable_img)

if __name__ == "__main__":
    # gen_cable_img_mask()
    # gen_train_val_file()
    det_cable()