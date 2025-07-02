import os
import json
import cv2
import numpy as np
import random

def cablejson2mask(json_path,mask_path=None,LINE_W=30):
    """将labelme导线标注结果转换为mask

    Args:
        json_path (_type_): _description_
        mask_path (_type_, optional): _description_. Defaults to None.
        LINE_W (int, optional): _description_. Defaults to 30.
        LINE_NAME (str, optional): _description_. Defaults to 'line'.

    Returns:
        mask: 导线mask, 导线位置为1, 其他位置为0
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    shapes = data['shapes']
    h,w = data['imageHeight'],data['imageWidth']
    mask = np.zeros((h,w),dtype=np.uint8)
    # img = cv2.imread(img_path)
    for shape in shapes:
        # if shape['shape_type']!='linestrip':
        #     continue
        pts = np.asarray(shape['points'],dtype=np.int32)
        for i in range(len(pts)-1):
            cv2.line(mask,pts[i],pts[i+1],(1,1,1),LINE_W,cv2.LINE_AA)
    
    if mask_path is not None:
        cv2.imwrite(mask_path,mask)
    
    return mask

def gen_train_val_file():
    train_txt = "/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/cable_patch_data/train.txt"
    val_txt = "/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/cable_patch_data/val.txt"

    mask_folder = "/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/cable_patch_data/masks"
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

def deprecated_grabcut_cable():
    """将导线从源图片中抠出来
    """
    img_path = 'projects/cableSeg/data/set0/江北新区_10kV路范线任九支线_001_DJI_0420_W.JPG'
    json_path = 'projects/cableSeg/data/set0/江北新区_10kV路范线任九支线_001_DJI_0420_W.json'
    mask = json2mask(json_path,None,LINE_W=3,LINE_NAME='line')
    img = cv2.imread(img_path)
    
    bgdModel = np.zeros((1,65),np.float64)
    fgdModel = np.zeros((1,65),np.float64)
    mask, bgdModel, fgdModel = cv2.grabCut(img,mask,None,bgdModel,fgdModel,5,cv2.GC_INIT_WITH_MASK)
    mask = np.where((mask==2)|(mask==0),0,1).astype('uint8')
    mask = np.tile(mask[:,:,np.newaxis],(1,1,3))
    mask[...,2] *= 255
    res = 0.5*img + 0.5*mask
    # img = img*mask[:,:,np.newaxis]
    cv2.imwrite('projects/cableSeg/results/tmp.jpg',res)

def deprecated_crop_cable():
    """尝试标注导线精准mask然后合成导线，发现有点一眼假，未继续合成
    """
    img_path = 'projects/cableSeg/data/set1_cableBoundary/江北新区_10kV永锦路线主线_014_DJI_0912_W.JPG'
    json_path = 'projects/cableSeg/data/set1_cableBoundary/江北新区_10kV永锦路线主线_014_DJI_0912_W.json'
    img = cv2.imread(img_path)
    with open(json_path, 'r') as f:
        data = json.load(f)
    img_h,img_w = img.shape[:2]
    mask = np.zeros_like(img)
    for shape in data['shapes']:
        points = np.asarray(shape['points'],dtype=np.int32)
        pts = points.reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], color=(255,255,255))
    
    cv2.imwrite('projects/cableSeg/results/mask.jpg',mask)
    
    cable_centers = []
    for row in range(img_h):
        non_zero_indices = np.where(mask[row, :, 0] != 0)[0]
        if len(non_zero_indices) == 0: continue
        average_col = int(np.mean(non_zero_indices))
        cable_centers.append([average_col,row])
    
    bg_img = cv2.imread('projects/cableSeg/data/set1_cableBoundary/江北新区_10kV永锦路线主线_020_DJI_0043_W.JPG')
    bg_img_h,bg_img_w = bg_img.shape[:2]
    for i in range(20):
        while True:
            indices = np.arange(len(cable_centers))
            np.random.shuffle(indices)
            # print(indices[0])
            center = cable_centers[indices[0]]
            if center[1]<img_w*0.5:
                continue
            non_zero_indices = np.where(mask[center[1], :, 0] != 0)[0]
            
            box_w = (max(non_zero_indices)-min(non_zero_indices))*2
            box_h = box_w*3
            min_y = max(0,center[1]-box_h//2)
            max_y = min(img_h,center[1]+box_h//2)
            min_x = max(0,center[0]-box_w//2)
            max_x = min(img_w,center[0]+box_w//2)
            patch_mask = mask[min_y:max_y,min_x:max_x]
            patch_img = img[min_y:max_y,min_x:max_x]
            
            patch_h,patch_w = patch_img.shape[:2]
            
            bg_center_x = np.random.randint(patch_w//2,bg_img_w-(patch_w-patch_w//2))
            bg_center_y = np.random.randint(patch_h//2,bg_img_h-(patch_h-patch_h//2))
            min_y = bg_center_y-patch_h//2
            max_y = bg_center_y+patch_h-patch_h//2
            min_x = bg_center_x-patch_w//2
            max_x = bg_center_x+patch_w-patch_w//2
            patch_bg = bg_img[min_y:max_y,min_x:max_x]
            patch_bg[patch_mask==255] = patch_img[patch_mask==255]
            break
        
        # bg_img[mask==255] = img[mask==255]
        cv2.imwrite(f'projects/cableSeg/results/patch/{i}.jpg',patch_bg)


def regen_cable_dataset():
    """依据TTPLA数据集中新增导线框标注，裁剪出导线图片块，然后构造导线分割数据集
    """
    img_folder = '/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/imgs'
    json_folder = '/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/jsons'
    save_mask_folder = '/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/cable_patch_data/masks'
    save_img_patch_folder = '/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/cable_patch_data/imgs'
    LINE_NAME = 'cable'
    LINE_W = 10
    
    cnt = 0
    for json_name in os.listdir(json_folder):
        json_path = os.path.join(json_folder,json_name)
        img_name = json_name[:-5]
        
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        shapes = data['shapes']
        h,w = data['imageHeight'],data['imageWidth']
        mask = np.zeros((h,w),dtype=np.uint8)
        
        for shape in shapes:
            if shape['label']!=LINE_NAME or shape['shape_type']!='polygon':
                continue
            points = np.asarray(shape['points'],dtype=np.int32)
            pts = points.reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], color=(1,1,1))
        
        img_path = os.path.join(img_folder,data['imagePath'])
        img = cv2.imread(img_path)
        
        cnt+=1
        print(cnt)
        
        idx=0
        for shape in shapes:
            if shape['label']==LINE_NAME and shape['shape_type']=='rectangle':
                points = shape['points']
                points = np.asarray(points,dtype=np.int32)
                img_patch  = img[points[0,1]:points[1,1], points[0,0]:points[1,0]]
                mask_patch  = mask[points[0,1]:points[1,1], points[0,0]:points[1,0]]
                
                save_patch_path = os.path.join(save_img_patch_folder,f'{img_name}_{idx}.png')
                save_mask_path = os.path.join(save_mask_folder, f'{img_name}_{idx}.png')
                
                # img_patch[mask_patch==255] = (0,0,255)
                patch_h,patch_w = img_patch.shape[:2]
                if patch_h<patch_w:
                    # 旋转图片90度
                    img_patch = np.rot90(img_patch)
                    mask_patch = np.rot90(mask_patch)
                
                cv2.imwrite(save_patch_path,img_patch)
                cv2.imwrite(save_mask_path,mask_patch)
                
                idx+=1

if __name__ == '__main__':
    # json2mask()
    # TTPLA2mask()
    # gen_train_val_file()
    regen_cable_dataset()