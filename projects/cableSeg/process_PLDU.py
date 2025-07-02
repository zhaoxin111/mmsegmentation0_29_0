import os
import cv2
import numpy as np
import shutil
from glob import glob

def find_intersections(p1, p2, width, height):
    # Unpack points
    x1, y1 = p1
    x2, y2 = p2
    
    # Calculate slope (m) and intercept (b)
    if x2 != x1:
        m = (y2 - y1) / (x2 - x1)
        b = y1 - m * x1
    else:
        m = None
        b = None
    
    # Function to find intersection with vertical line x = c
    def intersect_vertical(x):
        if m is not None:
            y = m * x + b
            if 0 <= y <= height:
                return (x, y)
        return None
    
    # Function to find intersection with horizontal line y = c
    def intersect_horizontal(y):
        if m is not None:
            x = (y - b) / m
            if 0 <= x <= width:
                return (x, y)
        else:
            if y1 == y2 and y1 == y:
                return (x1, y)  # The line is horizontal and on the edge
        return None
    
    # Intersections with the four edges of the image
    intersections = []
    
    # Left edge (x = 0)
    left_intersection = intersect_vertical(0)
    if left_intersection:
        intersections.append(left_intersection)
    
    # Right edge (x = width)
    right_intersection = intersect_vertical(width)
    if right_intersection:
        intersections.append(right_intersection)
    
    # Top edge (y = 0)
    top_intersection = intersect_horizontal(0)
    if top_intersection:
        intersections.append(top_intersection)
    
    # Bottom edge (y = height)
    bottom_intersection = intersect_horizontal(height)
    if bottom_intersection:
        intersections.append(bottom_intersection)
    
    return intersections
def regen_mask():
    """PLDU数据集gt只提供了线的边缘,需要生成mask"""
    # img_path = '/data/zhaoxin_data/dataset/Cable/PLDU Dataset/train/aug_data/0.0_0/3.jpg'
    # mask_path = '/data/zhaoxin_data/dataset/Cable/PLDU Dataset/train/aug_gt/0.0_0/3.png'
    img_folder = '/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/train/aug_data/0.0_0/'
    mask_folder = '/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/train/aug_gt/0.0_0/'
    vis_folder = '/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/cable_mask/train_mask_vis'
    
    for img_name in os.listdir(img_folder):
        img_path = os.path.join(img_folder,img_name)
        mask_path = os.path.join(mask_folder,img_name.replace('jpg','png'))
        save_path = os.path.join(vis_folder,img_name.replace('jpg','png'))
        
        img  = cv2.imread(img_path)
        mask = cv2.imread(mask_path,cv2.IMREAD_GRAYSCALE)
        
        h,w = mask.shape[:2]
        
        min_y = int(h*0.45)
        max_y = int(h*0.55)
        valid = True
        
        while True:
            if min_y>h/2:
                valid = False
                break
            indices_up = np.where(mask[min_y]>100)[0]
            if len(indices_up)%2!=0:
                min_y += 1
                continue
            else:
                break
        while True:
            if max_y>h-1:
                valid = False
                break
            indices_down = np.where(mask[max_y]>100)[0]
            if len(indices_down)%2!=0:
                max_y += 1
                continue
            else:
                break
        if valid:
            line_pt1 = np.asarray(indices_up).reshape((-1,2)).mean(axis=1)
            line_pt2 = np.asarray(indices_down).reshape((-1,2)).mean(axis=1)
            
            for x1,x2 in zip(line_pt1,line_pt2):
                intersections = find_intersections((int(x1),min_y), (int(x2),max_y), w, h)
                if len(intersections)!=2:
                    continue
                cv2.line(img,(int(intersections[0][0]),int(intersections[0][1])),(int(intersections[1][0]),int(intersections[1][1])),(0,0,255),3)
            cv2.imwrite(save_path,img)
    
def collect_valid_imgpair():
    img_folder = '/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/train/aug_data/0.0_0/'
    mask_folder = '/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/train/aug_gt/0.0_0/'
    vis_folder = '/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/cable_mask/train_mask_vis'

    new_img_folder = '/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/train/valid_train_imgMask'
    for img_name in os.listdir(img_folder):
        img_path = os.path.join(img_folder,img_name)
        mask_path = os.path.join(mask_folder,img_name.replace('jpg','png'))
        save_path = os.path.join(vis_folder,img_name.replace('jpg','png'))
        
        if not os.path.exists(save_path): continue
        
        
        img  = cv2.imread(img_path)
        mask = cv2.imread(mask_path,cv2.IMREAD_GRAYSCALE)
        
        h,w = mask.shape[:2]
        
        min_y = int(h*0.45)
        max_y = int(h*0.55)
        valid = True
        
        while True:
            if min_y>h/2:
                valid = False
                break
            indices_up = np.where(mask[min_y]>100)[0]
            if len(indices_up)%2!=0:
                min_y += 1
                continue
            else:
                break
        while True:
            if max_y>h-1:
                valid = False
                break
            indices_down = np.where(mask[max_y]>100)[0]
            if len(indices_down)%2!=0:
                max_y += 1
                continue
            else:
                break
        if valid:
            shutil.copyfile(img_path,os.path.join(new_img_folder,img_name))
            line_pt1 = np.asarray(indices_up).reshape((-1,2)).mean(axis=1)
            line_pt2 = np.asarray(indices_down).reshape((-1,2)).mean(axis=1)
            
            new_mask = np.zeros_like(mask)
            for x1,x2 in zip(line_pt1,line_pt2):
                intersections = find_intersections((int(x1),min_y), (int(x2),max_y), w, h)
                if len(intersections)!=2:
                    continue
                cv2.line(new_mask,(int(intersections[0][0]),int(intersections[0][1])),(int(intersections[1][0]),int(intersections[1][1])),(1,1,1),9,cv2.LINE_AA)
            cv2.imwrite(os.path.join(new_img_folder,img_name.replace('jpg','png')),new_mask)

def gen_train_file():
    txt_file = '/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/train/valid_train_imgMask.txt'
    data_folder = '/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/train/valid_train_imgMask'
    img_paths = glob(os.path.join(data_folder,'*.jpg'))
    txt_f = open(txt_file,'w')
    for img_f in img_paths:
        mask_f = img_f.replace('jpg','png')
        txt_f.write(f'{img_f} {mask_f}\n')
    txt_f.close()

if __name__ == '__main__':
    # regen_mask()
    collect_valid_imgpair()
    gen_train_file()