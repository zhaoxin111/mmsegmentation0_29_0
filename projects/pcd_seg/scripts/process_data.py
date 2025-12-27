import os
import random
import numpy as np
import mmcv
from glob import glob
import multiprocessing
import pdb
import shutil
from mmseg.datasets.builder import build_dataset
from mmcv import Config
import cv2
from ransac_plane import project_5D, get_min_z, RANSAC_Plane
import math
from tqdm import tqdm
# from scipy.spatial.transform import Rotation


def gen_val_file():
    val_file = 'projects/pcd_seg/dataset/4cls/4channels/pcd6_val_filenames.txt'
    imgs = os.listdir(
        '/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pseudo_data/4cls/4channels_part6/imgs'
    )
    random.shuffle(imgs)
    num_imgs = len(imgs)
    f = open(val_file, 'w')
    for i in range(int(num_imgs * 0.25)):
        # filename = os.path.splitext(imgs[i])[0]
        filename = imgs[i]
        f.write(f'{filename}\n')
    f.close()


def is_valid_pcd(
    pcd_file,
    cls2label={
        'bg': 0,
        'diaoWu': 1,
        "diaoBi": 2,
        'person': 3,
        'diaoSheng': 4,
        'qianYinSheng': 5
    }):
    pts = np.loadtxt(pcd_file)
    # diaobi visible
    label = pts[:, 3]
    diaobi_ratio = sum(label == cls2label['diaoBi']) / len(label)
    if diaobi_ratio < 0.08: return False
    return True


def gen_train_val_file():
    pcd_folder_list = [
        # '/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd4/lidar',
        # '/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd5/lidar',
        # '/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd5_part2/lidar',
        # '/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd6/lidar',
        # '/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd6_part2/lidar',
        # "/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/low_diaowu/lidar"
        # "/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd7/lidar"
        # "projects/pcd_seg/dataset/multiCrane"
        # "/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd8/lidar"
        "/workspace/3D/Crane_LiDAR_simulation/results/pcd/pcd11/lidar"
    ]
    pcd_paths = []
    for pcd_folder in pcd_folder_list:
        paths = glob(os.path.join(pcd_folder, '*'))
        pcd_paths.extend(paths)

    with multiprocessing.Pool(20) as pool:
        results = pool.map(is_valid_pcd, pcd_paths)
    
    pcd_paths = np.asarray(pcd_paths)
    results = np.asarray(results)
    pcd_paths = pcd_paths[results]
    print(len(pcd_paths))

    train_txt = "projects/pcd_seg/dataset/4cls/4channels/pcd11.txt"
    # val_txt = "projects/pcd_seg/dataset/4cls/4channels/pcd8_val.txt"
    train_f = open(train_txt, 'w')
    # val_f = open(val_txt, 'w')
    np.random.shuffle(pcd_paths)
    num_val = 0
    for pcd_path in pcd_paths:
        train_f.write(f'{pcd_path}\n')
        # if num_val > len(pcd_paths) * 0.99:
        #     train_f.write(f'{pcd_path}\n')
        # else:
        #     val_f.write(f'{pcd_path}\n')
        #     num_val += 1


def gen_train_file():
    train_txt = "projects/pcd_seg/dataset/4cls/4channels/pcd6_train.txt"
    img_dir = "/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pseudo_data/4cls/4channels_part6/imgs"

    train_f = open(train_txt, 'w')
    for img_name in os.listdir(img_dir):
        mask_name = img_name.replace('npy', 'png')
        line = f'imgs/{img_name} masks/{mask_name}\n'
        train_f.write(line)


def gen_train_val_file_ori():
    val_filename_file = 'projects/pcd_seg/dataset/4cls/4channels/val_filenames.txt'
    train_txt = "projects/pcd_seg/dataset/4cls/4channels/train.txt"
    val_txt = "projects/pcd_seg/dataset/4cls/4channels/val.txt"
    img_dir = "/home/zhaoxin/workspace/3D/Crane_LiDAR_simulation/results/pseudo_data/4cls/4channels/imgs"

    with open(val_filename_file, 'r') as f:
        val_img_name_list = [name[:-1] for name in f.readlines()]
    train_f = open(train_txt, 'w')
    val_f = open(val_txt, 'w')
    for img_name in os.listdir(img_dir):
        mask_name = img_name.replace('npy', 'png')
        line = f'imgs/{img_name} masks/{mask_name}\n'
        if img_name not in val_img_name_list:
            train_f.write(line)
        else:
            val_f.write(line)

def gen_livox_dataset():
    data_root = '/workspace/datasets/project_leser_eye/bohai_data/'
    pcd_paths = glob(os.path.join(data_root, '*/*/*/propagated_merged_labeled_pcd/*.txt'))

    pcd_file = 'projects/pcd_seg/dataset/4cls/4channels/livox_trainv1.txt'
    num_invalid = 0
    has_diaowu_list = []
    no_diaowu_list = []
    
    for pcd_path in pcd_paths:
        pcd = np.loadtxt(pcd_path)
        labels = pcd[:,3]
        if (labels==2).sum() < 60:
            print('no crane in', pcd_path)
            num_invalid += 1
            continue
        ground_coef_file = os.path.join(os.path.dirname(os.path.dirname(pcd_path)), 'ground_coefficients.txt')
        if not os.path.exists(ground_coef_file):
            print('no ground coef in', pcd_path)
            continue
        diaowu_mask = labels==4
        if diaowu_mask.sum() > 10:
            has_diaowu_list.append(pcd_path)
        else:
            no_diaowu_list.append(pcd_path)
        # f.write(f'{pcd_path}\n')
    num_diaowu = len(has_diaowu_list)
    np.random.shuffle(no_diaowu_list)
    np.random.shuffle(has_diaowu_list)
    

    with open(pcd_file, 'w') as f:
        for i in range(num_diaowu):
            f.write(f'{has_diaowu_list[i]}\n')
        # for i in range(int(num_diaowu*0.2)):
        #     f.write(f'{no_diaowu_list[i]}\n')
    print(f'num invalid: {num_invalid}')


def browse_dataset():
    colors_matrix = np.array([
        [255, 0, 0],  # 蓝色
        [0, 255, 0],  # 绿色
        [0, 0, 255],  # 红色
        [0, 255, 255],  # 黄色
        [128, 0, 128],  # 紫色
        [255, 255, 0]  # 青色
    ])

    config_path = 'projects/pcd_seg/configs/hrw18_fcn_occupancy.py'
    cfg = Config.fromfile(config_path)
    resolution = cfg.resolution
    dataset = build_dataset(cfg.data.train)
    # save_folder = 'work_dirs/pcd/occupancy_viewxz_exp1/train_masks'
    # shutil.rmtree(save_folder, ignore_errors=True)
    # mmcv.mkdir_or_exist(save_folder)

    cls_num = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    for idx in range(100):
        item = dataset[idx]
        mask = item['gt_semantic_seg'].data[0].numpy()


def count_classes():
    with open('projects/pcd_seg/dataset/4cls/4channels/pcd6_val.txt',
              'r') as f:
        pcd_files = [line.strip() for line in f.readlines()]
    cls_num = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    label_map_dict = {3: 0, 4: 3, 5: 4}
    for file in pcd_files:
        pcd = np.loadtxt(file)
        labels = pcd[:, 3]
        for key in label_map_dict.keys():
            labels[labels == key] = label_map_dict[key]
        pcd[:, 3] = labels
        items, counts = np.unique(pcd[:, 3], return_counts=True)
        for label, count in zip(items, counts):
            cls_num[label] += count
    total_counts = np.array(list(cls_num.values()))
    print(total_counts / np.sum(total_counts))


def test_rotate():
    pcd_path = 'projects/pcd_seg/dataset/test_livox/1bag/8_1.txt'
    from mmseg.datasets.pipelines.loading import get_rotation_mat, get_rotation_mat_x
    pcd = np.loadtxt(pcd_path)
    R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
    pcd[:, :3] = pcd[:, :3] @ R.T

    # R = get_rotation_mat_x(np.deg2rad(5))
    # pcd[:, :3] = pcd[:, :3] @ R.T
    np.savetxt('tmp.txt', pcd)


def get_non_ground_mask(n, pcd_np, distance_threshold=0.2):
    """
    获取点云中的非地面点索引
    计算每个点云到地面的距离，大于阈值的归为非地面点
    :param n: [a, b, c, d] 地面方程ax+by+cz+d=0的系数
    :param pcd_np: 预处理后的numpy格式的点云 (N * 3)
    :param distance_threshold: 点云距离地面的阈值 默认为0.2米，大于0.2米的认为是非地面点
    :return: pcd_np中非地面点的索引
    """
    mask = []
    for i, p in enumerate(pcd_np):
        # 空间中点到平面的距离
        distance_to_plane = abs(n[0] * p[0] + n[1] * p[1] + n[2] * p[2] +
                                n[3]) / math.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
        if distance_to_plane > distance_threshold:
            mask.append(i)

    return np.array(mask)


def get_non_ground_mask(n, pcd_np, distance_threshold=0.2):
    """
    获取点云中的非地面点索引
    计算每个点云到地面的距离，大于阈值的归为非地面点
    :param n: [a, b, c, d] 地面方程ax+by+cz+d=0的系数
    :param pcd_np: 预处理后的numpy格式的点云 (N * 3)
    :param distance_threshold: 点云距离地面的阈值 默认为0.2米，大于0.2米的认为是非地面点
    :return: pcd_np中非地面点的索引
    """
    mask = []
    for i, p in enumerate(pcd_np):
        # 空间中点到平面的距离
        distance_to_plane = abs(n[0] * p[0] + n[1] * p[1] + n[2] * p[2] +
                                n[3]) / math.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
        if distance_to_plane > distance_threshold:
            mask.append(i)

    return np.array(mask)


def process_AVIA_data():
    # 累积1秒点云,去地面点
    pcd_folder = 'projects/pcd_seg/dataset/test_livox/LIDAR_AVIA/20231118/202311181020_person_standing_on_lifting_objects'
    save_pcd_path = 'projects/pcd_seg/dataset/test_livox/LIDAR_AVIA/merged_noground/202311181020.txt'
    pcd_files = []
    for file in os.listdir(pcd_folder):
        pcd = np.loadtxt(os.path.join(pcd_folder, file))
        pcd = pcd[pcd[:, 0] > 2]
        pcd_files.append(pcd)
    pcd_np = np.concatenate(pcd_files, 0)

    # distances = np.linalg.norm(pcd_np[:, 0:3:2] - diaobi_pos[0:3:2], axis=1)
    # valid = distances < 20
    # pcd_np = pcd_np[valid]

    pcd_np_5D = project_5D(pcd_np, segment_step=5, bin_step=1)
    pcd_np_min_z = get_min_z(pcd_np_5D)
    fit_plane = RANSAC_Plane()
    eq, inliers = fit_plane.fit(pcd_np_min_z)
    mask = get_non_ground_mask(eq, pcd_np)
    pcd_np = pcd_np[mask]
    np.savetxt(
        save_pcd_path,
        pcd_np)


def count_xz_range():
    with open('projects/pcd_seg/dataset/4cls/4channels/pcd7_val.txt',
              'r') as f:
        lines = f.readlines()
    margin_list = []
    for file in lines[:100]:
        pcd = np.loadtxt(file[:-1])[:, :3]
        diaobi_end_idx = np.argmin(pcd[:, 1])
        diaobi_end_kp = pcd[diaobi_end_idx]
        # mask = np.linalg.norm(pcd[:, 0:3:2] - diaobi_end_kp[0:3:2], axis=1) < 20
        margin = pcd.max(0) - pcd.min(0)
        margin_list.append(margin)
    margin_np = np.array(margin_list)
    print(np.mean(margin_np, 0))


class QuaternionHandler:
    """
    四元数与旋转矩阵、欧拉角之间的转换
    """

    def __init__(self):
        pass

    # 已知 起始向量 最终向量，获取旋转的四元数
    # 要注意的要点：
    # 1. 算中心轴的方向：toVector 叉乘 fromVector
    # 2. 绕轴转的方向，以逆时针为正方向
    # 3. 四元数的组成 [Ux*sin(theta/2), Uy*sin(theta/2), Uz*sin(theta/2), cos(theta/2)]
    # 4. [Ux, Uy, Uz]必须是单位向量
    def getQuaternion(self, fromVector, toVector):
        fromVector = np.array(fromVector)
        fromVector_e = fromVector / np.linalg.norm(fromVector)

        toVector = np.array(toVector)
        toVector_e = toVector / np.linalg.norm(toVector)

        cross = np.cross(fromVector_e, toVector_e)

        cross_e = cross / np.linalg.norm(cross)

        dot = np.dot(fromVector_e, toVector_e)

        angle = math.acos(dot)

        if angle == 0 or angle == math.pi:
            print("两个向量处于一条直线")
            return False
        else:
            return [
                cross_e[0] * math.sin(angle / 2),
                cross_e[1] * math.sin(angle / 2),
                cross_e[2] * math.sin(angle / 2),
                math.cos(angle / 2)
            ]

    # 已知四元数，求欧拉角
    def getEuler(self, quaternion, model='zyx'):
        # model: 四元数与旋转矩阵之间的转换
        rotationClass = self.getRotationClass(quaternion)
        # euler = rotationClass.as_euler(model, degrees=False)
        euler = rotationClass.as_euler(model, degrees=True)
        return euler

    # 已知四元数，求旋转矩阵
    def getRotationClass(self, quaternion):
        rotation = Rotation.from_quat(quaternion)
        return rotation

    def getRotation(self, quaternion):
        rotationClass = self.getRotationClass(quaternion)
        return rotationClass.as_matrix()


def point_cloud_correction(n, pcd_np):
    """
    根据求得的地面方程进行点云校正，使地面在点云中处于水平
    :param n: [a, b, c, d] 地面方程ax+by+cz+d=0的系数
    :param pcd_np: 预处理后的numpy格式的点云 (N * 3)
    :return: 校正后的点云 corrected_point (N * 3) 和校正矩阵 r: 3*3旋转矩阵
    """
    q = QuaternionHandler()
    a, b, c = n[0], n[1], n[2]
    fromV = np.array([a, b, c])
    toV = np.array([0, 0, 1])  # 雷达点云的z轴

    Rq1 = q.getQuaternion(fromV, toV)
    r = q.getRotation(Rq1)
    # print('r: \n', r)

    corrected_point = np.matmul(r, pcd_np.T)
    corrected_point = corrected_point.T  # (N, 3)

    return corrected_point, r


def stitch_pcd():
    save_folder = 'projects/pcd_seg/results/corrected_pcd'
    with open('projects/pcd_seg/dataset/4cls/4channels/pcd7_train.txt',
              'r') as f:
        lines = f.readlines()
    pcd_paths = np.array([line.strip() for line in lines])
    for i in range(5000):

        sampled_indices = np.random.choice(len(pcd_paths), 4)
        sampled_paths = pcd_paths[sampled_indices]
        sampled_pcds = []
        for pcd_path in sampled_paths:
            pcd = np.loadtxt(pcd_path)
            pts = pcd[:, :3]
            labels = pcd[:, 3:4]
            diaobi_end_idx = np.argmin(pts[:, 1])
            diaobi_end_kp = pts[diaobi_end_idx]
            mask = np.linalg.norm(
                pts[:, 0:3:2] - diaobi_end_kp[0:3:2], axis=1) < 20
            pts = np.concatenate([pts, labels], 1)
            # pts = pts[mask]
            # labels = labels[mask]
            sampled_pcds.append(pcd[mask])
        sampled_pcds[1][:, 0] += 20
        sampled_pcds[2][:, 2] -= 20
        sampled_pcds[3][:, 0] += 20
        sampled_pcds[3][:, 2] -= 20
        sampled_pcds = np.concatenate(sampled_pcds, 0)
        save_path = os.path.join(save_folder, f'{i}.txt')
        np.savetxt(save_path, sampled_pcds)


def livox2camera():
    pcd_paths = glob('projects/pcd_seg/dataset/test_livox/LIDAR_AVIA/merged_noground/*')
    save_folder = 'projects/pcd_seg/dataset/test_livox/YZ_view/15degree/LIDAR_AVIA'
    mmcv.mkdir_or_exist(save_folder)
    fit_plane = RANSAC_Plane()
    for path in pcd_paths:
        pcd_np = np.loadtxt(path)

        pcd_np_5D = project_5D(pcd_np, segment_step=5, bin_step=1)
        pcd_np_min_z = get_min_z(pcd_np_5D)
        eq, inliers = fit_plane.fit(pcd_np_min_z)
        mask = get_non_ground_mask(eq, pcd_np)
        pcd = pcd_np[mask]

        R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
        pcd = pcd.dot(R.T)
        r_x = -np.pi / 12
        R = get_rotation_mat(axis='x', angles=[r_x])
        pcd[:, :3] = pcd[:, :3] @ R.T
        save_path = os.path.join(save_folder, os.path.basename(path))
        np.savetxt(save_path, pcd)

def livox2camera_deploy():
    pcd_paths = glob('projects/pcd_seg/dataset/test_livox/LIDAR_AVIA/merged_noground/*')
    save_folder = 'projects/pcd_seg/dataset/test_livox/livox_coord/LIDAR_AVIA'
    mmcv.mkdir_or_exist(save_folder)
    fit_plane = RANSAC_Plane()
    for path in pcd_paths:
        pcd_np = np.loadtxt(path)

        pcd_np_5D = project_5D(pcd_np, segment_step=5, bin_step=1)
        pcd_np_min_z = get_min_z(pcd_np_5D)
        eq, inliers = fit_plane.fit(pcd_np_min_z)
        mask = get_non_ground_mask(eq, pcd_np)
        pcd = pcd_np[mask]

        # R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
        # pcd = pcd.dot(R.T)
        # r_x = -np.pi / 12
        # R = get_rotation_mat(axis='x', angles=[r_x])
        # pcd[:, :3] = pcd[:, :3] @ R.T
        save_path = os.path.join(save_folder, os.path.basename(path))
        np.savetxt(save_path, pcd)



def rotate_val():
    save_folder = 'projects/pcd_seg/dataset/test_livox/YZ_view/pcd6_val'
    mmcv.mkdir_or_exist(save_folder)
    with open('projects/pcd_seg/dataset/4cls/4channels/pcd6_val.txt',
              'r') as f:
        lines = f.readlines()[:50]
    for line in lines:
        pcd = np.loadtxt(line.strip())
        r_x = -np.pi / 4
        R = get_rotation_mat(axis='x', angles=[r_x])
        pcd[:, :3] = pcd[:, :3] @ R.T
        save_path = os.path.join(save_folder, os.path.basename(line.strip()))
        np.savetxt(save_path, pcd)

def accumulate_pcds():
    pcd_folder = 'projects/pcd_seg/dataset/test_livox/LIDAR_AVIA/20231118/202311181020_person_standing_on_lifting_objects'
    save_pcd_path = 'projects/pcd_seg/dataset/test_livox/LIDAR_AVIA/merged_noground/202311181020.txt'
    pcd_paths = glob(os.path.join(pcd_folder,'*txt'))
    pcd_paths = pcd_paths[:10]
    pcd_list = []
    for path in pcd_paths:
        pcd = np.loadtxt(path)
        pcd_list.append(pcd)
    pcd_np = np.concatenate(pcd_list,0)
    np.savetxt(save_pcd_path,pcd_np)

def cam2livox(pcd):
    R1 = get_rotation_mat('x',np.pi/2)
    R2 = get_rotation_mat('z',np.pi/2)
    pcd[:,:3] =pcd[:,:3]@(R2@R1).T
    return pcd
def sample_pcd_center_data():
    pcd_paths = open("projects/pcd_seg/dataset/4cls/4channels/pcdMultiCrane_val.txt",'r').readlines()
    save_folder = '/home/zhaoxin/workspace/mmsegmentation/projects/pcd_seg/test_data/sample_test_data/multi_crane'
    
    # sample 300 samples from pcd_paths
    pcd_paths = np.random.choice(pcd_paths,300,replace=False)
    for pcd_path in pcd_paths:
        pcd_path = pcd_path.strip()
        pcd = np.loadtxt(pcd_path.strip())
        diaobi_pts = pcd[pcd[:, 3] == 2]
        diaobi_end_idx = np.argmin(diaobi_pts[:, 1])
        diaobi_end_kp = diaobi_pts[diaobi_end_idx]
        is_traing = True
        if is_traing:
            ymin = diaobi_end_kp[1] - np.random.uniform(-3, 3)
            ymax = max(diaobi_pts[1]) + np.random.uniform(0, 3)
            diaobi_center_noise = np.random.uniform(-6, 6, (3, ))
            r = np.random.uniform(15,30)
        else:

            ymin = diaobi_end_kp[1]
            ymax = max(diaobi_pts[1])
            diaobi_center_noise = 0
            r = 20
        diaobi_center = np.mean(diaobi_pts[:, :3], axis=0) + diaobi_center_noise
        diaobi_center= np.pad(diaobi_center,(0,1),mode='constant',constant_values=0)
        all_pcd =np.concatenate([pcd,diaobi_center.reshape(1,4)],0)
        pcd_livox = cam2livox(all_pcd)
        save_path = os.path.join(save_folder, os.path.basename(pcd_path))
        np.savetxt(save_path,pcd_livox)
        
def analyze_diaowu():
    from collections import defaultdict
    pcd_path1 = 'projects/pcd_seg/dataset/4cls/4channels/livox_trainv1.txt'
    with open(pcd_path1,'r') as f:
        lines = f.readlines()
    num_no_diaowu = 0
    num_min_diaowu = 0

    status_dict = defaultdict(dict)
    for line in tqdm(lines):
        line = line.strip()
        pcd = np.loadtxt(line)
        diaowu_pts = pcd[pcd[:, 3] == 4]
        num_pts = len(diaowu_pts)
        bag_name = '/'.join(line.split('/')[-5:-2])
        if num_pts == 0:
            num_no_diaowu += 1
            cur_num = status_dict[bag_name].get('num_no_diaowu',0)
            status_dict[bag_name]['num_no_diaowu'] = cur_num + 1
        elif num_pts < 50:
            num_min_diaowu += 1
            cur_num = status_dict[bag_name].get('num_min_diaowu',0)
            status_dict[bag_name]['num_min_diaowu'] = cur_num + 1
        cur_num = status_dict[bag_name].get('num_files',0)
        status_dict[bag_name]['num_files'] = cur_num + 1
    print(f'num_no_diaowu: {num_no_diaowu}')
    print(f'num_min_diaowu: {num_min_diaowu}')

    for bag_name in status_dict.keys():
        num_no_diaowu = status_dict[bag_name].get('num_no_diaowu', 0)
        num_min_diaowu = status_dict[bag_name].get('num_min_diaowu', 0)
        num_files = status_dict[bag_name].get('num_files', 0)
        if num_no_diaowu / num_files > 0.5 or num_min_diaowu / num_files > 0.5:
            print(f'bag_name: {bag_name}',end=' ')
            print(f'num_files: {num_files}',end=' ')
            print(f'num_no_diaowu: {num_no_diaowu}',end=' ')
            print(f'num_min_diaowu: {num_min_diaowu}')

def delete_folders_with_name(parent_folder, target_folder_name):
        """
        删除指定父文件夹下所有指定名称的文件夹
        
        Args:
            parent_folder: 要搜索的父文件夹路径
            target_folder_name: 要删除的文件夹名称
        """
        deleted_count = 0
        
        # 遍历父文件夹
        for root, dirs, files in os.walk(parent_folder, topdown=False):
            for dir_name in dirs:
                if dir_name == target_folder_name:
                    folder_path = os.path.join(root, dir_name)
                    try:
                        shutil.rmtree(folder_path)  # 删除文件夹及其所有内容
                        print(f"已删除: {folder_path}")
                        deleted_count += 1
                    except Exception as e:
                        print(f"删除失败 {folder_path}: {e}")
        
        print(f"总共删除了 {deleted_count} 个 '{target_folder_name}' 文件夹")

if __name__ == "__main__":
    # gen_train_val_file()
    gen_livox_dataset()
    # browse_dataset()
    # count_classes()
    # test_rotate()
    # process_AVIA_data()
    # count_xz_range()
    # stitch_pcd()
    # livox2camera()
    # rotate_val()

    # accumulate_pcds()

    # livox2camera_deploy()
    # sample_pcd_center_data()

    # analyze_diaowu()

    # data_root = '/workspace/datasets/project_leser_eye/bohai_data'
    # delete_folders_with_name(data_root,'propagated_merged_labeled_pcd')
    
