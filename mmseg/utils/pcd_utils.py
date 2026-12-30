import numpy as np
import os
import json
import itertools

def create_look_at_matrix(position, target, world_up=[0,1,0]):
    """
    根据位置、目标和全局上方向，为 RDF (Right, Down, Forward) 坐标系
    构建一个姿态矩阵（旋转矩阵）。

    Args:
        position (np.ndarray): 物体/雷达的位置。
        target (np.ndarray): 观察目标的位置。
        world_up (np.ndarray): 全局的上方向向量 (e.g., [0, 1, 0] for Y-up world).

    Returns:
        np.ndarray: 3x3 的旋转矩阵，代表了物体的 RDF 姿态。
    """
    position = np.asarray(position, dtype=float)
    target = np.asarray(target, dtype=float)
    world_up = np.asarray(world_up, dtype=float)

    # 1. 计算 Forward 轴 (Z-axis)
    z_axis_forward = target - position
    # 处理位置和目标点重合的边缘情况
    if np.linalg.norm(z_axis_forward) < 1e-6:
        return np.identity(3) # 返回单位矩阵，表示无特定朝向
    z_axis_forward = z_axis_forward / np.linalg.norm(z_axis_forward)

    # 2. 计算 Right 轴 (X-axis)
    x_axis_right = np.cross(world_up, z_axis_forward)
    # 处理当 'forward' 和 'world_up' 平行时的边缘情况 (万向节死锁)
    if np.linalg.norm(x_axis_right) < 1e-6:
        # 当雷达直视世界坐标系的正上方或正下方时，
        # world_up 不能用于定义 "Right"。
        # 我们使用一个备用参考，例如世界坐标系的X轴 [1, 0, 0]。
        # 注意：这里的备用参考选择会影响看向正上方时的“航向”
        alternative_ref = np.array([1, 0, 0])
        x_axis_right = np.cross(alternative_ref, z_axis_forward)
        # 如果恰好也与备用参考平行(看向世界X轴)，则换一个
        if np.linalg.norm(x_axis_right) < 1e-6:
            alternative_ref = np.array([0, 0, -1]) # 使用世界Z轴
            x_axis_right = np.cross(alternative_ref, z_axis_forward)
            
    x_axis_right = x_axis_right / np.linalg.norm(x_axis_right)

    # 3. 计算 Down 轴 (Y-axis)
    # 通过叉乘确保所有轴严格正交 (Forward x Right = Down)
    y_axis_down = np.cross(z_axis_forward, x_axis_right)

    # 4. 组合成姿态矩阵
    # 姿态矩阵的列是物体局部坐标系的基向量在世界坐标系中的表示
    # R = [X_axis | Y_axis | Z_axis]
    rotation_matrix = np.stack([
        x_axis_right,
        y_axis_down,
        z_axis_forward
    ], axis=1)

    return rotation_matrix

def transform_pseudoPCD_deltaxyz_distance(img,
                                          is_training,
                                          in_channels=4,
                                          fill_value=-1,
                                          img_padding=0):
    """将xyz转换为xyz与中心点的偏移+点与中心点距离

    Args:
        img (_type_): _description_
        in_channels (int, optional): _description_. Defaults to 6.
        fill_value (int, optional): _description_. Defaults to -1.
        img_padding (int, optional): _description_. Defaults to 0.

    Returns:
        _type_: _description_
    """
    img_shape = list(img.shape)
    new_img = np.full(
        shape=img_shape[:2] + [in_channels],
        fill_value=fill_value,
        dtype=np.float32)
    new_img = new_img.reshape(-1, in_channels)
    # norm
    img = img.reshape(-1, 3)
    valid_mask = np.sum(img, axis=-1) != img_padding * img_shape[2]
    mean = np.mean(img[valid_mask], axis=0)

    if is_training and np.random.uniform(0, 1) >= 0.5:
        # center noise
        noise = np.random.normal(0, 5, (3, ))
        mean += noise

    offset = img[valid_mask] - mean
    distance = np.linalg.norm(offset, axis=1).reshape(-1, 1)

    # filter pcd by distance 20m

    new_img[valid_mask] = np.concatenate([offset, distance], 1)
    new_img = new_img.reshape(img_shape[:2] + [in_channels])
    return new_img


def transform_pseudoPCD_z(img,
                          is_training,
                          in_channels=1,
                          fill_value=-1,
                          img_padding=0):
    """将xyz转换为xyz与中心点的偏移+点与中心点距离

    Args:
        img (_type_): _description_
        in_channels (int, optional): _description_. Defaults to 6.
        fill_value (int, optional): _description_. Defaults to -1.
        img_padding (int, optional): _description_. Defaults to 0.

    Returns:
        _type_: _description_
    """
    img_shape = list(img.shape)
    new_img = np.full(
        shape=img_shape[:2] + [in_channels],
        fill_value=fill_value,
        dtype=np.float32)
    new_img = new_img.reshape(-1, in_channels)
    # norm
    img = img.reshape(-1, 3)
    valid_mask = np.sum(img, axis=-1) != img_padding * img_shape[2]
    min_z = np.mean(np.sort(img[valid_mask, 2])[-100:])

    noise = 0
    if is_training and np.random.uniform(0, 1) >= 0.5:
        # center noise
        noise = np.random.normal(0, 3)

    # offset = img[valid_mask] - mean
    # distance = np.linalg.norm(offset, axis=1).reshape(-1, 1)

    # filter pcd by distance 20m

    new_img[valid_mask] = img[valid_mask][:, 2:3] - min_z + noise
    new_img = new_img.reshape(img_shape[:2] + [in_channels])
    return new_img


def get_rotation_mat(axis='x', angles=[0]):
    """在点云视角来看,该旋转属于body-fixed rotation
        在坐标轴视角看,该旋转属于space-fixed rotation

    Args:
        axis (str, optional): _description_. Defaults to 'x'.
        angles (list, optional): _description_. Defaults to [0].

    Returns:
        _type_: _description_
    """
    if isinstance(angles, float):
        angles = [angles]

    assert (len(axis) == len(angles))

    R = np.eye(3)
    for ax, angle in zip(axis, angles):
        _R = {
            'x': get_rotation_mat_x,
            'y': get_rotation_mat_y,
            'z': get_rotation_mat_z
        }[ax](
            angle)

        R = R @ _R

    return R


def get_rotation_mat_x(theta):
    return np.array([[1, 0, 0], [0, np.cos(theta),
                                 np.sin(theta)],
                     [0, -np.sin(theta), np.cos(theta)]])


def get_rotation_mat_y(theta):
    return np.array([[np.cos(theta), 0, -np.sin(theta)], [0, 1, 0],
                     [np.sin(theta), 0, np.cos(theta)]])


def get_rotation_mat_z(theta):
    return np.array([[np.cos(theta), np.sin(theta), 0],
                     [-np.sin(theta), np.cos(theta), 0], [0, 0, 1]])


def process_pcd(pcd_path,
                is_training,
                pseudo_view,
                img_padding=0,
                fill_value=-1,
                resolution=224,
                label_map_dict=None,
                ignore_label=4,
                in_channels=4,
                del_pcd_labels=[],
                del_pcd_ratio=1.0,
                is_rotation=False,
                rotation_axis=None):
    """将点云转换为voxel

    Args:
        pcd_path (_type_): _description_
        is_training (bool): _description_
        pseudo_view (_type_): 伪图视角,xy(正视)/xz(俯视)
        img_padding (int, optional): 默认值即可. Defaults to 0.
        fill_value (int, optional): 伪图填充指. Defaults to -1.
        resolution (int, optional): 伪图分辨率. Defaults to 224.
        label_map_dict (dict, optional): 点云label映射字典,有序映射!. Defaults to None.
        ignore_label (int, optional): 伪图中需要忽略点的类别. Defaults to 4.
        in_channels (int, optional): 伪图通道数. Defaults to 4.
        del_pcd_labels (list, optional): 需要删除指定类别的点云. Defaults to [].

    Returns:
        _type_: _description_
    """

    pcd = np.loadtxt(pcd_path)
    if 'multiCrane' in pcd_path:
        is_multiCrane = True
    else:
        is_multiCrane = False

    # del some pcd
    if len(del_pcd_labels) > 0 and del_pcd_ratio > 0:
        for label in del_pcd_labels:
            rows_to_delete = np.where(pcd[:, 3] == label)
            num_del = len(rows_to_delete[0])
            indices = np.random.choice(
                rows_to_delete[0], int(num_del * del_pcd_ratio), replace=False)
            pcd = np.delete(pcd, (indices, ), axis=0)

    if pseudo_view == 'xz':
        R = get_rotation_mat_x(-np.pi / 2)
        pcd[:, :3] = pcd[:, :3] @ R.T
    elif pseudo_view == 'yz':  # 倾斜视角
        if is_training:
            r_y = np.random.uniform(-np.pi // 10, np.pi // 10)
            r_x = np.random.uniform(-np.pi / 2,
                                    -np.pi / 2 + np.pi / 5)
        else:
            r_y = 0
            r_x = -np.pi / 2 + np.pi / 10
        R = get_rotation_mat(axis='y', angles=[r_y])
        pcd[:, :3] = pcd[:, :3] @ R.T
        R = get_rotation_mat(axis='x', angles=[r_x])
        pcd[:, :3] = pcd[:, :3] @ R.T
    elif pseudo_view == 'xy':
        if is_training:
            r_y = np.random.uniform(-np.pi, np.pi)
            r_x = np.random.uniform(-np.pi / 6,0)
        else:
            r_y = 0
            r_x = -np.pi / 12
        R1 = get_rotation_mat(axis='y', angles=[r_y])
        R2 = get_rotation_mat(axis='x', angles=[r_x])
        R  = R2@R1
        pcd[:, :3] = pcd[:, :3] @ R.T


    num_pcd = len(pcd)
    if is_training and np.random.uniform(0, 1) >= 0.5:
        # add noise
        noise = np.random.normal(0, 0.15, (num_pcd, 3))
        pcd[:, :3] = pcd[:, :3] + noise

    if is_training and np.random.uniform(0, 1) >= 0.5:
        # dropout
        pcd_indices = np.arange(num_pcd)
        np.random.shuffle(pcd_indices)
        pcd = pcd[pcd_indices[:int(num_pcd * 0.7)]]

    # label map
    pcd_cls2label = {
        'bg': 0,
        'diaoWu': 1,
        "diaoBi": 2,
        'person': 3,
        'diaoSheng': 4,
        'qianYinSheng': 5
    }
    #
    # bg:0,diaowu:1,diaobi:2,qianYinSheng:3,ignore:4  label_map_dict = {3: 0, 4: 1, 5: 3} ignore_label=4
    # del_pcd_labels=[0,2,3,5], del_pcd_ratio=0.9 label_map_dict = {2:0,3:0,4:2,5:0} ignore_label=3
    if label_map_dict is not None:
        labels = pcd[:, 3]
        for key in label_map_dict.keys():
            labels[labels == key] = label_map_dict[key]
        assert max(set(labels)) < ignore_label
        pcd[:, 3] = labels

    if rotation_axis is not None and is_training:
        for i, axis in enumerate(rotation_axis):
            if i == 0:
                angle = np.random.uniform(0, np.pi * 2)
            else:
                angle = np.random.uniform(-np.deg2rad(5), np.deg2rad(5))
            R = get_rotation_mat(axis=axis, angles=angle)
            pcd[:, :3] = pcd[:, :3] @ R.T

    img, mask = transform_occupancy(
        pcd=pcd,
        resolution=resolution,
        ignore_label=ignore_label,
        img_padding=img_padding,
        is_traing=is_training,
        return_valid_coords=False,
        is_multiCrane=is_multiCrane)

    # voxel_grid, voxel_mask, coord_tuples, valid_mask = transform_occupancy(
    #     pcd=pcd,
    #     resolution=resolution,
    #     ignore_label=ignore_label,
    #     img_padding=img_padding,
    #     return_valid_coords=True,
    #     is_traing=is_training,
    #     is_multiCrane=is_multiCrane)
    # # grid->pcd
    # i, j, k = tuple(zip(*coord_tuples))
    # pred_labels = voxel_mask[i, j, k]
    # pred_pcd = np.concatenate(
    #     [pcd[valid_mask, :3], pred_labels.reshape(-1, 1)], 1)

    # save_path = os.path.join(
    #     'work_dirs/pcd/occupancy_viewxy_mulScaleCrane_zyx',
    #     os.path.basename(pcd_path))
    # np.savetxt(save_path, pred_pcd)

    return img, mask

def correct_pcd2ground(pcd, lidar2scene_R):
    """将点云落地

    Args:
        pcd (_type_): 雷达扫描出的点云， 点云位于RDF坐标系
    """
    ground_vec = [0,-1,0]
    lidar_ground_vec = lidar2scene_R.T@ground_vec
    R1 = create_look_at_matrix([0,0,0], lidar_ground_vec)
    R2 = create_look_at_matrix([0,0,0], ground_vec)
    R = R1.T@R2
    pcd[:,:3] = pcd[:,:3]@R.T
    return pcd

def get_rotation_matrix_from_vectors(vec1, vec2):
    """
    计算从 vec1 旋转到 vec2 的旋转矩阵。
    
    Args:
        vec1 (np.ndarray): 起始向量。
        vec2 (np.ndarray): 目标向量。

    Returns:
        np.ndarray: 3x3 的旋转矩阵。
    """
    a = vec1 / np.linalg.norm(vec1)
    b = vec2 / np.linalg.norm(vec2)
    
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)

    # 处理向量平行或反向平行的边缘情况
    if s < 1e-6:
        if c > 0: # 向量方向相同
            return np.identity(3)
        else: # 向量方向相反
            # 需要找到一个与a垂直的轴进行180度旋转
            # 这里我们选择一个简单的正交向量
            if np.abs(a[0]) > 0.1 or np.abs(a[1]) > 0.1:
                axis = np.array([-a[1], a[0], 0])
            else:
                axis = np.array([0, -a[2], a[1]])
            axis = axis / np.linalg.norm(axis)
            # 使用轴角公式构建180度旋转矩阵
            x, y, z = axis
            return np.array([
                [2*x*x-1, 2*x*y,   2*x*z],
                [2*x*y,   2*y*y-1, 2*y*z],
                [2*x*z,   2*y*z,   2*z*z-1]
            ])

    # 使用罗德里格旋转公式
    vx = np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])
    
    rotation_matrix = np.identity(3) + vx + vx @ vx * (1 / (1 + c))
    return rotation_matrix

def correct_pcd_orientation(pcd, lidar2scene_R, lidar2scene_t):
    """
    通过旋转将点云"摆平"，使其地面与雷达坐标系的XZ平面对齐。
    保持了雷达的观测视角，仅做姿态矫正。

    Args:
        pcd (np.ndarray): N_points x 3 的点云数组，位于RDF坐标系。
        lidar2scene_R (np.ndarray): 3x3的旋转矩阵，描述了雷达->世界的姿态。

    Returns:
        np.ndarray: 矫正后的点云。
    """
    # 1. 在世界坐标系中，我们定义地面法向量为Y轴向上
    world_ground_normal = np.array([0, -1, 0])

    # 2. 将世界地面法向量转换到雷达坐标系中，得到当前雷达“感知到”的地面法向量
    # lidar2scene_R.T (即 R_inv) 将向量从世界坐标系转换到雷达坐标系
    current_ground_normal_in_lidar = lidar2scene_R.T @ world_ground_normal
    
    # 3. 在雷达的RDF(Right-Down-Forward)坐标系中，我们希望的“向下”方向是 Y 轴正方向。
    # 因此，我们希望的地面法向量（朝上）应该是 Y 轴负方向。
    # (注意：这里我们统一用法向量，即都使用朝上的向量进行对齐)
    # 我们希望的“向上”方向是 Y 轴负方向
    target_up_vector_in_lidar = np.array([0, -1, 0])

    # 4. 计算从“当前向上向量”到“目标向上向量”的旋转矩阵
    R_correction = get_rotation_matrix_from_vectors(
        current_ground_normal_in_lidar, 
        target_up_vector_in_lidar
    )

    # 5. 将这个矫正旋转应用到点云上
    # 如果pcd是(N, 3)，点是行向量，则使用 P_new = P_old @ R.T
    pcd[:,:3] = pcd[:, :3] @ R_correction.T + lidar2scene_t
    
    return pcd


def calculate_voxel_coords_bounds(r, lidar_R_RDF2target, pcd):
    """计算原始在RDF坐标系下的立方体边界在雷达旋转后新的坐标系下的边界

    Args:
        diaobi_pos (_type_): RDF下吊臂顶点
        r (_type_): 吊臂半径
        lidar_R_RDF2target (_type_): 从RDF到预测视角下雷达的旋转矩阵

    Returns:
        _type_: _description_
    """
    if sum(pcd[:,3]==1)>50:
        center = pcd[pcd[:,3]==1].mean(axis=0)
    else:
        diaobi_pts = pcd[pcd[:,3]==2]
        diaobi_idx = np.argmin(diaobi_pts[:,1], axis=0)
        center = diaobi_pts[diaobi_idx]

    ymin = min(pcd[:,1])
    ymax = max(pcd[:,1])
    zmin = center[2] - r
    zmax = center[2] + r
    xmin = center[0] - r
    xmax = center[0] + r
    new_ymax = (lidar_R_RDF2target @ [center[0], ymax, zmin])[1]
    new_ymin = (lidar_R_RDF2target @ [center[0], ymin, zmax])[1]
    new_zmin = (lidar_R_RDF2target @ [center[0], ymin, zmin])[2]
    new_zmax = (lidar_R_RDF2target @ [center[0], ymax, zmax])[2]
    return xmin, xmax, new_ymin, new_ymax, new_zmin, new_zmax

def random_modify_voxels(voxel_matrix: np.ndarray, 
                         voxel_mask: np.ndarray, 
                         ratio_1_to_0: float, 
                         ratio_0_to_1: float,
                         ignore_label: int):
    """
    随机修改 voxel 矩阵和其对应的 mask。

    1. 将一部分值为 1 的点设置为 0，并在 mask 中标记为 ignore_label。
    2. 将一部分值为 0 的点设置为 1，并在 mask 中标记为 0。

    Args:
        voxel_matrix (np.ndarray): 输入的 voxel 矩阵，值应为 0 或 1。
        voxel_mask (np.ndarray): 对应的 voxel mask。
        ratio_1_to_0 (float): 从值为 1 的点中，随机抽取多大比例（0.0 到 1.0）进行修改。
        ratio_0_to_1 (float): 从值为 0 的点中，随机抽取多大比例（0.0 到 1.0）进行修改。

    Returns:
        tuple[np.ndarray, np.ndarray]: 修改后的 voxel 矩阵和 voxel mask。
    """

    if voxel_matrix.shape != voxel_mask.shape:
        raise ValueError("voxel_matrix 和 voxel_mask 的形状必须一致。")

    indices_of_ones = np.where(voxel_matrix == 1)
    num_ones = len(indices_of_ones[0])

    if num_ones > 0 and ratio_1_to_0 > 0:
        num_to_change = int(num_ones * ratio_1_to_0)
        indices_to_select = np.random.choice(num_ones, size=num_to_change, replace=False)

        coords_to_change_1_to_0 = (indices_of_ones[0][indices_to_select],
                                   indices_of_ones[1][indices_to_select],
                                   indices_of_ones[2][indices_to_select])
        voxel_matrix[coords_to_change_1_to_0] = 0
        voxel_mask[coords_to_change_1_to_0] = ignore_label

    # 找到所有值为 0 的点的坐标
    indices_of_zeros = np.where(voxel_matrix == 0)
    num_zeros = len(indices_of_zeros[0])

    if num_zeros > 0 and ratio_0_to_1 > 0:
        num_to_change = int(num_zeros * ratio_0_to_1)
        indices_to_select = np.random.choice(num_zeros, size=num_to_change, replace=False)

        coords_to_change_0_to_1 = (indices_of_zeros[0][indices_to_select],
                                   indices_of_zeros[1][indices_to_select],
                                   indices_of_zeros[2][indices_to_select])
                                   
        voxel_matrix[coords_to_change_0_to_1] = 1
        voxel_mask[coords_to_change_0_to_1] = 0
    return voxel_matrix, voxel_mask

def process_synthetic_pcd(pcd_path,
                is_training,
                pseudo_view,
                img_padding=0,
                resolution=224,
                label_map_dict=None,
                ignore_label=4):
    """针对接近俯视视角点云体素化
    """
    DEBUG = False
    assert pseudo_view in ['yz', 'xz', 'xy'] # yz表示斜视，xz表示俯视, xy表示正视
    pcd = np.loadtxt(pcd_path)
    json_path = pcd_path.replace('/lidar','/json').replace('.txt','.json')
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    lidar2scene_R = np.array(json_data['lidar_R'], dtype=np.float32)
    lidar2scene_t = np.array(json_data['lidar_pos'], dtype=np.float32)

    num_pcd = len(pcd)
    if is_training and np.random.uniform(0, 1) >= 0.5:
        # add noise
        noise = np.random.normal(0, 0.15, (num_pcd, 3))
        pcd[:, :3] = pcd[:, :3] + noise

    if is_training and np.random.uniform(0, 1) >= 0.5:
        # dropout
        pcd_indices = np.arange(num_pcd)
        np.random.shuffle(pcd_indices)
        pcd = pcd[pcd_indices[:int(num_pcd * 0.7)]]

    
    if label_map_dict is not None:
        labels = pcd[:, 3]
        for key in label_map_dict.keys():
            labels[labels == key] = label_map_dict[key]
        assert max(set(labels)) < ignore_label
        pcd[:, 3] = labels
    # label map
    pcd_cls2label = {
        'bg': 0,
        'diaoWu': 1,
        "diaoBi": 2,
        'person': 3,
        'diaoSheng': 4,
        'qianYinSheng': 5
    }

    # 将RDF坐标系下的点云旋转做地面矫正，地面置0
    pcd = correct_pcd_orientation(pcd, lidar2scene_R, lidar2scene_t)

    if is_training:
        if pseudo_view == 'yz': # 斜视
            r_y = 0
            r_x = np.random.uniform(-45/180*np.pi,
                                    0/180*np.pi)
        elif pseudo_view == 'xz': # 俯视
            r_x = np.random.uniform(-90/180*np.pi,
                                    -45/180*np.pi)
            r_y = 0
        elif pseudo_view == 'xy': # 正视
            r_y = np.random.uniform(-180/180*np.pi,
                                    180/180*np.pi)
            r_x = 0
    else:
        if pseudo_view == 'yz':
            r_y = 0
            r_x = -10/180*np.pi
        elif pseudo_view == 'xz':
            r_x = -80/180*np.pi
            r_y = 0
        elif pseudo_view == 'xy':
            r_y = 0
            r_x = 0
    
    if pseudo_view == 'yz':
        R1 = get_rotation_mat(axis='y', angles=[r_y])
        R2 = get_rotation_mat(axis='x', angles=[r_x])
        R = R1@R2
    elif pseudo_view == 'xz':
        R = get_rotation_mat(axis='x', angles=[r_x]) @ get_rotation_mat(axis='y', angles=[r_y])
    elif pseudo_view == 'xy':
        R = np.eye(3)

    # 计算吊臂半径
    diaobi_pts = pcd[pcd[:, 3] == 2]
    diaobi_ground_idx = np.argmax(diaobi_pts[:, 1])
    diaobi_end_kp = diaobi_pts[diaobi_ground_idx]
    diaowu_pts = pcd[pcd[:, 3] == 1]

    if len(diaowu_pts)>50:
        diaowu_center = diaowu_pts.mean(axis=0)
        r = np.linalg.norm(diaobi_end_kp[:3:2] - diaowu_center[:3:2])
    else:
        diaobi_highest_idx = np.argmin(diaobi_pts[:, 1])
        diaobi_highest_kp = diaobi_pts[diaobi_highest_idx]
        r = np.linalg.norm(diaobi_end_kp[:3:2] - diaobi_highest_kp[:3:2])
    
    # r添加随机扰动
    if is_training:
        r = r * np.random.uniform(0.6, 1.5)
    voxel_grid, voxel_mask, coord_tuples, valid_mask = pcd2voxel(pcd_path, pcd , resolution, ignore_label, img_padding, R, r, debug=True)
    # voxel_grid, voxel_mask = pcd2voxel(pcd_path, pcd, resolution, ignore_label, img_padding, R, r, debug=False)
    # if is_training and np.random.uniform(0, 1) >= 0.5:
    #     voxel_grid, voxel_mask = random_modify_voxels(voxel_matrix=voxel_grid, voxel_mask=voxel_mask, ratio_1_to_0=0.05, ratio_0_to_1=1e-5, ignore_label=ignore_label)

    # [W,H,D]->[D,H,W]
    voxel_grid = voxel_grid.transpose((2,1,0))
    voxel_mask = voxel_mask.transpose((2,1,0))
    # debug
    # grid->pcd
    '''
    save_path = os.path.join(
        './tmp',
        os.path.basename(pcd_path)+'_voxel.txt')

    indices = np.where(voxel_mask<4)
    coords = np.stack(indices,1)
    labels = voxel_mask[indices]
    mask_gt = np.concatenate([coords, labels.reshape(-1,1)],1)
    np.savetxt(save_path, mask_gt)
    '''
    return voxel_grid, voxel_mask

def livox2camera(pcd):
    """将点云从览沃坐标系转至相机坐标系
    """
    # pcd_mask = pcd[:, 0] > 1
    # pcd = pcd[pcd_mask]
    R = get_rotation_mat(axis='zy', angles=[-np.pi / 2, np.pi / 2])
    pcd = pcd.dot(R.T)
    return pcd

def load_ground_coef(ground_coef_file):
    with open(ground_coef_file, 'r') as f:
        line = f.readline().strip()
    coef = [float(c) for c in line.split(',')]
    return coef     

def process_livox_pcd(pcd_path,
                is_training,
                pseudo_view,
                img_padding=0,
                resolution=224,
                label_map_dict=None,
                cls2label={'bg':0, 'ground':1, 'diaobi':2, 'diaosheng':3, 'diaowu':4},
                ignore_label=4):
    """针对接近俯视视角点云体素化
    pcd_path: livox坐标系点云
    """
    assert pseudo_view in ['yz', 'xz', 'xy'] # yz表示斜视，xz表示俯视, xy表示正视
    pcd = np.loadtxt(pcd_path)

    # livox to RDF
    pcd[:,:3] = livox2camera(pcd[:,:3])

    ground_coef_file = os.path.join(os.path.dirname(os.path.dirname(pcd_path)), 'ground_coefficients.txt')
    if not os.path.exists(ground_coef_file):
        print('no ground coef in', pcd_path)
    assert os.path.exists(ground_coef_file)
    ground_coef = load_ground_coef(ground_coef_file)

    ground_coef = np.array(ground_coef)[:3]
    ground_coef = livox2camera(ground_coef.reshape(1,3)).flatten()

    # 地面矫正至水平
    def correct_ground(pcd, ground_coef):
        cur_ground = np.array(ground_coef)[:3]
        cur_ground /= np.linalg.norm(cur_ground)
        target = np.array([0,-1,0])
        R = get_rotation_matrix_from_vectors(cur_ground, target)
        pcd[:,:3] = pcd[:,:3].dot(R.T)
        max_y = np.max(pcd[:,1])
        pcd[:,1] -= max_y
        return pcd
    # 将地面矫正并置零
    pcd = correct_ground(pcd, ground_coef)

    if is_training:
        if pseudo_view == 'yz':
            r_y = 0
            r_x = np.random.uniform(-45/180*np.pi,
                                    0/180*np.pi)
        elif pseudo_view == 'xz':
            r_x = np.random.uniform(-90/180*np.pi,
                                    -45/180*np.pi)
            r_y = 0
        elif pseudo_view == 'xy':
            r_y = np.random.uniform(-180/180*np.pi,
                                    180/180*np.pi)
            r_x = 0
    else:
        if pseudo_view == 'yz':
            r_y = 0
            r_x = -10/180*np.pi
        elif pseudo_view == 'xz':
            r_x = -80/180*np.pi
            r_y = 0
        elif pseudo_view == 'xy':
            r_y = 0
            r_x = 0
    if pseudo_view == 'yz':
        R1 = get_rotation_mat(axis='y', angles=[r_y])
        R2 = get_rotation_mat(axis='x', angles=[r_x])
        R = R1@R2
    elif pseudo_view == 'xz':
        R = get_rotation_mat(axis='x', angles=[r_x]) @ get_rotation_mat(axis='y', angles=[r_y])
    elif pseudo_view == 'xy':
        R = np.eye(3)

    num_pcd = len(pcd)
    if is_training and np.random.uniform(0, 1) >= 0.5:
        # add noise
        noise = np.random.normal(0, 0.15, (num_pcd, 3))
        pcd[:, :3] = pcd[:, :3] + noise

    if is_training and np.random.uniform(0, 1) >= 0.5:
        # 随机去除部分非吊绳，吊物的点云
        # dropout
        # pcd_indices = np.arange(num_pcd)
        # np.random.shuffle(pcd_indices)
        # pcd = pcd[pcd_indices[:int(num_pcd * 0.7)]]
        label = pcd[:,3]
        mask_bg = label < 3
        # 对背景点随机采样70%
        pcd_bg = pcd[mask_bg]
        pcd_bg = pcd_bg[np.random.choice(len(pcd_bg), int(len(pcd_bg) * 0.7), replace=False)]
        pcd = np.vstack((pcd_bg, pcd[mask_bg==False]))
        label = pcd[:,3]

    # 将psat label转至模型label
    labels = pcd[:, 3]
    # classes = ('bg', 'diaowu', 'diaobi', 'diaosheng', 'ignore')
    # psat label {'bg':0, 'ground':1, 'diaobi':2, 'diaosheng':3, 'diaowu':4}
    labels[labels==1] = 0
    labels += 100
    labels[labels==100] = 0
    labels[labels==102] = 2
    labels[labels==103] = 3
    labels[labels==104] = 1
    assert max(labels) < ignore_label

    # 计算吊臂半径
    diaobi_pts = pcd[labels == 2]
    diaobi_ground_idx = np.argmax(diaobi_pts[:, 1])
    diaobi_end_kp = diaobi_pts[diaobi_ground_idx]
    diaowu_pts = pcd[labels == 1]

    if len(diaowu_pts)>50:
        diaowu_center = diaowu_pts.mean(axis=0)
        r = np.linalg.norm(diaobi_end_kp[:3:2] - diaowu_center[:3:2])
    else:
        diaobi_highest_idx = np.argmin(diaobi_pts[:, 1])
        diaobi_highest_kp = diaobi_pts[diaobi_highest_idx]
        r = np.linalg.norm(diaobi_end_kp[:3:2] - diaobi_highest_kp[:3:2])
    
    # r添加随机扰动
    if is_training:
        r = r * np.random.uniform(0.6, 1.5)
    # np.savetxt(f'./tmp/{os.path.basename(pcd_path)}', pcd)
    voxel_grid, voxel_mask, coord_tuples, valid_mask = pcd2voxel(pcd_path, pcd , resolution, ignore_label, img_padding, R, r, debug=True)
    # voxel_grid, voxel_mask = pcd2voxel(pcd_path, pcd, resolution, ignore_label, img_padding, R, r, debug=False)
    # if is_training and np.random.uniform(0, 1) >= 0.5:
    #     voxel_grid, voxel_mask = random_modify_voxels(voxel_matrix=voxel_grid, voxel_mask=voxel_mask, ratio_1_to_0=0.05, ratio_0_to_1=1e-5, ignore_label=ignore_label)

    # [W,H,D]->[D,H,W]
    voxel_grid = voxel_grid.transpose((2,1,0))
    voxel_mask = voxel_mask.transpose((2,1,0))
    # debug
    # grid->pcd
    '''
    save_path = os.path.join(
        './tmp',
        os.path.basename(pcd_path)+'_voxel.txt')

    indices = np.where(voxel_mask<4)
    coords = np.stack(indices,1)
    labels = voxel_mask[indices]
    mask_gt = np.concatenate([coords, labels.reshape(-1,1)],1)
    np.savetxt(save_path, mask_gt)
    '''
    return voxel_grid, voxel_mask



def pcd2voxel(pcd_path, pcd, resolution, ignore_label, img_padding, lidar_R_RDF2target, r, debug):
    # pcd_ori = pcd.copy()
    
    # 在RDF坐标系下计算目标雷达视角下xyz边界
    xmin, xmax, ymin, ymax, zmin, zmax = calculate_voxel_coords_bounds(r, lidar_R_RDF2target, pcd)

    # RDF to target
    pcd[:,:3] = pcd[:,:3]@lidar_R_RDF2target.T
    # np.savetxt('pcd_ground.txt', pcd)
    # 体素化
    voxel_grid = np.full((resolution, resolution, resolution), img_padding,
                         np.float32)
    voxel_mask = np.full((resolution, resolution, resolution),
                        ignore_label,
                        dtype=np.uint8)
    # 计算坐标映射
    coordx = ((resolution - 1) * (pcd[:, 0] - xmin) /
            (xmax - xmin)).round().astype(np.int32)
    coordz = ((resolution - 1) * (pcd[:, 2] - zmin) /
            (zmax - zmin)).round().astype(np.int32)
    valid_x = np.logical_and(coordx >= 0, coordx < resolution)
    valid_z = np.logical_and(coordz >= 0, coordz < resolution)
    valid_mask = np.logical_and(valid_x, valid_z)

    # valid_pcd = pcd[valid_mask]
    # ymin,ymax = valid_pcd[:,1].min(),valid_pcd[:,1].max()
    coordy = ((resolution - 1) * (pcd[:, 1] - ymin) /
            (ymax - ymin)).round().astype(np.int32)
    valid_y = np.logical_and(coordy >= 0, coordy < resolution)
    valid_mask = np.logical_and(valid_mask, valid_y)

    valid_coords = np.column_stack((coordx, coordy, coordz))[valid_mask]
    pcd = pcd[valid_mask]

    if len(pcd) == 0:
        # import pdb; pdb.set_trace()
        print(f'invalid input data.{pcd_path}')

    coord_tuples = [tuple(coord) for coord in valid_coords]
    # 使用NumPy的数组索引和切片一次性设置所有坐标
    if len(coord_tuples) == 0:
        print(f'invalid input data.{pcd_path}')
    else:
        voxel_grid[tuple(zip(*coord_tuples))] = 1
        voxel_mask[tuple(zip(*coord_tuples))] = pcd[:, 3]

    if debug:
        return voxel_grid, voxel_mask, coord_tuples, valid_mask
    else:
        return voxel_grid, voxel_mask

def transform_pcd2feature(pcd, resolution, in_channels, fill_value,
                          img_padding, is_training, ignore_label):
    img = np.full((resolution, resolution, 3), img_padding, dtype=np.float32)
    mask = np.full((resolution, resolution), ignore_label, dtype=np.uint8)
    xmin, ymin = pcd.min(axis=0)[:2]
    xmax, ymax = pcd.max(axis=0)[:2]

    # 计算坐标映射
    coordx = ((resolution - 1) * (pcd[:, 0] - xmin) /
              (xmax - xmin)).round().astype(np.int32)
    coordy = ((resolution - 1) * (pcd[:, 1] - ymin) /
              (ymax - ymin)).round().astype(np.int32)
    valid_mask = np.logical_and(
        np.abs(coordx) < resolution,
        np.abs(coordy) < resolution)
    valid_coords = np.column_stack((coordx[valid_mask], coordy[valid_mask]))
    valid_pts = pcd[valid_mask]
    '''
    # random select collosion pcd (val精度变化<1)
    coord_pcd_dict = DefaultDict(list)
    for i in range(len(valid_coords)):
        pt = valid_coords[i]
        coord_pcd_dict[f'{pt[0]}_{pt[1]}'].append(valid_pts[i])

    for coord in coord_pcd_dict.keys():
        pts = np.array(coord_pcd_dict[coord])
        index = np.random.choice(len(pts), 1)[0]
        pt = pts[index]
        x, y = coord.split('_')
        img[int(y), int(x)] = pt[:3]
        mask[int(y), int(x)] = pt[3]
    '''
    img[valid_coords[:, 1], valid_coords[:, 0]] = valid_pts[:, :3]
    mask[valid_coords[:, 1], valid_coords[:, 0]] = valid_pts[:, 3]

    img = transform_pseudoPCD_z(
        img,
        in_channels=in_channels,
        fill_value=fill_value,
        img_padding=img_padding,
        is_training=is_training)
    return img, mask


def transform_occupancy(pcd, resolution, ignore_label, img_padding,
                        return_valid_coords, is_traing, is_multiCrane):
    voxel_grid = np.full((resolution, resolution, resolution), img_padding,
                         np.float32)
    voxel_mask = np.full((resolution, resolution, resolution),
                         ignore_label,
                         dtype=np.uint8)
    # select pts in range
    diaobi_pts = pcd[pcd[:, 3] == 2]
    diaobi_end_idx = np.argmin(diaobi_pts[:, 1])
    diaobi_end_kp = diaobi_pts[diaobi_end_idx]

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
    xmin = diaobi_center[0] - r
    xmax = diaobi_center[0] + r
    zmin = diaobi_center[2] - r
    zmax = diaobi_center[2] + r

    # 计算坐标映射
    coordx = ((resolution - 1) * (pcd[:, 0] - xmin) /
              (xmax - xmin)).round().astype(np.int32)
    coordy = ((resolution - 1) * (pcd[:, 1] - ymin) /
              (ymax - ymin)).round().astype(np.int32)
    coordz = ((resolution - 1) * (pcd[:, 2] - zmin) /
              (zmax - zmin)).round().astype(np.int32)
    valid_x = np.logical_and(coordx >= 0, coordx < resolution)
    valid_y = np.logical_and(coordy >= 0, coordy < resolution)
    valid_z = np.logical_and(coordz >= 0, coordz < resolution)
    valid_mask = np.logical_and(np.logical_and(valid_x, valid_y), valid_z)
    valid_coords = np.column_stack((coordx, coordy, coordz))[valid_mask]
    # valid_coords = np.column_stack((coordz, coordy, coordx))[valid_mask] # 莫名就是效果差一点
    pcd = pcd[valid_mask]
    if len(pcd) == 0: return voxel_grid, voxel_mask
    coord_tuples = [tuple(coord) for coord in valid_coords]
    # 使用NumPy的数组索引和切片一次性设置所有坐标
    voxel_grid[tuple(zip(*coord_tuples))] = 1
    voxel_mask[tuple(zip(*coord_tuples))] = pcd[:, 3]
    
    # true_indices = np.where(voxel_grid)
    # import pdb
    # pdb.set_trace()
    # for i, j,k in zip(true_indices[0], true_indices[1],true_indices[2]):
    #     if np.random.rand() < 0.8:
    #         # print("@")
    #         voxel_grid[i, j,k] = 0
    #         voxel_mask[i,j,k] = ignore_label
    
    if return_valid_coords:
        return voxel_grid, voxel_mask, coord_tuples, valid_mask
    return voxel_grid, voxel_mask

def pcd2img_corrected(pcd, labels=None, IMG_H=512, IMG_W=512, FOV_H_DEG = 70.4, FOV_V_DEG = 70.4, ignore_label=4):
    """点云转range-view图
    默认点云为opencv坐标系
    """
    # 将视场角从度转换为弧度
    FOV_H_RAD = np.deg2rad(FOV_H_DEG)
    FOV_V_RAD = np.deg2rad(FOV_V_DEG)
    
    # 垂直视场的上/下边界
    # 假设视场是关于水平面对称的
    FOV_DOWN_RAD = -FOV_V_RAD / 2.0
    
    # 明确提取坐标和强度（假设第四列是强度）
    x = pcd[:, 0]
    y = pcd[:, 1]
    z = pcd[:, 2]

    # --- 3. 投影计算 ---
    # 计算距离
    distance = np.linalg.norm(pcd[:, :3], axis=1)

    # 计算水平角 (yaw)，使用 arctan2
    # 坐标系: x-right, y-down, z-forward
    yaw = np.arctan2(x, z)

    # 计算俯仰角 (pitch)，使用 arcsin
    pitch = np.arcsin(-y / (distance + 1e-8)) # 加上小量防止除以零

    # 归一化并映射到图像坐标
    # 水平坐标 u (列)
    # 将 [-FOV_H/2, +FOV_H/2] 的 yaw 映射到 [0, W-1]
    u = (0.5 * (1 + yaw / (FOV_H_RAD / 2.0))) * IMG_W
    
    # 垂直坐标 v (行)
    # 将 [FOV_DOWN, FOV_UP] 的 pitch 映射到 [H-1, 0]
    v = (1.0-(pitch - FOV_DOWN_RAD) / FOV_V_RAD) * IMG_H
    
    # 转换为整数像素索引
    u = u.astype(np.int32)
    v = v.astype(np.int32)

    # --- 4. 过滤掉视场外的点 ---
    mask = (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    
    u_filtered = u[mask]
    v_filtered = v[mask]
    
    # 准备填充的数据
    points_filtered = pcd[mask]
    distance_filtered = distance[mask]
    if labels is not None:
        labels = labels[mask]
    
    # --- 5. 创建多通道图像并处理遮挡 ---
    # 创建5通道的输出图像 (range, x, y, z)
    proj_img = np.zeros((IMG_H, IMG_W, 4), dtype=np.float32)

    # *** 新增：初始化碰撞统计图 ***
    # collision_map = np.zeros((IMG_H, IMG_W), dtype=np.int32)

    # *** 新增：统计每个像素的映射点数 ***
    # 使用 np.add.at 进行高效的、原地的计数
    # 它会遍历(v_filtered, u_filtered)中的每一对坐标，并在collision_map的对应位置上加1
    # np.add.at(collision_map, (v_filtered, u_filtered), 1)
    
    # 按距离降序排序以处理遮挡（最近的点会最后绘制，从而覆盖远处的点）
    indices = np.argsort(distance_filtered)[::-1]
    
    u_ordered = u_filtered[indices]
    v_ordered = v_filtered[indices]
    points_ordered = points_filtered[indices]
    distance_ordered = distance_filtered[indices]
    if labels is not None:
        labels = labels[indices]
    
    # 高效填充图像
    proj_img[v_ordered, u_ordered] = np.stack([
        distance_ordered,
        points_ordered[:, 0],
        points_ordered[:, 1],
        points_ordered[:, 2],
        # points_ordered[:, 3] if pcd.shape[1] > 3 else 0 # 强度通道
    ], axis=1)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask.fill(ignore_label)
    if labels is not None:
        mask[v_ordered, u_ordered] = labels

    return proj_img, mask

def process_pcd2ROI_ramgeview(pcd_path,is_training, IMG_H, IMG_W, label_map_dict, ignore_label):
    """将吊臂附近点云转的range-view图
    """
    pcd = np.loadtxt(pcd_path)
    if label_map_dict is not None:
        labels = pcd[:, 3]
        for key in label_map_dict.keys():
            labels[labels == key] = label_map_dict[key]
        assert max(set(labels)) < ignore_label
        pcd[:, 3] = labels
    # 计算吊臂半径
    diaobi_pts = pcd[pcd[:, 3] == 2]
    diaobi_ground_idx = np.argmax(diaobi_pts[:, 1])
    diaobi_end_kp = diaobi_pts[diaobi_ground_idx]
    diaowu_pts = pcd[pcd[:, 3] == 1]

    if len(diaowu_pts)>50:
        diaowu_center = diaowu_pts.mean(axis=0)
        r = np.linalg.norm(diaobi_end_kp[:3:2] - diaowu_center[:3:2])
        roi_center = diaowu_center
    else:
        diaobi_highest_idx = np.argmin(diaobi_pts[:, 1])
        diaobi_highest_kp = diaobi_pts[diaobi_highest_idx]
        r = np.linalg.norm(diaobi_end_kp[:3:2] - diaobi_highest_kp[:3:2])
        roi_center = diaobi_highest_kp
    
    # r添加随机扰动
    # if is_training:
    #     r = r * np.random.uniform(0.6, 1.5)
    
    # 构造ROI
    xmin = roi_center[0] - r
    xmax = roi_center[0] + r
    ymin = roi_center[1] - r
    ymax = roi_center[1] + r
    zmin = roi_center[2] - r
    zmax = roi_center[2] + r
    bbox = [xmin, ymin, zmin, xmax, ymax, zmax]
    proj_img, mask = pcd2img_zoomed_by_bbox(pcd, bbox, labels=None, IMG_H=IMG_H, IMG_W=IMG_W, ignore_label=ignore_label)
    return proj_img, mask


def rangview2pcd(pcd, pred_mask, IMG_H=512, IMG_W=512, FOV_H_DEG = 70.4, FOV_V_DEG = 70.4):
    """将range-view图转为点云
    默认点云为opencv坐标系
    """
    # 将视场角从度转换为弧度
    FOV_H_RAD = np.deg2rad(FOV_H_DEG)
    FOV_V_RAD = np.deg2rad(FOV_V_DEG)
    
    # 垂直视场的上/下边界
    # 假设视场是关于水平面对称的
    FOV_DOWN_RAD = -FOV_V_RAD / 2.0
    
    x = pcd[:, 0]
    y = pcd[:, 1]
    z = pcd[:, 2]

    # --- 3. 投影计算 ---
    # 计算距离
    distance = np.linalg.norm(pcd[:, :3], axis=1)

    # 计算水平角 (yaw)，使用 arctan2
    # 坐标系: x-right, y-down, z-forward
    yaw = np.arctan2(x, z)

    # 计算俯仰角 (pitch)，使用 arcsin
    pitch = np.arcsin(-y / (distance + 1e-8)) # 加上小量防止除以零

    # 归一化并映射到图像坐标
    # 水平坐标 u (列)
    # 将 [-FOV_H/2, +FOV_H/2] 的 yaw 映射到 [0, W-1]
    u = (0.5 * (1 + yaw / (FOV_H_RAD / 2.0))) * IMG_W
    
    # 垂直坐标 v (行)
    # 将 [FOV_DOWN, FOV_UP] 的 pitch 映射到 [H-1, 0]
    v = (1.0-(pitch - FOV_DOWN_RAD) / FOV_V_RAD) * IMG_H
    
    # 转换为整数像素索引
    u = u.astype(np.int32)
    v = v.astype(np.int32)

    # --- 4. 过滤掉视场外的点 ---
    mask = (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    
    u_filtered = u[mask]
    v_filtered = v[mask]
    
    labels = np.zeros_like(x)
    labels[mask] = pred_mask[v_filtered, u_filtered]
    pcd = np.concatenate([pcd, labels[:, None]], 1)
    return pcd

def pcd2img_zoomed_by_bbox(pcd, bbox, labels=None, IMG_H=512, IMG_W=512, ignore_label=4):
    """
    将指定3D立方体区域(bbox)内的点云投影到整个range-view图上。

    Args:
        pcd (np.ndarray): 输入点云 (N, 3) or (N, 4)，坐标系为OpenCV相机坐标系 (x-right, y-down, z-forward).
        bbox (tuple or list): 定义立方体区域的6个值 (xmin, ymin, zmin, xmax, ymax, zmax).
        labels (np.ndarray, optional): 点云标签. Defaults to None.
        IMG_H (int, optional): 输出图像高度. Defaults to 512.
        IMG_W (int, optional): 输出图像宽度. Defaults to 512.
        ignore_label (int, optional): 忽略标签的值. Defaults to 4.

    Returns:
        tuple: (proj_img, mask)
               proj_img: 4通道图像 (range, x, y, z).
               mask: 标签掩码.
    """
    # --- 1. 根据Bbox计算新的动态FOV ---
    xmin, ymin, zmin, xmax, ymax, zmax = bbox
    
    # 生成Bbox的8个角点
    corners_3d = np.array(list(itertools.product([xmin, xmax], [ymin, ymax], [zmin, zmax])))
    
    # 过滤掉z<=0的角点（在相机后方），这些点无法正确投影
    corners_3d = corners_3d[corners_3d[:, 2] > 0]
    if corners_3d.shape[0] == 0:
        print("Warning: Bbox is entirely behind the camera (z<=0). Returning empty images.")
        return np.zeros((IMG_H, IMG_W, 4), dtype=np.float32), \
               np.full((IMG_H, IMG_W), ignore_label, dtype=np.uint8)

    # 将角点坐标转换为球坐标 (yaw, pitch)
    x_c, y_c, z_c = corners_3d[:, 0], corners_3d[:, 1], corners_3d[:, 2]
    
    dist_c = np.linalg.norm(corners_3d, axis=1)
    yaw_c = np.arctan2(x_c, z_c)
    pitch_c = np.arcsin(-y_c / (dist_c + 1e-8))

    # 确定新的视场角范围
    yaw_min, yaw_max = np.min(yaw_c), np.max(yaw_c)
    pitch_min, pitch_max = np.min(pitch_c), np.max(pitch_c)
    
    # 新的总视场角
    FOV_H_NEW_RAD = yaw_max - yaw_min
    FOV_V_NEW_RAD = pitch_max - pitch_min

    # --- 2. 投影所有点云 ---
    x = pcd[:, 0]
    y = pcd[:, 1]
    z = pcd[:, 2]

    # 计算距离
    distance = np.linalg.norm(pcd[:, :3], axis=1)

    # 计算水平角 (yaw) 和俯仰角 (pitch)
    yaw = np.arctan2(x, z)
    pitch = np.arcsin(-y / (distance + 1e-8))

    # --- 3. 使用新的动态FOV归一化并映射到图像坐标 ---
    # 水平坐标 u (列)
    # 将 [yaw_min, yaw_max] 的 yaw 映射到 [0, W-1]
    u = ( (yaw - yaw_min) / (FOV_H_NEW_RAD + 1e-8) ) * IMG_W
    
    # 垂直坐标 v (行)
    # 将 [pitch_min, pitch_max] 的 pitch 映射到 [H-1, 0]
    v = (1.0 - (pitch - pitch_min) / (FOV_V_NEW_RAD + 1e-8)) * IMG_H
    
    # 转换为整数像素索引
    u = u.astype(np.int32)
    v = v.astype(np.int32)

    # --- 4. 过滤掉新视场外的点 ---
    # 这里的mask实际上是过滤掉那些投影后不在[0, W-1]和[0, H-1]范围内的点
    # 这等价于过滤掉角度不在[yaw_min, yaw_max]和[pitch_min, pitch_max]范围内的点
    mask = (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    
    u_filtered = u[mask]
    v_filtered = v[mask]
    
    # 准备填充的数据
    points_filtered = pcd[mask,:3]
    labels_filtered = pcd[mask,3:4]
    distance_filtered = distance[mask]
    if labels is not None:
        labels_filtered = labels[mask]
    else:
        labels_filtered = None

    # --- 5. 创建多通道图像并处理遮挡 ---
    proj_img = np.zeros((IMG_H, IMG_W, 4), dtype=np.float32)
    proj_mask = np.full((IMG_H, IMG_W), ignore_label, dtype=np.uint8)

    # 按距离降序排序以处理遮挡（最近的点会最后绘制）
    indices = np.argsort(distance_filtered)[::-1]
    
    u_ordered = u_filtered[indices]
    v_ordered = v_filtered[indices]
    points_ordered = points_filtered[indices]
    distance_ordered = distance_filtered[indices]
    if labels_filtered is not None:
        labels_ordered = labels_filtered[indices]
    
    # 高效填充图像
    proj_img[v_ordered, u_ordered] = np.stack([
        distance_ordered,
        points_ordered[:, 0],
        points_ordered[:, 1],
        points_ordered[:, 2],
    ], axis=1)
    
    if labels_filtered is not None:
        proj_mask[v_ordered, u_ordered] = labels_ordered

    return proj_img, proj_mask

def vis_voxel(voxel, res_file):
    """体素化结果保存为点云, 默认voxel值为0/1
    """
    indices = np.where(voxel == 1)
    coords = np.stack(indices, 1)
    np.savetxt(res_file, coords)