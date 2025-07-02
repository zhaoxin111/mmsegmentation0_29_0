import random
import time
# import open3d as o3d
import numpy as np


def project_5D(point3D, segment_step=5, bin_step=1):
    """
    将原始点云进行扇形划分
    点云为览沃坐标系
    Args:
        point3D: 原始点云 np.array  shape:(N, 3)
        segment_step: 扇形划分的步长，单位：degree
        bin_step: 按距离划分bin的步长，单位：m

    Returns: np.array  shape:(N, 5)

        [
            [x, y, z, seg_id, bin_id]
            ...
        ]

    """

    r_max = 100
    r_min = 2
    segment_step = segment_step / 180 * np.pi

    x = point3D[:, 0]
    y = point3D[:, 1]

    # M70视场角为70度
    angle_max = 35 / 180 * np.pi
    angle_min = -35 / 180 * np.pi

    # index mapping
    angle = np.arctan2(y, x)
    segment_index = np.floor((angle + 35 / 180 * np.pi) /
                             segment_step)  # degree: [-35, 35] -> [0, 70]

    r = np.sqrt(x**2 + y**2)

    r_condition = np.logical_and(r < r_max, r > r_min)
    angle_condition = np.logical_and(angle < angle_max, angle > angle_min)
    condition = np.logical_and(r_condition, angle_condition)

    bin_index = np.floor((r - r_min) / bin_step)  # bin

    point5D = np.vstack([point3D.T, segment_index, bin_index]).T
    point5D = point5D[condition]
    print('bin min:', point5D[:, 4].min())
    print('bin max:', point5D[:, 4].max())

    return point5D


def get_min_z(point5D):
    """
    获取每个seg的每个bin内 Z值最小的点
    Args:
        point5D: np.array  shape:(N1, 5)

        [
            [x, y, z, seg_id, bin_id]
            ...
        ]

    Returns:
        用于拟合地面的点 np.array  shape:(N2, 3)
    """

    seg_list = np.unique(point5D[:, 3])
    print('seg list:', seg_list)

    save_min_z_list = []
    for i, seg_idx in enumerate(seg_list):
        point5D_seg = point5D[point5D[:, 3] == seg_idx]
        bin = point5D_seg[:, 4]

        for bin_idx in np.unique(bin):
            point5D_seg_bin = point5D_seg[bin == bin_idx]
            bin_sort = np.argsort(point5D_seg_bin[:, 2])
            save_pts = point5D_seg_bin[bin_sort[:int(len(bin_sort) /
                                                     8)]][:, :3]
            # print(save_pts.shape)
            if len(save_pts) > 0:
                save_min_z_list.append(save_pts)

    return np.concatenate(save_min_z_list)


class RANSAC_Plane:

    def __init__(self):
        self.inliers = []
        self.equation = []

    def fit(self, pts, thresh=0.1, minPoints=100, maxIteration=100):
        """
        Find the best equation for a plane.

        :param pts: 3D point cloud as a `np.array (N,3)`.
        :param thresh: Threshold distance from the plane which is considered inlier.
        :param maxIteration: Number of maximum iteration which RANSAC will loop over.
        :returns:
        - `self.equation`:  Parameters of the plane using Ax+By+Cy+D `np.array (1, 4)`
        - `self.inliers`: points from the dataset considered inliers

        ---
        """
        n_points = pts.shape[0]
        best_eq = []
        best_inliers = []

        for it in range(maxIteration):

            # Samples 3 random points
            id_samples = random.sample(range(0, n_points), 3)
            pt_samples = pts[id_samples]

            # We have to find the plane equation described by those 3 points
            # We find first 2 vectors that are part of this plane
            # A = pt2 - pt1
            # B = pt3 - pt1

            vecA = pt_samples[1, :] - pt_samples[0, :]
            vecB = pt_samples[2, :] - pt_samples[0, :]

            # Now we compute the cross product of vecA and vecB to get vecC which is normal to the plane
            vecC = np.cross(vecA, vecB)

            # The plane equation will be vecC[0]*x + vecC[1]*y + vecC[0]*z = -k
            # We have to use a point to find k
            vecC = vecC / np.linalg.norm(vecC)
            k = -np.sum(np.multiply(vecC, pt_samples[1, :]))
            plane_eq = [vecC[0], vecC[1], vecC[2], k]

            # Distance from a point to a plane
            # https://mathworld.wolfram.com/Point-PlaneDistance.html
            # pt_id_inliers = []  # list of inliers ids
            dist_pt = (plane_eq[0] * pts[:, 0] + plane_eq[1] * pts[:, 1] +
                       plane_eq[2] * pts[:, 2] +
                       plane_eq[3]) / np.sqrt(plane_eq[0]**2 + plane_eq[1]**2 +
                                              plane_eq[2]**2)

            # Select indexes where distance is biggers than the threshold
            pt_id_inliers = np.where(np.abs(dist_pt) <= thresh)[0]
            if len(pt_id_inliers) > len(best_inliers):
                best_eq = plane_eq
                best_inliers = pt_id_inliers
            self.inliers = best_inliers
            self.equation = best_eq

        return self.equation, self.inliers


if __name__ == '__main__':
    # pcd1_path = r'D:\data\jhof\before_falling\pcd\4bag\1680187814.498992205.pcd'
    pcd1_path = 'projects/pcd_seg/dataset/test_livox/LIDAR_AVIA/20230921/frame000003.txt'

    # pcd = o3d.io.read_point_cloud(pcd1_path)

    pcd_np = np.loadtxt(pcd1_path)
    pcd_np = np.delete(pcd_np, np.where(pcd_np.sum(-1) == 0)[0], axis=0)

    # start
    start_time = time.time()

    # 点云划分 seg bin
    pcd_np_5D = project_5D(pcd_np, segment_step=5, bin_step=1)
    # np.savetxt('point_5D.txt', pcd_np_5D)
    t1 = time.time()
    print('t1:', t1 - start_time)

    # 获取每个bin内z值较小的点
    pcd_np_min_z = get_min_z(pcd_np_5D)
    print(pcd_np_min_z.shape)
    t2 = time.time()
    print('t2:', t2 - t1)
    # np.savetxt('pcd_np_min_z.txt', pcd_np_min_z)

    fit_plane = RANSAC_Plane()
    eq, inliers = fit_plane.fit(pcd_np_min_z)
    print('eq:', eq)

    inliers_pcd = np.savetxt('inliers.txt', pcd_np_min_z[inliers])
    # outliers_pcd = np.savetxt('outliers.txt', pcd_np_min_z[inliers])

    ###############################   open3d RANSAC 拟合地面   ###############################
    # pcd_select = o3d.geometry.PointCloud()
    # pcd_select.points = o3d.utility.Vector3dVector(pcd_np_min_z)
    #
    # distance_threshold = 0.1
    # ransac_n = 3
    # num_iterations = 100
    # # plane_model, inliers = pcd.segment_plane(distance_threshold, ransac_n, num_iterations)
    # plane_model, inliers = pcd_select.segment_plane(distance_threshold, ransac_n, num_iterations)
    # # end
    #
    # end_time = time.time()
    # print('run time:', end_time - start_time)
    #
    # [a, b, c, d] = plane_model
    # print('ground eq:', [a, b, c, d])
    #
    # # 平面内点云
    # # inlier_cloud = pcd.select_by_index(inliers)
    # inlier_cloud = pcd_select.select_by_index(inliers)
    # inlier_cloud.paint_uniform_color([0, 0, 1.0])
    # o3d.io.write_point_cloud(f"./inlier.pcd", inlier_cloud)
    #
    # # 平面外点云
    # # outlier_cloud = pcd.select_by_index(inliers, True)
    # outlier_cloud = pcd_select.select_by_index(inliers, True)
    # # outlier_cloud.paint_uniform_color([1.0, 0, 0])
    # o3d.io.write_point_cloud(f"./outlier.pcd", outlier_cloud)
