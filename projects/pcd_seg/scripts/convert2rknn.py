import numpy as np
import os
from rknn.api import RKNN

def generate_random_calibration_files(calibration_file, npy_save_folder, input_shape):
    # 若npy_save_folder 不存在则新建
    if not os.path.exists(npy_save_folder):
        os.makedirs(npy_save_folder)
    random_data = np.random.randn(*input_shape)
    data_file = os.path.join(npy_save_folder,'random_data.npy')
    np.save(data_file, random_data)

    with open(calibration_file,'w') as f:
        for _ in range(50):
            f.write(data_file+'\n')

def onnx2rknn(ONNX_MODEL,RKNN_MODEL,DATASET,input_shape):
    rknn=RKNN(verbose=True)
    rknn.config(target_platform='rk3588',optimization_level=3)
    ret = rknn.load_onnx(model=ONNX_MODEL)
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')
    # Build model
    print('--> Building model')
    ret = rknn.build(do_quantization=True,dataset=DATASET)
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

     # Export RKNN model
    print('--> Export rknn model')
    ret = rknn.export_rknn(RKNN_MODEL)
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    ret = rknn.init_runtime()
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)

    random_data = np.random.randn(*input_shape).astype(np.float32)
    output = rknn.inference(inputs=random_data)[0]
    print(output.shape)

def tflite2rknn(TFLITE_MODEL,RKNN_MODEL,input_shape):
    rknn=RKNN(verbose=True)
    rknn.config(target_platform='rk3588',optimization_level=3)
    ret = rknn.load_tflite(model=TFLITE_MODEL)
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')
    # Build model
    print('--> Building model')
    ret = rknn.build(do_quantization=False,dataset=None)
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

     # Export RKNN model
    print('--> Export rknn model')
    ret = rknn.export_rknn(RKNN_MODEL)
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    ret = rknn.init_runtime()
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)

    # random_data = np.random.randn(*input_shape).astype(np.float32)
    input_data = np.load('/workspace/3D/project_laser_eye_pcd_segmentation/input_data.npy')
    output = rknn.inference(inputs=input_data)[0]
    print(output.shape)
    np.save('output_data.npy', output)

if __name__=='__main__':
    ONNX_MODEL = 'projects/pcd_seg/results/p3dunet.onnx'
    RKNN_MODEL = 'work_dirs/pcd/4cls/yz_ft_v3_qat/yz_ft_v3_int8_20250813.rknn'
    TFLITE_MODEL = 'work_dirs/pcd/4cls/yz_ft_v3_qat/yz_ft_v3_int8_20250813.tflite'
    DATASET = 'projects/pcd_seg/results/calibration.txt'
    voxel_size = 224
    input_shape = [1,voxel_size, voxel_size, voxel_size]
    # generate_random_calibration_files(DATASET,'/workspace/mmsegmentation/projects/pcd_seg/results/npy',input_shape)
    # onnx2rknn(ONNX_MODEL,RKNN_MODEL,DATASET,input_shape)
    tflite2rknn(TFLITE_MODEL, RKNN_MODEL, input_shape)
    

