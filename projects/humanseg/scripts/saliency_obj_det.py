import cv2
import mmcv
import os
import imageio
from tqdm import tqdm


def static_saliency_det():
    img_path = 'projects/humanseg/test_data/test_imgs/微信截图_20221112161751.png'
    img_name = os.path.basename(img_path)
    out_dir = 'projects/humanseg/results/saliency_det'

    mmcv.mkdir_or_exist(out_dir)
    image = cv2.imread(img_path)
    saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
    (success, saliencyMap) = saliency.computeSaliency(image)
    saliencyMap_Spectral = (saliencyMap * 255).astype("uint8")

    saliency = cv2.saliency.StaticSaliencyFineGrained_create()
    (success, saliencyMap) = saliency.computeSaliency(image)
    saliencyMap_FineGrained = (saliencyMap * 255).astype("uint8")
    cv2.imwrite(
        os.path.join(out_dir, 'Spectral_' + img_name), saliencyMap_Spectral)
    cv2.imwrite(
        os.path.join(out_dir, 'FineGrained_' + img_name),
        saliencyMap_FineGrained)


def motion_saliency():
    video_path = 'projects/humanseg/test_data/videos/WIN_20221112_14_05_17_Pro.mp4'
    result_mask_path = 'projects/humanseg/results/movingObj_det/WIN_20221112_14_05_17_Pro_saliency.mp4'
    reader = imageio.get_reader(video_path)
    fps = reader.get_meta_data()['fps']
    writer_mask = imageio.get_writer(result_mask_path, fps=fps)
    size = list(reader.get_meta_data()['size'])
    duration = int(reader.get_meta_data()['duration'])
    saliency = None
    cnt = 0
    nframe = int(fps * duration)
    for i in tqdm(range(nframe)):
        frame = reader.get_data(i)
        if i > fps * 5: break
        if saliency is None:
            saliency = cv2.saliency.MotionSaliencyBinWangApr2014_create()
            saliency.setImagesize(frame.shape[1], frame.shape[0])
            saliency.init()

        # convert the input frame to grayscale and compute the saliency
        # map based on the motion model
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        (success, saliencyMap) = saliency.computeSaliency(gray)
        saliencyMap = (saliencyMap * 255).astype("uint8")
        writer_mask.append_data(saliencyMap)


# static_saliency_det()
motion_saliency()