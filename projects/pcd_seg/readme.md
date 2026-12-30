# 吊装场景点云语义分割（Livox · ViewXY）

项目将实采 Livox 点云和仿真点云统一到正视视角，用二维 HRNet + FCN 预测三维体素类别，再把标签查回原始点。业务类别为背景、吊物、吊臂和吊绳。当前主线使用 [FP32 微调配置](configs/hrw18_fcn_2D_ftlivox_viewXY.py) 和 [QAT 配置](configs/hrw18_fcn_2D_ftlivox_viewXY_qat.py)，部署目标为 RK3588。下文命令均从 **mmsegmentation 仓库根目录**执行。

## 环境与首次检查

2025-12-27 的 FP32 日志记录了 Python 3.10.18、PyTorch 1.13.1+cu117、TorchVision 0.14.1+cu117、CUDA Toolkit 11.8、OpenCV 4.12.0、mmcv-full 1.6.2 和本仓库的 MMSegmentation 0.29.0。仓库[版本检查](../../mmseg/__init__.py)要求 `1.3.13 <= mmcv < 1.7.0`。本机训练环境为 `mmsegv0`，另有 NumPy 1.24.3、TinyNeuralNetwork 0.1.0.20250722032800 和 TensorFlow 2.14.0。普通训练也会导入 [QAT hook](../../mmseg/core/hook/qat_hook.py)，需要能导入 `tinynn`。

已有环境可按下例检查。迁移时一并保存环境清单和本地可编辑安装的 TinyNeuralNetwork 源码，在新环境安装匹配的依赖后用 `python -m pip install -e .` 注册本仓库。

```bash
conda activate mmsegv0
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -c "import torch, mmcv, mmseg, tinynn; print(torch.__version__, mmcv.__version__, mmseg.__file__, tinynn.__file__)"
```

下面关闭随机增强，各取一帧走训练管线。末段用已有权重在 CPU 上对第一帧 Livox 做前向检查，只有数据时可跳过末段。

```bash
python - <<'PY'
from mmcv import Config
from mmseg.datasets import build_dataset
from mmseg.apis import init_segmentor
import torch

cfg = Config.fromfile('projects/pcd_seg/configs/hrw18_fcn_2D_ftlivox_viewXY.py')
for i, ds in enumerate(cfg.data.train):
    ds.pipeline[0].is_training = False
    dataset = build_dataset(ds)
    sample = dataset[0]
    x, y = sample['img'].data, sample['gt_semantic_seg'].data
    assert x.shape == (224, 224, 224) and y.shape == (1, *x.shape)
    assert x.sum() > 0 and torch.equal(x.bool(), y[0] != 4)
    print(ds.ds_txt_file, len(dataset), int(x.sum()))
    if i == 0:
        livox = x.unsqueeze(0)

# 本环境的 SyncBN 需要 GPU，CPU 检查时改用普通 BN 加载相同的统计量。
cfg.model.backbone.norm_cfg.type = 'BN'
cfg.model.decode_head.norm_cfg.type = 'BN'
model = init_segmentor(cfg, cfg.work_dir + '/iter_6000.pth', device='cpu')
with torch.no_grad():
    logits = model.forward_dummy(livox)
assert logits.shape == (1, 5, 224, 50176)
print(logits.shape)
PY
```

## 数据集和标注

[Crane_pcd](../../mmseg/datasets/pcd_crane.py) 逐行读取 `ds_txt_file`，一行一个点云 TXT 路径，不加表头、空行或注释。点云用 `np.loadtxt` 读取，每行一个点，空白分隔的四列为 `x y z label`，第四列是原始类别 ID。清单目录名 `4channels` 指的是数据文件，模型输入有 224 个通道。

两阶段均拼接 `projects/pcd_seg/dataset/4cls/4channels/` 下的六份清单。交接时共 14,947 条，数量与训练日志一致。

| 清单 | 条数 | 来源目录 |
| --- | ---: | --- |
| `livox_trainv1_onlydiaowu.txt` | 4,499 | 实采 `bohai_data` |
| `pcd_box_train.txt` | 871 | 仿真 `pcd_box`、`pcd_box2` |
| `pcd9.txt` | 3,673 | 仿真 `pcd9` |
| `pcd10.txt` | 3,540 | 仿真 `pcd10` |
| `pcd11.txt` | 503 | 仿真 `pcd11` |
| `pcd_bigbox.txt` | 1,861 | 仿真 `pcd_bigbox` |

清单内使用绝对路径。换机时需挂载同路径或批量替换清单前缀，仅修改 `data_root` 无法重定向这些路径。[LoadPCD](../../mmseg/datasets/pipelines/loading.py) **按文件路径是否包含 `propagated_merged_labeled_pcd` 分流**，改名会导致实采数据走仿真分支。

- 实采根目录为 `/workspace/datasets/project_leser_eye/bohai_data/`。每个 `<bag>/propagated_merged_labeled_pcd/image_*.txt` 对应 `<bag>/ground_coefficients.txt`。首行用逗号分隔，读取前三个数作为 Livox 地面法向量，需非零并朝上。
- 仿真根目录为 `/workspace/3D/Crane_LiDAR_simulation/results/pcd/`。每个 `<批次>/lidar/<帧名>.txt` 对应 `<批次>/json/<帧名>.json`，需有 `lidar_R`（3×3）和 `lidar_pos`（三维位置）。
- [process_data.py](scripts/process_data.py) 的 `gen_livox_dataset()` 筛选吊臂点数 ≥ 60、存在地面文件且吊物点数 > 10 的帧，打乱后写入 **`livox_trainv1.txt`**。默认输出名与训练清单不同，重新生成时先核对路径和样本划分。

### 原始标签到模型标签

| 模型 ID | 配置类别 | Livox / PSAT 原始 ID | 仿真原始 ID |
| ---: | --- | --- | --- |
| 0 | bg 背景 | 0 背景、1 地面 | 0 背景、3 人、5 牵引绳 |
| 1 | diaowu 吊物 | 4 | 1 |
| 2 | diaobi 吊臂 | 2 | 2 |
| 3 | diaosheng 吊绳 | 3 | 4 |
| 4 | ignore 忽略 | 空体素 | 空体素 |

特别注意原始 ID 4 在两种数据中含义不同。实采映射写在 `process_livox_pcd`，仿真映射由 `LoadPCD` 传入 `{3: 0, 4: 3, 5: 0}`，仅改配置中的 `label_map_dict` 不会改变这两条分支。模型保留 5 个输出，`ignore_index=4`，FocalLoss 类别权重为 `[1, 3, 1, 2, 0]`。

## 坐标系和体素化

以下按 [pcd_utils.py](../../mmseg/utils/pcd_utils.py) 的实际执行顺序说明。点按行存储，旋转写作 `P @ R.T`。统一后的 RDF 坐标为 **X 向右、Y 向下、Z 向前**，XZ 是水平面，越高的点 Y 越小。`pseudo_view='xy'` 表示正视，沿 Z 方向分层。

1. **实采**。Livox 的 X 向前、Y 向左、Z 向上。`livox2camera` 将点和地面法向量都变换为 `(X, Y, Z) = (-y_livox, -z_livox, x_livox)`。例如雷达正前方 `(10, 0, 0)` 先变为 `(0, 0, 10)`。再将法向量旋到 `(0, -1, 0)`，执行 `Y -= max(Y)`。这里用最低点置零，平面系数第四项不参与平移，低处离群点会影响结果。
2. **仿真**。输入已经是 RDF。`correct_pcd_orientation` 用 `lidar_R.T @ [0, -1, 0]` 求局部上方向，将其旋到 `[0, -1, 0]`，然后加 `lidar_pos`。此分支没有再减 `max(Y)`。
3. **训练增强**。两种数据各有 50% 概率加标准差 0.15 的高斯噪声，另有 50% 概率随机保留 70% 的点。实采仅对原始 ID < 3 的点采样，仿真对全部点采样。仿真在姿态校正前增强，实采在校正后增强。XY 分支虽采样了 `r_y`，最终视角矩阵为单位阵，未应用随机偏航，`RandomFlip` 概率也为 0。
4. **裁剪范围**。取吊臂 Y 最大的点作为底端。吊物点数 **> 50** 时以吊物均值为中心，否则用吊臂 Y 最小的点。半径 `r` 为底端到中心在 XZ 平面的距离，训练时再乘 0.6～1.5 的均匀随机因子。X、Z 分别取中心 ± r，Y 取全帧最小和最大值。检查增强后仍有吊臂点、`r > 0` 且 Y 有跨度，否则可能出现空数组求极值或除零。
5. **离散化**。`pcd2voxel` 对每轴计算 `round(223 * (坐标 - 下界) / (上界 - 下界))`，任一索引超出 0～223 即丢弃。体素的物理尺寸随帧变化。同一体素只保存一个标签，重复索引直接赋值，没有投票。空体素输入 0、标签 4，有点的体素输入 1。

### 模型输入、输出和点级回填

`pcd2voxel` 先按 `[X,Y,Z]` 写入，两个处理函数再做 `transpose(2,1,0)`。[FormatBundlePCD](../../mmseg/datasets/pipelines/formatting.py) 保持顺序，归一化均值 0、标准差 1。二维卷积在 XY 平面运行，Z 作为输入通道，保留同一 XY 位置的不同深度。

| 阶段 | 形状和含义 |
| --- | --- |
| 输入 | `[B,224,224,224]`，依次为批次、Z、Y、X |
| 训练标签 | `[B,1,224,224,224]`，末三维同输入 |
| [FCNHead_occupancy_v2](../../mmseg/models/decode_heads/fcn_head.py) | 融合 HRNet 四个尺度，双线性上采样后整理为 `[B,5,224,50176]`，最后一维为 `Y * 224 + X` |
| 类别预测 | `logits.argmax(1).reshape(-1,224,224,224)`，得到 `[B,Z,Y,X]` |

回填时保留 `pcd2voxel(..., debug=True)` 返回的 `coord_tuples` 和 `valid_mask`。前者是有效点的 `(ix, iy, iz)`，应读取 `pred[b, iz, iy, ix]`，再按 `valid_mask` 放回对应点。若要保留原始坐标，进入预处理前先复制点云并保留过滤索引。三个维度长度相同，轴顺序错误也能通过形状检查。

## 训练、量化与部署

### 1. FP32 微调

以下用两张 GPU 示范分布式启动。两个阶段均使用 SyncBN、每卡 4 个样本和 4 个加载进程、AdamW（初始学习率 `5e-5`）、poly 学习率策略和 EMA。更改卡数时注意全局批量变化。

```bash
FP=projects/pcd_seg/configs/hrw18_fcn_2D_ftlivox_viewXY.py
QAT=projects/pcd_seg/configs/hrw18_fcn_2D_ftlivox_viewXY_qat.py
bash tools/dist_train.sh "$FP" 2
```

- 默认从 `work_dirs/pcd/4cls/livox_ft_v3/iter_6000.pth` 加载权重，模型还配置了 `open-mmlab://msra/hrnetv2_w18_small`，离线环境需检查预训练缓存。`load_from` 用于初始化，断点续训用 `--resume-from <checkpoint>`。
- 训练 6,000 次，输出到 `work_dirs/pcd/4cls/livox_ft_v3_viewXY/`。两阶段均每 1,000 次保存，`max_keep_ckpts=1`。加载带 EMA 的权重时可能提示多余的 `ema_*` 键，仍需核对普通模型参数是否缺失。

### 2. 重构并进行量化感知训练（QAT）

[ptq.py](scripts/ptq.py) 使用 TinyNN 将 FP32 网络重写为可量化计算图。项目将整张图注册为 [HR18s_FCN_v2](../../mmseg/models/backbones/hrw18_fcn_regen_v2.py)，QAT 解码头透传预测并计算损失，由 `QuantifyHook` 准备伪量化。更换网络、类别数或分辨率时，需重新生成并同步注册实现，当前实现写死了 224 和 5。

```bash
python -c "from projects.pcd_seg.scripts.ptq import regen_model; regen_model()"
```

该函数读取 FP32 输出目录的配置快照和 `iter_6000.pth`，强制重写 `regen_hrw18s_occupancy/`。先确认生成的 `encoderdecoder_occupancy_q.py` 与注册实现一致，且 `encoderdecoder_occupancy_q.pth` 存在，再运行下列命令。

```bash
bash tools/dist_train.sh "$QAT" 2
```

QAT 的 `model.pretrained` 指向重构权重，`load_from` 仍指向原 FP32 的 `iter_6000.pth`。历史 QAT 日志中后一次加载出现了缺失键和多余键，原网络与重构网络命名不同，需单独确认重构权重加载成功。QAT 使用 qnnpack、非对称逐张量量化，训练 1,000 次，输出到 `work_dirs/pcd/4cls/livox_ft_v3_viewXY_qat/`。配置沿用了 1,500 次 warmup，覆盖整个 QAT 阶段。

### 3. 导出 TFLite 和 RKNN

当前脚本主线为 **PyTorch QAT → TFLite → RKNN**。检查脚本中的固定路径，尤其是更换过 `work_dir` 时。以下命令会写入已有输出目录。

```bash
# mmsegv0 环境，需要 CUDA。默认调用 convert_QAT_model()
python projects/pcd_seg/scripts/ptq.py

# 本机 rknn 环境安装了 rknn-toolkit2 2.3.2
conda activate rknn
python projects/pcd_seg/scripts/convert2rknn.py
```

- 导出读取 QAT 配置快照和 `iter_1000.pth`，生成 `qat_int8.tflite`。[convert2rknn.py](scripts/convert2rknn.py) 直接加载 TFLite，目标 `rk3588`，`do_quantization=False`，生成 `qat_int8.rknn`。
- RKNN 导出后还会读取 `/workspace/3D/project_laser_eye_pcd_segmentation/input_data.npy` 做推理并覆盖当前目录的 `output_data.npy`。迁移时先替换测试输入路径。若此步报错，分开检查模型是否已导出和运行时是否正常。
- 本机 QAT 目录中留存的文件名为 `model_pcd_seg_qat_int8_20251229.tflite` 和 `model_pcd_seg_qat_int8_20251229.rknn`。已核对这份 TFLite 的输入为 float32 `[1,224,224,224]`，输出为 float32 `[1,5,224,50176]`。INT8 指内部量化，接入时分别查询各后端的接口类型和布局。
- 历史方案使用 `python -m tf2onnx.convert --opset 11 --tflite qat_int8_woUp.tflite --output qat_woUp.onnx` 后再转 RKNN。该方案使用旧版去上采样模型。此前直接从 PyTorch 经 ONNX 转 RKNN 曾引入额外算子，切换路线前需重新测量板端耗时。

### 4. 推理验收

[scripts/test.py](scripts/test.py) 当前主入口用随机输入导出 FP32 ONNX，`pred_occupancy` 调用已注释。该函数保留旧实验的固定裁剪、转置和回填逻辑，主入口仍设 `pseudo_view='yz'`、`is_livox=False`，函数默认 `num_classes=6`。直接启用无法复现 ViewXY 训练预处理。

建议用同一帧保存校正后的点云、裁剪边界、有效点索引和输入张量。先对比 FP32、TFLite、RKNN 在同一输入下的有效体素预测，再检查回填到原始点云后的吊物、吊臂、吊绳位置。最后用独立场景评测各类 IoU 和板端耗时，并记录所用权重、模型文件和预处理版本。
