# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
resolution = 128
ignore_index = 4
img_padding = 0
fill_value = -1
in_channels = resolution
num_classes = 5
classes = ('bg', 'diaowu', 'diaobi', 'diaosheng','ignore')
label_map_dict = {3:0, 4:3, 5:0}
del_pcd_labels = []
pseudo_view = 'xz'
class_weight = [1, 3, 1, 2, 0]
rotation_axis = ''

img_norm_cfg = dict(mean=[0] * in_channels, std=[1] * in_channels, to_rgb=True)

model = dict(
    type='VoxelEncoderDecoder',
    ignore_index=ignore_index,
    loss_decode=dict(type='FocalLoss', class_weight=class_weight, ignore_index=ignore_index),
    num_classes=num_classes,
    resolution=resolution,
    base_r=8,
    in_channels=1,
    layers=[2,2,2,2],
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

dataset_type = 'Crane_pcd'

crop_size = (resolution, resolution)
reduce_zero_label = False
keep_ratio = True

train_pipeline = [
    dict(
        type='LoadPCD',
        img_padding=img_padding,
        in_channels=in_channels,
        fill_value=fill_value,
        is_training=True,
        pseudo_view=pseudo_view,
        label_map_dict=label_map_dict,
        resolution=resolution,
        ignore_label=ignore_index,
        del_pcd_labels=del_pcd_labels,
        rotation_axis=rotation_axis),
    dict(type='RandomFlip', prob=0.),
    # dict(type='Pad', size=crop_size, pad_val=-1, seg_pad_val=ignore_index),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='FormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]
test_pipeline = [
    # dict(type='LoadNPY', img_padding=img_padding),
    dict(
        type='LoadPCD',
        img_padding=img_padding,
        in_channels=in_channels,
        fill_value=fill_value,
        is_training=False,
        pseudo_view=pseudo_view,
        label_map_dict=label_map_dict,
        resolution=resolution,
        ignore_label=ignore_index,
        del_pcd_labels=del_pcd_labels,
        rotation_axis=rotation_axis),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(crop_size[1], crop_size[0]),
        # img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        flip=False,
        transforms=[
            # dict(type='Resize', keep_ratio=keep_ratio),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            # dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

ds_train_pcd_box = dict(
    type=dataset_type,
    data_root='',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ignore_index=ignore_index,
    classes=classes,
    ds_txt_file="projects/pcd_seg/dataset/4cls/4channels/pcd_box_train.txt")

ds_train_pcd9 = dict(
    type=dataset_type,
    data_root='',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ignore_index=ignore_index,
    classes=classes,
    ds_txt_file="projects/pcd_seg/dataset/4cls/4channels/pcd9.txt")

ds_val = dict(
    type=dataset_type,
    data_root='',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=test_pipeline,
    ignore_index=ignore_index,
    classes=classes,
    ds_txt_file="projects/pcd_seg/dataset/4cls/4channels/pcd10.txt")

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=[ds_train_pcd9, ds_train_pcd_box],
    val=ds_val,
    test=ds_val
    )
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
# optimizer = dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0005)
optimizer = dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01)
optimizer_config = dict()
lr_config = dict(
    policy='poly',
    power=0.9,
    min_lr=0.00001,
    by_epoch=False,
    warmup='linear',
    warmup_iters=1500,
    warmup_ratio=1e-6,
)
custom_hooks = [
    dict(
        type='ExpMomentumEMAHook',
        resume_from=None,
        momentum=0.0001,
        priority=49)
]
# load_from = 'work_dirs/pcd/4cls/yz/iter_10000.pth'
load_from = None

runner = dict(type='IterBasedRunner', max_iters=20000)
checkpoint_config = dict(by_epoch=False, interval=1000, max_keep_ckpts=1)
evaluation = dict(interval=1000, metric='mIoU', pre_eval=True, rescale=False)

work_dir = 'work_dirs/pcd/4cls/voxel_xz_debug'
# 使用正交深度分离卷积模拟3D卷积