""" 
该版本做了以下修改
1）优化配网数据标注
2）调大mask生成时导线宽度
3）cv2.line 绘制线类型调整为抗锯齿类型
"""

# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    type='EncoderDecoder',
    pretrained='open-mmlab://msra/hrnetv2_w18_small',
    resize_mode='bilinear',
    backbone=dict(
        type='HRNet',
        norm_cfg=norm_cfg,
        norm_eval=False,
        resize_mode='bilinear',
        extra=dict(
            stage1=dict(
                num_modules=1,
                num_branches=1,
                block='BOTTLENECK',
                num_blocks=(2, ),
                num_channels=(64, )),
            stage2=dict(
                num_modules=1,
                num_branches=2,
                block='BASIC',
                num_blocks=(2, 2),
                num_channels=(18, 36)),
            stage3=dict(
                num_modules=3,
                num_branches=3,
                block='BASIC',
                num_blocks=(2, 2, 2),
                num_channels=(18, 36, 72)),
            stage4=dict(
                num_modules=2,
                num_branches=4,
                block='BASIC',
                num_blocks=(2, 2, 2, 2),
                num_channels=(18, 36, 72, 144)))),
    decode_head=dict(
        type='FCNHead',
        resize_mode='bilinear',
        in_channels=[18, 36, 72, 144],
        in_index=(0, 1, 2, 3),
        channels=270,
        input_transform='resize_concat',
        kernel_size=5,
        num_convs=3,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=2,
        use_DW=True,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            dict(type='DiceLoss', loss_weight=2.0)
        ]),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

dataset_type = 'Cable'
img_norm_cfg = dict(mean=[114.0, 114.0, 114.0], std=[58, 58, 58], to_rgb=True)
crop_size = (1280, 640)
reduce_zero_label = False
keep_ratio = False
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=reduce_zero_label),
    dict(type='RandomRotate', prob=0.5, degree=15, pad_val=0, seg_pad_val=0),
    dict(
        type='Resize',
        img_scale=(crop_size[1], crop_size[0]),
        ratio_range=(0.75, 1.25),
        keep_ratio=keep_ratio),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    # dict(type='PhotoMetricDistortion'),
    dict(type='RandomBlur', prob=0.3),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=0),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(crop_size[1], crop_size[0]),
        # img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=keep_ratio),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

ds_train_ttpla = dict(
    type=dataset_type,
    data_root=
    '/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/cable_patch_data',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ds_txt_file=
    "/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/cable_patch_data/train.txt"
)
ds_train_peiwang_set0to2 = dict(
    type=dataset_type,
    data_root=
    '/data/zhaoxin_data/dataset/Cable/peiWang/patch',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ds_txt_file=
    "/data/zhaoxin_data/dataset/Cable/peiWang/patch/train.txt"
)

ds_train_pldu = dict(
    type=dataset_type,
    data_root= '',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ds_txt_file=
    "/data/zhaoxin_data/dataset/Cable/PLDU_Dataset/train/valid_train_imgMask.txt"
)

ds_val_ttpla = dict(
    type=dataset_type,
    data_root=
    '/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/cable_patch_data',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=test_pipeline,
    ds_txt_file=
    "/data/zhaoxin_data/dataset/Cable/TTPLA/data_original_size_v1/data_original_size/cable_patch_data/val.txt"
)

ds_val_peiwang_set0to2 = dict(
    type=dataset_type,
    data_root=
    '/data/zhaoxin_data/dataset/Cable/peiWang/patch',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=test_pipeline,
    ds_txt_file=
    "/data/zhaoxin_data/dataset/Cable/peiWang/patch/val.txt"
)
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=[ds_train_pldu],
    val=[ds_val_ttpla,ds_val_peiwang_set0to2],
    test=ds_val_peiwang_set0to2
    )
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0005)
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

runner = dict(type='IterBasedRunner', max_iters=40000)
checkpoint_config = dict(by_epoch=False, interval=1000, max_keep_ckpts=3)
evaluation = dict(interval=1000, metric='mIoU', pre_eval=True)
work_dir = 'work_dirs/cable/hrv2w18sFCN_s_TTPLA_pldu_peiwang0to2_v2'
load_from = 'work_dirs/cable/hrv2w18sFCN_s_TTPLA/latest.pth'
