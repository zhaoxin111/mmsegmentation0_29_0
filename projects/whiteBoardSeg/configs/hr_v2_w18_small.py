# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    type='EncoderDecoder',
    pretrained='open-mmlab://msra/hrnetv2_w18_small',
    resize_mode='nearest',
    backbone=dict(
        type='HRNet',
        norm_cfg=norm_cfg,
        norm_eval=False,
        frozen_stages=1,
        resize_mode='nearest',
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
        resize_mode='nearest',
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

dataset_type = 'Person'
img_norm_cfg = dict(mean=[114.0, 114.0, 114.0], std=[58, 58, 58], to_rgb=True)
crop_size = (224, 224)
reduce_zero_label = False
keep_ratio = False
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=reduce_zero_label),
    # mosaic 有问题
    # dict(
    #     type='RandomMosaic',
    #     prob=1.0,
    #     img_scale=(192, 192),
    #     center_ratio_range=(0.5, 1.5),
    #     pad_val=0,
    #     seg_pad_val=0),
    dict(
        type='Albu',
        transforms=[
            dict(
                type='AdvancedBlur',
                blur_limit=(3, 7),
                sigmaX_limit=(0.2, 1.0),
                sigmaY_limit=(0.2, 1.0),
                rotate_limit=90,
                beta_limit=(0.5, 8.0),
                noise_limit=(0.9, 1.1),
                always_apply=False,
                p=0.5),
            dict(
                type='ColorJitter',
                brightness=0.4,
                contrast=0.3,
                saturation=0.2,
                hue=0.2,
                always_apply=False,
                p=0.5),
            dict(
                type='CoarseDropout',
                max_holes=8,
                max_height=40,
                max_width=40,
                min_holes=1,
                min_height=10,
                min_width=10,
                p=0.5),
        ]),
    dict(type='RandomRotate', prob=0.5, degree=20, pad_val=0, seg_pad_val=0),
    dict(
        type='Resize',
        img_scale=(crop_size[1], crop_size[0]),
        ratio_range=(0.7, 1.3),
        keep_ratio=keep_ratio),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    # dict(type='PhotoMetricDistortion'),
    # dict(type='RandomBlur', prob=0.3),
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

ds_train = dict(
    type=dataset_type,
    data_root=
    '/home/zhaoxin/datasets/whiteboard/whiteBoard_seg/syn_wb_person_v4/',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ds_txt_file=
    "/home/zhaoxin/datasets/whiteboard/whiteBoard_seg/syn_wb_person_v4/train_img_mask_list.txt"
)
ds_val = dict(
    type=dataset_type,
    data_root=
    '/home/zhaoxin/datasets/whiteboard/whiteBoard_seg/syn_wb_person_v4/',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=test_pipeline,
    ds_txt_file=
    "/home/zhaoxin/datasets/whiteboard/whiteBoard_seg/syn_wb_person_v4/val_img_mask_list.txt"
)
data = dict(
    samples_per_gpu=16,
    workers_per_gpu=3,
    train=ds_train,
    val=dict(
        type=dataset_type,
        data_root=ds_val['data_root'],
        reduce_zero_label=reduce_zero_label,
        img_dir='images/test2014',
        ann_dir='annotations/test2014',
        pipeline=test_pipeline,
        ds_txt_file=ds_val['ds_txt_file']),
    test=dict(
        type=dataset_type,
        data_root=ds_val['data_root'],
        reduce_zero_label=reduce_zero_label,
        img_dir='images/test2014',
        ann_dir='annotations/test2014',
        pipeline=test_pipeline,
        ds_txt_file=ds_val['ds_txt_file']))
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

runner = dict(type='IterBasedRunner', max_iters=20000)
checkpoint_config = dict(by_epoch=False, interval=500, max_keep_ckpts=3)
evaluation = dict(interval=500, metric='mIoU', pre_eval=True)
work_dir = 'work_dirs/whiteBoardSeg/hrv2w18sFCN_albu_dsv4'