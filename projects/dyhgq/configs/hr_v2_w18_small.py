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
        num_classes=4,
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

dataset_type = 'Dyhgq'
img_norm_cfg = dict(mean=[114.0, 114.0, 114.0], std=[58, 58, 58], to_rgb=True)
crop_size = (384, 128)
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
    dict(type='RandomRotate', prob=0.5, degree=15, pad_val=0, seg_pad_val=0),
    dict(
        type='Resize',
        img_scale=(crop_size[1], crop_size[0]),
        ratio_range=(0.75, 1.25),
        keep_ratio=keep_ratio),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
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

ds_train = dict(
    type=dataset_type,
    data_root=
    '/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ds_txt_file=
    "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/train.txt"
)
ds_val = dict(
    type=dataset_type,
    data_root=
    '/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=test_pipeline,
    ds_txt_file=
    "/data/zhaoxin_data/dataset/project_bianDian_defect_inspection/dianYanHuGan/annotations/20221112/sub_img_masks/val.txt"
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
resume_from = 'work_dirs/dyhgq/hrv2w18sFCN/iter_20000.pth'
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

runner = dict(type='IterBasedRunner', max_iters=80000)
checkpoint_config = dict(by_epoch=False, interval=1000, max_keep_ckpts=3)
evaluation = dict(interval=1000, metric='mIoU', pre_eval=True)
work_dir = 'work_dirs/dyhgq/hrv2w18sFCN_tmp'