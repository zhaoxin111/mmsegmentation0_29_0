# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    type='EncoderDecoder',
    pretrained=None,
    resize_mode='bilinear',
    backbone=dict(
        type='HRNet',
        norm_cfg=norm_cfg,
        norm_eval=False,
        resize_mode='nearest',
        extra=dict(
            stage1=dict(
                num_modules=1,
                num_branches=1,
                block='BOTTLENECK',
                num_blocks=(1, ),
                num_channels=(32, )),
            stage2=dict(
                num_modules=1,
                num_branches=2,
                block='BASIC',
                num_blocks=(2, 2),
                num_channels=(16, 32)),
            stage3=dict(
                num_modules=1,
                num_branches=3,
                block='BASIC',
                num_blocks=(2, 2, 2),
                num_channels=(16, 32, 64)),
            stage4=dict(
                num_modules=1,
                num_branches=4,
                block='BASIC',
                num_blocks=(2, 2, 2, 2),
                num_channels=(16, 32, 64, 128)))),
    decode_head=dict(
        type='FCNHead',
        resize_mode='nearest',
        in_channels=[16, 32, 64, 128],
        in_index=(0, 1, 2, 3),
        channels=240,
        input_transform='resize_concat',
        kernel_size=1,
        num_convs=1,
        concat_input=False,
        dropout_ratio=-1,
        num_classes=2,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            dict(type='DiceLoss')
        ]),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

dataset_type = 'Person'
# classes = ('person', )
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
reduce_zero_label = False
crop_size = (192, 192)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=reduce_zero_label),
    dict(type='RandomRotate', prob=0.5, degree=15),
    dict(type='Resize', img_scale=(192, 192), ratio_range=(0.8, 2.0)),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=0),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(192, 192),
        # img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

ds_cocostuff10k_person_train = dict(
    type=dataset_type,
    data_root='/home/zhaoxin/datasets/cocostuff_10k/person/',
    reduce_zero_label=reduce_zero_label,
    img_dir='images/train2014',
    ann_dir='annotations/train2014',
    # classes=classes,
    pipeline=train_pipeline)

ds_P3M_10k_train = dict(
    type=dataset_type,
    data_root='/home/zhaoxin/datasets/human_seg/P3M-10k/',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ds_txt_file="/home/zhaoxin/datasets/human_seg/P3M-10k/new_train.txt")

ds_cocostuff164k_person_train = dict(
    type=dataset_type,
    data_root=
    '/data/zhaoxin_data/dataset/human/human_segmentation/cocostuff164k/prepared/person/',
    reduce_zero_label=reduce_zero_label,
    img_dir='images/train2017',
    ann_dir='annotations/train2017',
    pipeline=train_pipeline,
    ds_txt_file=None)

ds_Supervisely_train = dict(
    type=dataset_type,
    data_root='/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ds_txt_file=
    "/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/train_file.txt"
)
# ds_OCHuman_train = dict(
#     type=dataset_type,
#     data_root='/home/zhaoxin/datasets/human_seg/OCHuman/',
#     reduce_zero_label=reduce_zero_label,
#     img_dir=None,
#     ann_dir=None,
#     pipeline=train_pipeline,
#     ds_txt_file="/home/zhaoxin/datasets/human_seg/OCHuman/train_pair.txt")

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=2,
    train=[
        ds_P3M_10k_train, ds_cocostuff164k_person_train, ds_Supervisely_train
    ],
    val=dict(
        type=dataset_type,
        data_root='/home/zhaoxin/datasets/cocostuff_10k/person/',
        reduce_zero_label=reduce_zero_label,
        img_dir='images/test2014',
        ann_dir='annotations/test2014',
        # classes=classes,
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        data_root='/home/zhaoxin/datasets/cocostuff_10k/person/',
        reduce_zero_label=reduce_zero_label,
        img_dir='images/test2014',
        ann_dir='annotations/test2014',
        # classes=classes,
        pipeline=test_pipeline))
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = 'work_dirs/coco_p3m_sup_pphrv1m_baseline/latest.pth'
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005)
optimizer_config = dict()
lr_config = dict(policy='poly', power=0.9, min_lr=0.00001, by_epoch=False)
runner = dict(type='IterBasedRunner', max_iters=80000)
checkpoint_config = dict(by_epoch=False, interval=8000)
evaluation = dict(interval=8000, metric='mIoU', pre_eval=True)
work_dir = 'work_dirs/coco_p3m_sup_pphrv1m_reduce1True_BBN'