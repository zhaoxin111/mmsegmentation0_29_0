# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    type='EncoderDecoder',
    pretrained=None,
    resize_mode='bilinear',
    backbone=dict(
        type='EfficientNetLite',
        model_name='efficientnet_lite1',
        out_stages=(1, 2, 4, 6),
        activation="ReLU6",
        pretrain=True,
        norm_func=norm_cfg['type'],
        bn_eps=1e-5,
        bn_momentum=0.1),
    decode_head=dict(
        type='FCNHead',
        resize_mode='nearest',
        in_channels=[24, 40, 112, 320],
        in_index=(0, 1, 2, 3),
        channels=128,
        input_transform='resize_concat',
        kernel_size=5,
        num_convs=2,
        concat_input=False,
        dropout_ratio=-1,
        num_classes=2,
        use_DW=True,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            dict(
                type='LovaszLoss',
                # classes=[1],
                loss_weight=1.0,
                per_image=False,
                reduction='none')
        ]),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

dataset_type = 'Person'
# classes = ('person', )
img_norm_cfg = dict(mean=[114, 114, 114], std=[57, 57, 57], to_rgb=True)
crop_size = (192, 192)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='RandomRotate', prob=0.5, degree=15),
    dict(type='Resize', img_scale=(192, 192), ratio_range=(0.8, 2.0)),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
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
    reduce_zero_label=False,
    img_dir='images/train2014',
    ann_dir='annotations/train2014',
    # classes=classes,
    pipeline=train_pipeline)

ds_P3M_10k_train = dict(
    type=dataset_type,
    data_root='/home/zhaoxin/datasets/human_seg/P3M-10k/',
    reduce_zero_label=False,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ds_txt_file="/home/zhaoxin/datasets/human_seg/P3M-10k/new_train.txt")

ds_cocostuff164k_person_train = dict(
    type=dataset_type,
    data_root=
    '/data/zhaoxin_data/dataset/human/human_segmentation/cocostuff164k/prepared/person/',
    reduce_zero_label=False,
    img_dir='images/train2017',
    ann_dir='annotations/train2017',
    pipeline=train_pipeline,
    ds_txt_file=None)

ds_Supervisely_train = dict(
    type=dataset_type,
    data_root='/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely',
    reduce_zero_label=False,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ds_txt_file=
    "/data/zhaoxin_data/dataset/human/human_segmentation/Supervisely/train_file.txt"
)
# ds_OCHuman_train = dict(
#     type=dataset_type,
#     data_root='/home/zhaoxin/datasets/human_seg/OCHuman/',
#     reduce_zero_label=False,
#     img_dir=None,
#     ann_dir=None,
#     pipeline=train_pipeline,
#     ds_txt_file="/home/zhaoxin/datasets/human_seg/OCHuman/train_pair.txt")

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=2,
    train=[
        ds_cocostuff164k_person_train, ds_P3M_10k_train, ds_Supervisely_train
    ],
    val=dict(
        type=dataset_type,
        data_root='/home/zhaoxin/datasets/cocostuff_10k/person/',
        reduce_zero_label=False,
        img_dir='images/test2014',
        ann_dir='annotations/test2014',
        # classes=classes,
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        data_root='/home/zhaoxin/datasets/cocostuff_10k/person/',
        reduce_zero_label=False,
        img_dir='images/test2014',
        ann_dir='annotations/test2014',
        # classes=classes,
        pipeline=test_pipeline))
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(type='SGD', lr=0.03, momentum=0.9, weight_decay=0.0005)
optimizer_config = dict()
lr_config = dict(policy='poly', power=0.9, min_lr=0.00001, by_epoch=False)
runner = dict(type='IterBasedRunner', max_iters=300000)
checkpoint_config = dict(by_epoch=False, interval=30000)
evaluation = dict(interval=5000, metric='mIoU', pre_eval=True)
work_dir = 'work_dirs/cocoP3mSup_FCNEffLite1_BBN_CELovasz'