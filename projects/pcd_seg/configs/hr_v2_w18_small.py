# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
ignore_index = 4
img_padding = 0
fill_value = -1
in_channels = 4
num_classes = 5
label_map_dict = {3: 0, 4: 1, 5: 3}
del_pcd_labels = []
pseudo_view = 'xz'
class_weight = [1, 3, 1, 3, 0]
is_rotation = True

img_norm_cfg = dict(mean=[0] * in_channels, std=[1] * in_channels, to_rgb=True)

model = dict(
    type='EncoderDecoder',
    pretrained='open-mmlab://msra/hrnetv2_w18_small',
    resize_mode='bilinear',
    backbone=dict(
        type='HRNet',
        in_channels=in_channels,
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
        dropout_ratio=0.2,
        num_classes=num_classes,
        use_DW=True,
        norm_cfg=norm_cfg,
        align_corners=False,
        ignore_index=ignore_index,
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=1.0,
                avg_non_ignore=True,
                class_weight=class_weight),
            # dict(type='DiceLoss', loss_weight=2.0,ignore_index=ignore_index)
        ]),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

dataset_type = 'Crane_pcd'
resolution = 224
crop_size = (resolution, resolution)
reduce_zero_label = False
keep_ratio = True
classes = ('bg', 'diaowu', 'diaobi', 'qianYinSheng', 'ignore')
train_pipeline = [
    # dict(type='LoadNPY', img_padding=img_padding),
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
        is_rotation=is_rotation),
    dict(type='RandomFlip', prob=0.),
    # dict(type='Pad', size=crop_size, pad_val=-1, seg_pad_val=ignore_index),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='DefaultFormatBundle'),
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
        is_rotation=is_rotation),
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
    data_root='',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ignore_index=ignore_index,
    classes=classes,
    ds_txt_file="projects/pcd_seg/dataset/4cls/4channels/train_pcd456.txt")
ds_train_2 = dict(
    type=dataset_type,
    data_root='',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=train_pipeline,
    ignore_index=ignore_index,
    classes=classes,
    ds_txt_file="projects/pcd_seg/dataset/4cls/4channels/low_diaowu_train.txt")

ds_val = dict(
    type=dataset_type,
    data_root='',
    reduce_zero_label=reduce_zero_label,
    img_dir=None,
    ann_dir=None,
    pipeline=test_pipeline,
    ignore_index=ignore_index,
    classes=classes,
    ds_txt_file="projects/pcd_seg/dataset/4cls/4channels/val_pcd456.txt")

data = dict(
    samples_per_gpu=16,
    workers_per_gpu=4,
    train=[ds_train, ds_train_2],
    val=ds_val,
    test=ds_val)
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(type='SGD', lr=0.002, momentum=0.9, weight_decay=0.0005)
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
load_from = 'work_dirs/pcd/new4cls_pcd456_pseudoXZ_ft/latest.pth'

runner = dict(type='IterBasedRunner', max_iters=10000)
checkpoint_config = dict(by_epoch=False, interval=1000, max_keep_ckpts=3)
evaluation = dict(interval=2000, metric='mIoU', pre_eval=True)
work_dir = 'work_dirs/pcd/new4cls_pcd456_pseudoXZ_ft2'
# 四分类 bg:0,diaowu:1,diaobi:2,qianYinSheng:3,ignore:4