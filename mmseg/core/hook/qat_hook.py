# -*- coding: utf-8 -*-
"""
Author: Jieson
Date: 2022-09-30 03:50:36
LastEditors: jieson
LastEditTime: 2022-11-23 20:11:52
FilePath: /project/mmdetection/mmdet/core/hook/qat_hook.py
"""
from multiprocessing import dummy
import torch
import torch.nn as nn
import torch.quantization as quantization
from tinynn.graph.quantization.quantizer import QATQuantizer
from tinynn.graph.tracer import model_tracer

from mmcv.runner.hooks import HOOKS, Hook

__IN_QUANTIZATION = False


def is_in_quantization():
    global __IN_QUANTIZATION
    return __IN_QUANTIZATION


def set_in_quantization():
    global __IN_QUANTIZATION
    assert __IN_QUANTIZATION is False
    __IN_QUANTIZATION = True


def _replace_relu(module):
    for m in module.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False


def _specify_ddp_gpu_num(module):
    for m in module.modules():
        if isinstance(m, nn.SyncBatchNorm):
            m._specify_ddp_gpu_num(1)


def _prepare_qat_model(model,
                       input_shape,
                       backend='qnnpack',
                       use_syncbn=False,
                       asymmetric=True,
                       per_tensor=True,
                       rounding_mode="pytorch",
                       logger=None,
                       export_onnx=False,
                       disable_requantization_for_cat=True):
    # replace relu
    _replace_relu(model)
    # model.fuse_model()
    # import pdb; pdb.set_trace()
    dummy_input = torch.randn(input_shape)
    backbone = model.backbone
    with model_tracer():
        quantizer = QATQuantizer(
            backbone,
            dummy_input,
            config={
                "rewrite_graph": False,
                "backend": backend,
                "asymmetric": asymmetric,
                "per_tensor": per_tensor,
                "rounding_mode": rounding_mode,
                'disable_requantization_for_cat':
                disable_requantization_for_cat
            },
            work_dir="out",
        )
        backbone = quantizer.quantize()
        model.backbone = backbone
    if logger is not None:
        logger.info("QUANTIZATION MODEL:\n{}".format(model))
    # model.qconfig = quantization.get_default_qat_qconfig(
    #     torch.backends.quantized.engine)
    # quantization.prepare_qat(model, inplace=True)
    if use_syncbn:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        # _specify_ddp_gpu_num(model) # TODO
    if export_onnx:
        return quantizer


@HOOKS.register_module()
class QuantifyHook(Hook):

    def __init__(self,
                 num_observer_update_epochs=-1,
                 num_batch_norm_update_epochs=-1,
                 backend='qnnpack',
                 use_syncbn=False,
                 asymmetric=True,
                 per_tensor=True,
                 rounding_mode="pytorch",
                 input_shape=(1, 3, 640, 640),
                 disable_requantization_for_cat=True):
        self.num_observer_update_epochs = num_observer_update_epochs
        self.num_batch_norm_update_epochs = num_batch_norm_update_epochs
        self.backend = backend
        self.use_syncbn = use_syncbn
        self.asymetric = asymmetric
        self.per_tensor = per_tensor
        self.rounding_mode = rounding_mode
        self.input_shape = input_shape
        self.disable_requantization_for_cat = disable_requantization_for_cat

    def before_run(self, runner):
        model = runner.model
        if hasattr(model, "module"):
            model = model.module
        _prepare_qat_model(
            model,
            self.input_shape,
            self.backend,
            self.use_syncbn,
            self.asymetric,
            self.per_tensor,
            self.rounding_mode,
            runner.logger,
            disable_requantization_for_cat=self.disable_requantization_for_cat)
        # model.apply(quantization.enable_observer)
        # model.apply(quantization.enable_fake_quant)
        if self.num_observer_update_epochs == -1:
            self.num_observer_update_epochs = runner.max_epochs
        if self.num_batch_norm_update_epochs == -1:
            self.num_batch_norm_update_epochs = runner.max_epochs

    def after_train_epoch(self, runner):
        model = runner.model
        if hasattr(model, "module"):
            model = model.module
        with torch.no_grad():
            if runner.epoch + 1 >= self.num_observer_update_epochs:
                model.apply(quantization.disable_observer)

            if runner.epoch + 1 >= self.num_batch_norm_update_epochs:
                model.apply(nn.intrinsic.qat.freeze_bn_stats)

    def after_run(self, runner):
        model = runner.model
        if hasattr(model, "module"):
            model = model.module
        with torch.no_grad():
            model.apply(quantization.disable_observer)
            model.apply(nn.intrinsic.qat.freeze_bn_stats)
