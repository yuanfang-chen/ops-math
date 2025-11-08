#!/usr/bin/python3
# -*- coding:utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# ======================================================================================================================
import torch
import numpy as np

def erf_test(x):
    """逐元素 erf，支持 fp16 / fp32"""
    x_tensor = torch.from_numpy(x)
    if x_tensor.dtype == torch.float16:
        input_fp32 = x_tensor.to(torch.float32)
        result_fp32 = torch.erf(input_fp32)
        result = result_fp32.to(torch.float16)
    elif x_tensor.dtype == torch.bfloat16:
        input_fp32 = x_tensor.to(torch.float32)
        result_fp32 = torch.erf(input_fp32)
        result = result_fp32.to(torch.bfloat16)
    else:
        result = torch.erf(x_tensor)
    return result.numpy()

def calc_expect_func(x, y=None):
    """返回 list[ndarray] 以兼容框架"""
    return [erf_test(x["value"]) ]

