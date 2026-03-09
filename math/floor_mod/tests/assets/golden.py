#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import numpy as np
import torch

__golden__ = {
  	"kernel": {
  	    "floor_mod": "floor_mod_golden"
  	    }
  	}

def numpy_to_torch_tensor(x_np):
    """
    Convert numpy array to torch tensor, handling bfloat16 specifically.
    """
    dtype_name = x_np.dtype.name
    if dtype_name == "bfloat16":
        return torch.from_numpy(x_np.astype(np.float32)).to(torch.bfloat16)
    else:
        return torch.from_numpy(x_np)

def broadcast_to_maxshape(shapes: list):
    """
    produce broadcast shape
    for example:
        input: shape is [[2, 3], [3, 2, 1], [3, 1, 3]]
        output: [1, 2, 3], [3, 2, 1], [3, 1, 3], [3, 2, 3]
    """
    def _max(_shape):
        no_one_shape = [s for s in _shape if s != 1]
        if len(no_one_shape) == 0:
            max_value = 1
        else:
            max_value = no_one_shape[0]
        return max_value
    max_dim_length = max(len(list(shape)) for shape in shapes)
    input_shapes = []
    for shape in shapes:
        input_shapes.append([1 for _ in range(max_dim_length - len(shape))] + list(shape))
    input_shapes = list(map(list, zip(*input_shapes)))
    max_shape = [_max(shape) for shape in input_shapes]
    input_shapes = list(map(list, zip(*input_shapes)))
    return (*input_shapes, max_shape)

def floor_mod_golden(input_x1, input_x2,
                     **kwargs):
    '''
    Kernel golden for floor_mod.
    All the parameters follow @floor_mod_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
  	    input_formats, output_formats, input_ori_formats, output_ori_formats,
  	    input_dtypes, output_dtypes.
    '''
    type_int = [torch.int64, torch.int32]
    type_float = [torch.float, torch.float16, torch.bfloat16]

    # 除零保护
    _, _, res_shape = broadcast_to_maxshape([input_x1.shape, input_x2.shape])
    X2_broadcast = np.broadcast_to(input_x2, res_shape)
    zero_X2_broadcast_idx = np.where(X2_broadcast == 0)

    zero_idx = np.where(input_x2 == 0)
    if zero_idx:
        input_x2[zero_idx] = 1
    
    input_x1_dtype = input_x1.dtype
    input_x1 = numpy_to_torch_tensor(input_x1)
    input_x2 = numpy_to_torch_tensor(input_x2)
    res = torch.remainder(input_x1, input_x2)

    # 除零保护
    if zero_idx:
        input_x2[zero_idx] = 0
        if res.dtype in type_int:
            res[zero_X2_broadcast_idx] = -1
        if res.dtype in type_float:
            res[zero_X2_broadcast_idx] = torch.nan

    if res.dtype == torch.bfloat16:
        res_np = res.float().numpy()
    else:
        res_np = res.numpy()

    return res_np.astype(input_x1_dtype, copy=False)
