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

__golden__ = {
  	"kernel": {
  	    "pack": "pack_golden"
  	    }
  	}

def update_axis_for_hw_inner_format(ori_shape, axis, input_format, ori_format):
    """
    Update axis for HW inner format.
    """
    if axis is None:
        axis = 0
    return axis
  	
def pack_golden(input_x,
                axis: int=0, N: int=1,
                **kwargs):
    '''
    Kernel golden for pack.
    All the parameters follow @pack_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
  	    input_formats, output_formats, input_ori_formats, output_ori_formats,
  	    input_dtypes, output_dtypes.
    '''
    
    ori_shape = kwargs.get("input_ori_shapes", [None])[0]
    ori_format = kwargs.get("input_ori_formats", [None])[0]
    input_format = kwargs.get("input_formats", [None])[0]
    
    if isinstance(input_x, list):
        input_arrays = input_x
    else:
        input_arrays = [input_x] if not hasattr(input_x, '__len__') else list(input_x)
    
    stack_axis = update_axis_for_hw_inner_format(ori_shape, axis, input_format, ori_format)
    return np.stack(input_arrays, axis=stack_axis)
