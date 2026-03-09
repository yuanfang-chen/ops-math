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
import numpy
from typing import Union
from functools import reduce as func_reduce

__golden__ = {
  	"kernel": {
  	    "as_strided": "as_strided_golden"
  	}
}
 	 
dtype_width_map = {
    "complex32": 4,
    "complex64": 8,
    "double": 8,
    "float64": 8,
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int64": 8,
    "uint64": 8,
    "int32": 4,
    "uint32": 4,
    "int16": 2,
    "uint16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
    "float8_e5m2": 1,
    "float8_e4m3fn": 1,
    "hifloat8": 1,
    None: 0
}

def as_strided_golden(input_x, size, stride, storage_offset,
                      **kwargs):
    '''
    Kernel golden for as_strided.
    All the parameters follow @as_strided_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
  	    input_formats, output_formats, input_ori_formats, output_ori_formats,
  	    input_dtypes, output_dtypes.
  	'''
    dtype_name = input_x.dtype.name
    storage_offset = storage_offset[0] if storage_offset else 0
    ori_dtype = kwargs.get("stc_input_dtypes", ["float32"])[0]
    
    if ori_dtype and "complex32" in str(ori_dtype).lower():
        size = size * 2
        input_x = numpy.reshape(input_x, list(input_x.shape) + [2])
    
    input_x = input_x.reshape(func_reduce(lambda i, j: i * j, input_x.shape))
    output = numpy.lib.stride_tricks.as_strided(input_x[storage_offset:], size, stride * dtype_width_map.get(dtype_name, 1))
    return output

    
