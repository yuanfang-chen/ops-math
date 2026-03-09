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
    "complex128": 16,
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
    "int4": 0.5,
    "uint1": 1,
    "bool": 1,
    "float4_e2m1": 0.5,
    "float4_e1m2": 0.5,
    "float8_e8m0": 1,
    "float8_e5m2": 1,
    "float8_e4m3fn": 1,
    "hifloat8": 1,
    None: 0
}

def get_dtype_width(dt: str) -> Union[int, float]:
    """
    Dtype string to byte width mapping
    """
    str_dtype = ""
    if isinstance(dt, str):
        str_dtype = dt
    elif hasattr(dt, "name"):
        str_dtype = dt.name
    if str_dtype in ("int4", "float4_e2m1", "float4_e1m2", "hifloat4"):
        return 0.5
    try:
        dtype = numpy.dtype(dt)
        return dtype.itemsize
    except TypeError:
        return dtype_width_map[dt]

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
    dtype = input_x.dtype
    storage_offset = storage_offset[0] if storage_offset else 0
    input_x = input_x.reshape(func_reduce(lambda i, j: i * j, input_x.shape))
    output = numpy.lib.stride_tricks.as_strided(input_x[storage_offset:], size, stride * get_dtype_width(dtype))
    return output

    
