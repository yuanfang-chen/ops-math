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
from typing import Union

__golden__ = {
  	"kernel": {
  	    "matrix_diag": "matrix_diag_golden"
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
    Get dtype width in bytes.
    """
    str_dtype = ""
    if isinstance(dt, str):
        str_dtype = dt
    elif hasattr(dt, "name"):
        str_dtype = dt.name
    if str_dtype in ("int4", "float4_e1m2", "hifloat4"):
        return 0.5
    try:
        dtype = np.dtype(dt)
        return dtype.itemsize
    except TypeError:
        return dtype_width_map[dt]
  	
def matrix_diag_golden(input_x,
                      **kwargs):
    '''
    Kernel golden for matrix_diag.
    All the parameters follow @matrix_diag_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
  	    input_formats, output_formats, input_ori_formats, output_ori_formats,
  	    input_dtypes, output_dtypes.
    '''
    import tensorflow.compat.v1 as tf
    from packaging import version

    if version.parse(tf.__version__) >= version.parse("2.0.0"):
        tf.disable_v2_behavior()

    input_array = input_x[0]
    DTYPE_BYTES_MAP = {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}
    dtype_bytes = get_dtype_width(str(input_array.dtype))
    input_view = input_array.view(DTYPE_BYTES_MAP[dtype_bytes]).copy()
    holder = tf.placeholder(input_view.dtype, shape=input_view.shape)
    res = tf.matrix_diag(holder)
    with tf.Session() as sess:
        result = sess.run(res, feed_dict={holder: input_view})
    res_cast = result.view(input_array.dtype)
    return res_cast
