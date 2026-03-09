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
  	    "eye": "eye_golden"
  	    }
  	}

DATA_TYPE_INT_TO_STR = {
    0: 'float32',
    1: 'float16',
    2: 'int8',
    3: 'int32',
    4: 'uint8',
    6: 'int16',
    7: 'uint16',
    8: 'uint32',
    9: 'int64',
    10: 'uint64',
    11: 'double',
    12: 'bool',
    16: 'complex64',
    17: 'complex128',
    18: 'qint8',
    19: 'qint16',
    20: 'qint32',
    21: 'quint8',
    22: 'quint16',
    23: 'resource',
    25: 'dual',
    26: 'variant',
    27: 'bfloat16',
    29: 'int4',
    30: 'uint1',
    31: 'int2',
    32: 'uint2',
    33: 'complex32',
    34: 'hifloat8',
    35: 'float8_e5m2',
    36: 'float8_e4m3fn',
    37: 'float8_e8m0',
    40: 'float4_e2m1',
    41: 'float4_e1m2',
    42: 'hifloat4',
}

def eye_golden(num_rows: int, batch_shape: list, num_columns: int=0, dtype: int=0,
               **kwargs):
    '''
    Kernel golden for eye.
    All the parameters follow @eye_def.cpp without outputs.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
  	    input_formats, output_formats, input_ori_formats, output_ori_formats,
  	    input_dtypes, output_dtypes.
    '''
    
    np_dtype = DATA_TYPE_INT_TO_STR.get(dtype, 'float32')

    if num_columns <= 0:
        num_columns = num_rows

    eye = np.eye(num_rows, num_columns, dtype=np_dtype)
    if batch_shape:
        eye = np.tile(eye, list(batch_shape) + [1, 1])
    return eye
