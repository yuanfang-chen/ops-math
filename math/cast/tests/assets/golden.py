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
        "cast": "cast_golden"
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


def _get_numpy_dtype(dst_type_str):
    special_dtypes = {
        'bfloat16': 'numpy_bfloat16',
        'int4': 'numpy_int4',
        'float8_e5m2': 'numpy_float8_e5m2',
        'float8_e4m3fn': 'numpy_float8_e4m3fn',
        'float8_e8m0': 'numpy_float8_e8m0',
        'float4_e2m1': 'numpy_float4_e2m1',
        'float4_e1m2': 'numpy_float4_e1m2',
        'hifloat8': 'numpy_hifloat8',
        'hifloat4': 'numpy_hifloat4',
    }
    if dst_type_str in special_dtypes:
        return eval(f"{special_dtypes[dst_type_str]}()")
    return getattr(np, dst_type_str)


def numpy_bfloat16():
    try:
        from ml_dtypes import bfloat16
    except ModuleNotFoundError:
        try:
            import tensorflow
            bfloat16 = tensorflow.bfloat16.as_numpy_dtype
        except ModuleNotFoundError:
            raise RuntimeError("ml-dtypes or tensorflow is needed to support bfloat16 dtype!!!")
    return bfloat16


def numpy_int4():
    try:
        from en_dtypes import int4
        return int4
    except ModuleNotFoundError:
        try:
            from ml_dtypes import int4
            return int4
        except ModuleNotFoundError:
            raise RuntimeError("en-dtypes or ml-dtypes is needed to support int4 dtype!!!")


def numpy_float8_e5m2():
    from ml_dtypes import float8_e5m2
    return float8_e5m2


def numpy_float8_e4m3fn():
    from ml_dtypes import float8_e4m3fn
    return float8_e4m3fn


def numpy_float8_e8m0():
    from ml_dtypes import float8_e8m0
    return float8_e8m0


def numpy_float4_e2m1():
    from en_dtypes import float4_e2m1
    return float4_e2m1


def numpy_float4_e1m2():
    from en_dtypes import float4_e1m2
    return float4_e1m2


def numpy_hifloat8():
    try:
        from en_dtypes import hifloat8
        return hifloat8
    except ModuleNotFoundError:
        raise RuntimeError("en-dtypes is needed to support hifloat8 dtype!!!")


def numpy_hifloat4():
    try:
        from en_dtypes import hifloat4
        return hifloat4
    except ModuleNotFoundError:
        raise RuntimeError("en-dtypes is needed to support hifloat4 dtype!!!")


def bfloat16_conversion(container):
    ret = list(container)
    special_dtypes = ("bfloat16", "int4",
                      "float8_e5m2", "float8_e4m3fn", "float8_e8m0",
                      "float4_e2m1", "float4_e1m2",
                      "hifloat8", "hifloat4")
    for sd in special_dtypes:
        for idx, dtype in enumerate(ret):
            if not isinstance(dtype, str):
                continue
            if sd == dtype:
                ret[idx] = _get_numpy_dtype(sd)
    return ret


def cast_golden(input0, dst_type, **kwargs):
    '''
    Golden function for cast.
    All the parameters (names and order) follow @cast_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    if (input0.dtype.name == "bfloat16" and dst_type_str == "hifloat8") or \
            (input0.dtype.name == "hifloat8" and dst_type_str == "bfloat16"):
        np_dtype = _get_numpy_dtype(dst_type_str)
        return input0.astype(np.float32).astype(np_dtype)
    elif dst_type_str in ("bfloat16", "int4", "float8_e5m2", "float8_e4m3fn", "hifloat8"):
        np_dtype = _get_numpy_dtype(dst_type_str)
        return input0.astype(np_dtype)
    elif dst_type_str == "complex32":
        _shape = list(input0.shape)
        input0 = input0.reshape(_shape + [1])
        imag = np.zeros(_shape + [1], dtype=np.float16)
        res = np.concatenate((input0, imag), axis=-1)
        return res
    elif dst_type_str == "bool":
        return input0.astype(getattr(np, "bool_"))
    else:
        return input0.astype(getattr(np, dst_type_str))
