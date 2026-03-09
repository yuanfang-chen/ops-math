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
import torch
from typing import Optional

BFP16_NEEDS_FP32_FOR_NPY: Optional[bool] = None

__golden__ = {
 	"kernel": {
 	    "addcmul": "addcmul_golden"
 	    }
 	}

def numpy_bfloat16():
    try:
        # noinspection PyUnresolvedReferences
        from ml_dtypes import bfloat16
    except ModuleNotFoundError:
        try:
            # noinspection PyUnresolvedReferences
            import tensorflow
            bfloat16 = tensorflow.bfloat16.as_numpy_dtype
        except ModuleNotFoundError:
            raise RuntimeError("ml-dtypes or tensorflow is needed to support bfloat16 dtype!!! "
                               "Please install with `pip3 install ml-dtypes` "
                               "or `pip3 install tensorflow`")
    # some older TF version (v1.15.0) bfp16 needs to convert to fp32 to calculate in numpy
    global BFP16_NEEDS_FP32_FOR_NPY
    if BFP16_NEEDS_FP32_FOR_NPY is None:
        test_array = numpy.array([1, 2, 3], dtype=bfloat16)
        try:
            numpy.max(test_array)
        except TypeError:
            # TypeError: No loop matching the specified signature
            # and casting was found for ufunc maximum
            BFP16_NEEDS_FP32_FOR_NPY = True
        else:
            BFP16_NEEDS_FP32_FOR_NPY = False
    return bfloat16

def numpy_to_torch_tensor(np_array: numpy.ndarray, is_complex32: bool = False):
    if np_array is None:
        return None
    np_dtype = np_array.dtype.name
    if "bfloat16" in np_dtype:
        np_int16 = np_array.view(dtype=numpy.int16)
        t_int16 = torch.from_numpy(np_int16)
        return t_int16.view(torch.bfloat16)
    elif "int4" in np_dtype or "float4" in np_dtype:
        raise RuntimeError(f"Can only transfer numpy.ndarray "
                           f"to torch.Tensor with dtype [{np_dtype}]")
    elif "float8" in np_dtype:
        if np_dtype not in ("float8_e4m3fn", "float8_e5m2"):
            raise RuntimeError(f"Dtype [{np_dtype}] is not supported to "
                               f"convert to torch.Tensor yet.")
        if not hasattr(torch, np_dtype):
            raise RuntimeError(f"Current pytorch version [{torch.__version__}] is too old. "
                               f"{np_dtype} is not supported.")
        return torch.from_numpy(np_array.view(dtype=numpy.uint8)).view(getattr(torch, np_dtype))
    elif is_complex32:
        if np_dtype != "float16":
            raise RuntimeError(f"Can only transfer numpy.float16 to torch.complex32 "
                               f"rather than {np_dtype}")
        if not hasattr(torch, "complex32"):
            raise RuntimeError(f"Current pytorch version [{torch.__version__}] is too old. "
                               f"Please update to at least v1.13.1")
        ret = torch.from_numpy(np_array)
        return ret.view(torch.complex32)
    else:
        return torch.from_numpy(np_array)

def torch_to_numpy_tensor(torch_tensor) -> numpy.ndarray:
    if torch_tensor is None:
        return None
    if not isinstance(torch_tensor, torch.Tensor):
        raise RuntimeError(f"Only support torch.Tensor. "
                           f"But got {type(torch_tensor)}")
    torch_dtype = torch_tensor.dtype
    torch_dtype_str = str(torch_dtype)
    if torch_dtype == torch.bfloat16:
        t_int16 = torch_tensor.view(torch.int16)
        np_int16 = t_int16.numpy()
        return np_int16.view(dtype=numpy_bfloat16())
    elif "complex32" in torch_dtype_str:
        t_fp16 = torch_tensor.view(torch.float16)
        return t_fp16.numpy()
    elif "float8" in torch_dtype_str:
        np_dtype = eval(f"numpy_{torch_dtype_str.split('.')[-1]}()")
        np_uint8 = torch_tensor.view(torch.uint8).numpy()
        return np_uint8.view(np_dtype)
    else:
        return torch_tensor.numpy()

def addcmul_golden(input_data, x1, x2, value,
                   **kwargs):
    '''
    Kernel golden for addcmul.
    All the parameters follow @addcmul_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
 	    input_formats, output_formats, input_ori_formats, output_ori_formats,
 	    input_dtypes, output_dtypes.
 	'''      
    input_data = numpy_to_torch_tensor(input_data)
    x1 = numpy_to_torch_tensor(x1)
    x2 = numpy_to_torch_tensor(x2)
    if input_data.dtype == torch.bfloat16 or input_data.dtype == torch.float16:
        input_data = input_data.to(torch.float32)
        x1 = x1.to(torch.float32)
        x2 = x2.to(torch.float32)
    value = numpy_to_torch_tensor(value).item()
    res = torch.addcmul(input_data, x1, x2, value=value)
    res_np = torch_to_numpy_tensor(res).astype(input_data.dtype, copy=False)

    return res_np

