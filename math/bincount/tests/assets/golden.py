#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import torch
import numpy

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


def bincount(array_input, weight_input, size=0, **kwargs):
    array_tensor = numpy_to_torch_tensor(array_input)
    weight_tensor = numpy_to_torch_tensor(weight_input)
    if weight_tensor.numel() == 0:
        res = torch.bincount(array_tensor).to(dtype=torch.int32)
    else:
        res = torch.bincount(array_tensor, weights=weight_tensor, minlength=size)

    return torch_to_numpy_tensor(res)