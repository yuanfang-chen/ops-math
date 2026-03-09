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
 	    "addr": "addr_golden"
 	    }
 	}
 	 
def float32_to_bf16_truncated(x_np, inputDtype):
    # 转换为float32类型确保精度
    x_np = x_np.astype(np.float32)
    print("转换前float32", x_np)
    # 将float32转换为32位无符号整数（用于位操作）
    x_uint32 = x_np.view(np.uint32)
    
    # 提取符号位（第31位）
    sign = x_uint32 & 0x80000000  # 1000...0
    
    # 提取指数位（第23-30位）
    exponent = x_uint32 & 0x7F800000  # 011111111000...0
    
    # 提取尾数的前7位（FP32的第23-29位，对应BF16的尾数）
    mantissa_high7 = (x_uint32 & 0x007FFFFF) >> 16  # 保留高7位
    
    # 组合符号位、指数位和截断后的尾数
    bf16_uint32 = (sign >> 16) | (exponent >> 16) | mantissa_high7
    
    # 转换为有符号16位整数（int16），保持位模式不变
    # bf16_int16 = bf16_uint32.view(tf.bfloat16.as_numpy_dtype)
    bf16_int16 = bf16_uint32.view(inputDtype)
    print("转换后bf16", bf16_int16)
    
    return bf16_int16
 	 
def addr_golden(x1, x2, x3, beta, alpha, 
                **kwargs):
    '''
    Kernel golden for addr.
    All the parameters follow @addr_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
 	    input_formats, output_formats, input_ori_formats, output_ori_formats,
 	    input_dtypes, output_dtypes.
 	'''      
    import torch
    
    input_dtype_name = x1.dtype.name
    input_dtype = x1.dtype
    if input_dtype_name == "bfloat16" or input_dtype_name == "float16":
        x1 = torch.from_numpy(x1.astype(np.float32))
        x2 = torch.from_numpy(x2.astype(np.float32))
        x3 = torch.from_numpy(x3.astype(np.float32))
    else:
        x1 = torch.from_numpy(x1)
        x2 = torch.from_numpy(x2)
        x3 = torch.from_numpy(x3)

    if input_dtype_name == "bfloat16":
        x_np_beta_numpy  = np.array([beta], dtype=np.float32)
        x_np_alpha_numpy = np.array([alpha], dtype=np.float32)
        beta  = float32_to_bf16_truncated(x_np_beta_numpy, input_dtype)[0].item()
        alpha = float32_to_bf16_truncated(x_np_alpha_numpy, input_dtype)[0].item()
    else:
        beta = np.array(beta, dtype = input_dtype).item()
        alpha = np.array(alpha, dtype = input_dtype).item()
    
    print("x1:", x1)
    print("beta", beta)
    print("alpha", alpha)

    y = torch.addr(x1, x2, x3, beta = beta, alpha = alpha)

    print("y", y)

    if input_dtype_name == "bfloat16":
        y = y.to(torch.float32).numpy().astype(input_dtype)
    elif input_dtype_name == "float16":
        y = y.to(torch.float16).numpy()
    else:
        y = y.numpy()

    print("y", y)
    
    return y