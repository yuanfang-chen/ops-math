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
  	    "kl_div_v2": "kl_div_v2_golden"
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
  	
def kl_div_v2_golden(input_x, input_target,
                     reduction: str="mean", log_target: bool=False,
                     **kwargs):
    '''
    Kernel golden for kl_div_v2.
    All the parameters follow @kl_div_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
  	    input_formats, output_formats, input_ori_formats, output_ori_formats,
  	    input_dtypes, output_dtypes.
    '''

    dtype = input_x.dtype
    if "float16" in str(dtype):
        input_x = input_x.astype('float32')
        input_target = input_target.astype('float32')

    t_input = numpy_to_torch_tensor(input_x)
    t_target = numpy_to_torch_tensor(input_target)
    res = torch.nn.functional.kl_div(t_input, t_target, reduction=reduction, log_target=log_target)
    res = res.numpy()
    
    if "float16" in str(dtype):
        res = res.astype(dtype, copy=False)
    
    return res
