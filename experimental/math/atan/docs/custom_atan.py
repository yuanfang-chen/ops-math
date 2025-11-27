#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch
import ml_dtypes

def custom_atan(a):
    """
    自定义 atan 函数，支持 float32/float16/bfloat16
    
    Args:
        a: 输入数组，支持 float32/float16/bfloat16
    
    Returns:
        list: 包含单个结果数组的列表，保持输入类型
    """
    a_np = np.asarray(a)
    input_dtype = a_np.dtype
    print(f"a : {a}")
    print(f"[DEBUG] 输入类型: {input_dtype}")
    print(f"[DEBUG] 输入形状: {a_np.shape}")
    print(f"[DEBUG] 输入长度: {a_np.size}")

    # 转换为 float32
    a_f32 = a_np.astype(np.float32)
    
    # 判断输入类型
    if input_dtype == ml_dtypes.bfloat16:
        a_tensor = torch.from_numpy(a_f32)#.bfloat16()
        c = torch.atan(a_tensor)
        result = c.to(torch.float32).numpy().astype(ml_dtypes.bfloat16)
        
    elif input_dtype == np.float16:
        a_tensor = torch.from_numpy(a_f32)#.half()
        c = torch.atan(a_tensor)
        result = c.to(torch.float32).numpy().astype(np.float16)
        
    else:
        a_tensor = torch.from_numpy(a_f32)
        c = torch.atan(a_tensor)
        result = c.numpy()
    
    print(f"[DEBUG] 输出类型: {result.dtype}")
    print(f"[DEBUG] 输出形状: {result.shape}")
    print(f"[DEBUG] 输出长度: {result.size}")
    print(f"[DEBUG] 返回列表长度: 1")
    
    return [result]