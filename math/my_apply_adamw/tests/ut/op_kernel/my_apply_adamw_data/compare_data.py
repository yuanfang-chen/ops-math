#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import glob
import os

try:
    from ml_dtypes import bfloat16
    BF16_DTYPE = bfloat16
    BF16_AVAILABLE = True
except ImportError:
    BF16_DTYPE = None
    BF16_AVAILABLE = False

curr_dir = os.path.dirname(os.path.realpath(__file__))

def compare_data(golden_file_lists, output_file_lists, d_type, shape):
    if d_type == "float32":
        np_dtype = np.float32
    elif d_type == "float16":
        np_dtype = np.float16
    elif d_type == "bfloat16":
        if BF16_AVAILABLE:
            np_dtype = BF16_DTYPE
        else:
            raise RuntimeError("bfloat16 requires ml_dtypes package")
    else:
        raise ValueError(f"Unsupported dtype: {d_type}")
    
    # 精度阈值
    rtol_dict = {
        "float32": 1e-5,
        "float16": 1e-3,
        "bfloat16": 1e-2
    }
    atol_dict = {
        "float32": 1e-6,
        "float16": 1e-4,
        "bfloat16": 1e-3
    }
    rtol = rtol_dict[d_type]
    atol = atol_dict[d_type]
    
    # 计算每个张量的元素数
    total_elements = int(np.prod(shape))
    
    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        
        # 分离三个输出张量
        var_out = tmp_out[:total_elements]
        exp_avg_out = tmp_out[total_elements:2*total_elements]
        exp_avg_sq_out = tmp_out[2*total_elements:3*total_elements]
        
        var_gold = tmp_gold[:total_elements]
        exp_avg_gold = tmp_gold[total_elements:2*total_elements]
        exp_avg_sq_gold = tmp_gold[2*total_elements:3*total_elements]
        
        # 逐个张量比较
        tensors = [
            ("var", var_out, var_gold),
            ("exp_avg", exp_avg_out, exp_avg_gold),
            ("exp_avg_sq", exp_avg_sq_out, exp_avg_sq_gold)
        ]
        
        for name, out_tensor, gold_tensor in tensors:
            # 计算相对误差
            rel_error = np.abs(out_tensor - gold_tensor) / (np.abs(gold_tensor) + 1e-8)
            max_rel_error = np.max(rel_error)
            
            # 计算绝对误差
            abs_error = np.abs(out_tensor - gold_tensor)
            max_abs_error = np.max(abs_error)
            
            # 检查是否通过
            is_close = np.allclose(out_tensor, gold_tensor, rtol=rtol, atol=atol, equal_nan=True)
            
            if is_close:
                print(f"✅ {name} PASSED! Max rel error: {max_rel_error:.2e}, Max abs error: {max_abs_error:.2e}")
            else:
                print(f"❌ {name} FAILED! Max rel error: {max_rel_error:.2e}, Max abs error: {max_abs_error:.2e}")
                # 打印前5个错误点
                diff_idx = np.where(~np.isclose(out_tensor, gold_tensor, rtol=rtol, atol=atol, equal_nan=True))[0]
                for idx in diff_idx[:5]:
                    print(f"    index: {idx}, output: {out_tensor[idx]}, golden: {gold_tensor[idx]}, "
                          f"rel_error: {rel_error[idx]:.2e}, abs_error: {abs_error[idx]:.2e}")
                data_same = False
    
    return data_same

def get_file_lists(dtype):
    golden_file_lists = sorted(glob.glob(curr_dir + "/*golden*.bin"))
    output_file_lists = sorted(glob.glob(curr_dir + "/*output*.bin"))
    return golden_file_lists, output_file_lists

def process(d_type, shape_str):
    shape = [int(x) for x in shape_str.strip('(').strip(')').split(",")]
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    
    if not golden_file_lists:
        print("Error: No golden files found!")
        return False
    if not output_file_lists:
        print("Error: No output files found!")
        return False
    
    print(f"Comparing {len(golden_file_lists)} golden files with {len(output_file_lists)} output files")
    result = compare_data(golden_file_lists, output_file_lists, d_type, shape)
    print("Overall compare result:", "PASSED ✅" if result else "FAILED ❌")
    return result

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python3 compare_data.py <dtype> <shape>")
        print("Example: python3 compare_data.py 'float32' '(32, 4, 4, 4)'")
        exit(1)
    
    ret = process(sys.argv[1], sys.argv[2])
    exit(0 if ret else 1)
