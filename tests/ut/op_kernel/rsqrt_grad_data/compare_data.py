#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))

def compare_data(golden_file_lists, output_file_lists, d_type):
    # 1. 根据数据类型动态选择 Numpy 类型和比对容差 (rtol: 相对容差, atol: 绝对容差)
    if d_type == "float16":
        np_dtype = np.float16
        rtol, atol = 1e-3, 1e-3
    elif d_type == "float32":
        np_dtype = np.float32
        rtol, atol = 1e-4, 1e-4
    elif d_type == "int32":
        np_dtype = np.int32
        rtol, atol = 0.0, 0.0  # 整型要求绝对相等
    elif d_type == "int8":
        np_dtype = np.int8
        rtol, atol = 0.0, 0.0
    elif d_type == "bfloat16":
        try:
            import tensorflow as tf
            np_dtype = tf.bfloat16.as_numpy_dtype
        except ImportError:
            print("[WARNING] TensorFlow not found. Fallback to float32 for bfloat16 comparison.")
            np_dtype = np.float32 # 降级处理或按需自定义
        rtol, atol = 4e-3, 4e-3   # BF16 尾数极短，需要较大的容差
    else:
        raise ValueError(f"Unsupported d_type: {d_type}")
    
    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        
        diff_res = np.isclose(tmp_out, tmp_gold, rtol=rtol, atol=atol, equal_nan=True)
        diff_idx = np.where(diff_res != True)[0]
        
        if len(diff_idx) == 0:
            print(f"[{d_type}] {os.path.basename(out)} PASSED!")
        else:
            print(f"[{d_type}] {os.path.basename(out)} FAILED!")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
            
    return data_same

def get_file_lists(dtype):

    golden_file_lists = sorted(glob.glob(os.path.join(curr_dir, f"{dtype}*golden*.bin")))
    output_file_lists = sorted(glob.glob(os.path.join(curr_dir, f"{dtype}*output*.bin")))
    
    if not golden_file_lists or not output_file_lists:
        print(f"[ERROR] Cannot find .bin files for dtype: {dtype}")
        
    return golden_file_lists, output_file_lists

def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    
    if len(golden_file_lists) != len(output_file_lists):
        print("[ERROR] Mismatch between number of golden files and output files.")
        return False
        
    if not golden_file_lists:
        return False
        
    result = compare_data(golden_file_lists, output_file_lists, d_type)
    print("compare result:", result)
    return result

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python3 compare_data.py <dtype>")
        sys.exit(1)
        
    ret = process(sys.argv[1])
    # UT 测试框架会捕获脚本的退出状态码，0 表示成功，1 表示失败
    sys.exit(0 if ret else 1)