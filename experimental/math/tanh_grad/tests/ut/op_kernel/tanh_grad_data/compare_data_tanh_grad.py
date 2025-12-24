# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

def compare_tanh_grad_data(golden_file, output_file, d_type, rtol=1e-3, atol=1e-5):
    """比较TanhGrad的输出结果"""
    if d_type == "float16":
        np_dtype = np.float16
        rtol = max(rtol, 1e-2)  # float16需要更大的容忍度
        atol = max(atol, 1e-3)
    elif d_type == "float32":
        np_dtype = np.float32
    else:
        raise ValueError("d_type must be float16 or float32")
    
    # 读取数据
    output_data = np.fromfile(output_file, np_dtype)
    golden_data = np.fromfile(golden_file, np_dtype)
    
    # 检查数据长度
    if len(output_data) != len(golden_data):
        print(f"Error: Data length mismatch! Output: {len(output_data)}, Golden: {len(golden_data)}")
        return False
    
    # 比较数据
    diff_res = np.isclose(output_data, golden_data, rtol=rtol, atol=atol)
    diff_idx = np.where(diff_res != True)[0]
    
    if len(diff_idx) == 0:
        print(f"PASSED! All {len(output_data)} elements match.")
        return True
    else:
        print(f"FAILED! {len(diff_idx)} elements do not match out of {len(output_data)}.")
        
        # 打印前几个不匹配的样本
        for idx in diff_idx[:5]:
            print(f"  Index {idx}: Output={output_data[idx]}, Golden={golden_data[idx]}, "
                  f"Diff={abs(output_data[idx] - golden_data[idx])}")
        
        # 统计误差
        abs_diff = np.abs(output_data - golden_data)
        max_diff = np.max(abs_diff)
        mean_diff = np.mean(abs_diff)
        print(f"  Max diff: {max_diff}, Mean diff: {mean_diff}")
        
        return False

def process_tanh_grad(d_type):
    """处理TanhGrad数据比较"""
    golden_files = sorted(glob.glob(f"{curr_dir}/*golden*tanh_grad.bin"))
    output_files = sorted(glob.glob(f"{curr_dir}/*output*tanh_grad.bin"))
    
    if not golden_files or not output_files:
        print(f"Error: No golden or output files found in {curr_dir}")
        return False
    
    if len(golden_files) != len(output_files):
        print(f"Error: Number of golden files ({len(golden_files)}) "
              f"does not match output files ({len(output_files)})")
        return False
    
    all_passed = True
    for gold_file, out_file in zip(golden_files, output_files):
        print(f"\nComparing: {os.path.basename(out_file)} vs {os.path.basename(gold_file)}")
        if not compare_tanh_grad_data(gold_file, out_file, d_type):
            all_passed = False
    
    return all_passed

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python3 compare_data_tanh_grad.py <dtype>")
        print("Example: python3 compare_data_tanh_grad.py float16")
        exit(1)
    
    ret = process_tanh_grad(sys.argv[1])
    exit(0 if ret else 1)