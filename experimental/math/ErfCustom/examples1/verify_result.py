#!/usr/bin/python3
# -*- coding:utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
import os
import sys
import numpy as np
import argparse

MINIMUM = 10e-10

def verify_result(real_result, golden, dtype=np.float32):
    # 根据数据类型设置阈值
    if dtype == np.float16:
        LOSS = 1e-3  # fp16阈值
    else:
        LOSS = 1e-5  # fp32阈值
        
    real_result = np.fromfile(real_result, dtype=dtype)  # 从bin文件读取实际运算结果
    golden = np.fromfile(golden, dtype=dtype)  # 从bin文件读取预期运算结果
    real_fp32 = real_result.astype(np.float32)
    gold_fp32 = golden.astype(np.float32)    
    
    result = np.abs(real_fp32 - gold_fp32)  # 计算运算结果和预期结果偏差
    r2 =result[result>LOSS]
    print(r2)
    deno = np.maximum(np.abs(real_fp32), np.abs(gold_fp32))  # 获取最大值并组成新数组
    result_atol = np.less_equal(result, LOSS)  # 计算绝对误差
    r =result / np.add(deno, MINIMUM)
    r0 = r[r > LOSS]  # 
    print(r0)
    result_rtol = np.less_equal(result / np.add(deno, MINIMUM), LOSS)  # 计算相对误差
    
    if not result_rtol.all() and not result_atol.all():
        if np.sum(result_rtol == False) > real_result.size * LOSS and \
           np.sum(result_atol == False) > real_result.size * LOSS:  # 误差超出预期时返回打印错误，返回对比失败
            print("[ERROR] values result error")
            return False
    print("test pass")
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Verify test result against golden")
    parser.add_argument("real_result", help="Path to the actual result binary file")
    parser.add_argument("golden", help="Path to the golden result binary file")
    parser.add_argument("--dtype", type=str, default="fp32", 
                      choices=["fp32", "fp16"], help="Data type (fp32 or fp16)")
    args = parser.parse_args()
    
    # 转换为numpy dtype
    np_dtype = np.float32 if args.dtype == "fp32" else np.float16
    verify_result(args.real_result, args.golden, np_dtype)
    