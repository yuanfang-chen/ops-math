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
import os
import numpy as np
import tensorflow as tf

def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)

def gen_data_and_golden(shape_str, d_type="float32"):
    # 增加对 int32 和 int8 的支持，对齐之前的 UT 测试用例
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": tf.bfloat16.as_numpy_dtype if hasattr(tf, 'bfloat16') else np.float32,
        "int32": np.int32,
        "int8": np.int8
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
。
    if d_type in ["int32", "int8"]:
  
        input_y = np.random.randint(1, 5, size=shape).astype(np_type)
        input_dy = np.random.randint(-5, 5, size=shape).astype(np_type)
    else:
        # 对于浮点型，生成 0.1 到 2.0 之间的小数
        input_y = np.random.uniform(0.1, 2.0, size=shape).astype(np_type)
        input_dy = np.random.uniform(-2.0, 2.0, size=shape).astype(np_type)

 
    y_f32 = input_y.astype(np.float32)
    dy_f32 = input_dy.astype(np.float32)
    
    golden_z = -0.5 * dy_f32 * (y_f32 ** 3)
    golden_z = golden_z.astype(np_type)


    input_y.tofile(f"{d_type}_input_y_rsqrt_grad.bin")
    input_dy.tofile(f"{d_type}_input_dy_rsqrt_grad.bin")
    golden_z.tofile(f"{d_type}_golden_z_rsqrt_grad.bin")
    
    print(f"[GEN_DATA] Successfully generated data for {d_type} with shape {shape_str}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3. Example: python3 gen_data.py '(128, 64)' 'float16'")
        exit(1)
    
    # 清理旧的 bin 文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])