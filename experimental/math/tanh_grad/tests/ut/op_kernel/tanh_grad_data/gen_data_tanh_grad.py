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
import os
import numpy as np
import re

def parse_str_to_shape_list(shape_str):
    """解析形状字符串为列表"""
    shape_str = shape_str.strip('(').strip(')').strip('[').strip(']')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)

def tanh_grad_formula(y, dy):
    """TanhGrad计算公式: dx = dy * (1 - y^2)"""
    return dy * (1.0 - y * y)

def gen_data_and_golden(shape_str, d_type="float32"):
    """生成TanhGrad测试数据"""
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16  # 注意：实际bfloat16需要特殊处理，这里用float16代替
    }
    
    if d_type not in d_type_dict:
        print(f"Error: Unsupported dtype {d_type}")
        exit(1)
        
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)
    
    # 生成输入数据
    # y的取值范围在(-1, 1)之间，tanh的输出范围
    np.random.seed(12345)
    y = np.random.uniform(-0.9, 0.9, shape).astype(np_type)
    
    # dy的取值范围可以更广一些
    dy = np.random.uniform(-10.0, 10.0, shape).astype(np_type)
    
    # 计算golden输出
    golden = tanh_grad_formula(y, dy).astype(np_type)
    
    # 保存文件
    prefix = f"{d_type}_"
    y.tofile(f"{prefix}input_y_tanh_grad.bin")
    dy.tofile(f"{prefix}input_dy_tanh_grad.bin")
    golden.tofile(f"{prefix}golden_dx_tanh_grad.bin")
    
    print(f"Generated {d_type} data with shape {shape}")
    print(f"  File: {prefix}input_y_tanh_grad.bin ({size} elements)")
    print(f"  File: {prefix}input_dy_tanh_grad.bin ({size} elements)")
    print(f"  File: {prefix}golden_dx_tanh_grad.bin ({size} elements)")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 gen_data_tanh_grad.py <shape> <dtype>")
        print("Example: python3 gen_data_tanh_grad.py '(128,64)' 'float16'")
        exit(1)
    
    # 清理旧的bin文件
    os.system("rm -f *_tanh_grad.bin")
    
    # 生成数据
    gen_data_and_golden(sys.argv[1], sys.argv[2])