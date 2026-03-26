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


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list

def gen_data_and_golden(input_shape_str, axes, keepdims, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16_t": np.float32
    }
    np_type = d_type_dict[d_type]
    input_shape, _ = parse_str_to_shape_list(input_shape_str)

    size = np.prod(input_shape)

    # 生成随机输入数据（范围 -1 到 1）
    tmp_input_x = np.random.uniform(-1, 1, size).reshape(input_shape).astype(np_type)

    # 随机注入 NaN 值（约 5% 的位置）
    num_elements = tmp_input_x.size
    num_nan = max(1, num_elements // 20)  # 约 5%
    nan_indices = np.random.choice(num_elements, num_nan, replace=False)
    tmp_input_x.flat[nan_indices] = np.nan

    # 使用 np.nansum 计算 Golden 结果（忽略 NaN）
    tmp_golden = np.nansum(tmp_input_x, axis=axes, keepdims=keepdims)

    tmp_input_x.tofile(f"{d_type}_input_x.bin")
    tmp_golden.tofile(f"{d_type}_golden_reduce_nansum.bin")

    print(f"Generated: {d_type}_input_x.bin, {d_type}_golden_reduce_nansum.bin")

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Param num must be 5, actually is ", len(sys.argv))
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
