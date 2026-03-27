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
import re
import numpy as np


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


def gen_data_and_golden(shape_str, d_type="float32", axes=0, keepdims=True):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)

    # 生成包含NaN的随机数据
    input_self = np.random.uniform(-10, 10, shape).astype(np_type)

    # 随机设置一些元素为NaN
    num_nans = max(1, size // 10)  # 约10%的元素为NaN
    nan_indices = np.random.choice(size, num_nans, replace=False)
    input_self_flat = input_self.flatten()
    for idx in nan_indices:
        input_self_flat[idx] = np.nan
    input_self = input_self_flat.reshape(shape)

    # 计算golden值：将NaN替换为0后进行reduce sum
    input_no_nan = np.nan_to_num(input_self, nan=0.0, posinf=0.0, neginf=0.0)

    if axes == -1:  # reduce all axes
        golden = np.sum(input_no_nan)
        if keepdims:
            golden = np.array([[golden]])
        else:
            golden = np.array([golden])
    elif axes == 0:
        golden = np.sum(input_no_nan, axis=axes, keepdims=keepdims)
    elif axes == 1:
        golden = np.sum(input_no_nan, axis=axes, keepdims=keepdims)
    else:
        raise ValueError(f"Unsupported axes value: {axes}")

    golden = golden.astype(np_type)

    input_self.astype(np_type).tofile(f"{d_type}_input_self_reduce_nansum.bin")
    golden.astype(np_type).tofile(f"{d_type}_golden_reduce_nansum.bin")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Param num must be at least 3.")
        print("Usage: python gen_data.py <shape> <dtype> [axes] [keepdims]")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")

    shape_str = sys.argv[1]
    d_type = sys.argv[2]
    axes = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    keepdims = sys.argv[4].lower() == 'true' if len(sys.argv) > 4 else True

    gen_data_and_golden(shape_str, d_type, axes, keepdims)
