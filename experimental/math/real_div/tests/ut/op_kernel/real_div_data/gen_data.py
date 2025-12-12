#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np
import re
import tensorflow as tf


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


def real_div_test(x1, x2):
    x1 = tf.convert_to_tensor(x1)
    x2 = tf.convert_to_tensor(x2)
    dtype = x1.dtype
    impl_mode = os.environ.get('HIGH_PERFORMANCE')
    if (dtype == tf.float16 and impl_mode) or dtype in (tf.int32, tf.bool):
        x1 = tf.cast(x1, tf.float32)
        x2 = tf.cast(x2, tf.float32)
    res = tf.math.divide(x=x1, y=x2)
    if dtype != res.dtype and dtype != tf.bool:
        if res.dtype in (tf.int32, ):
            res = tf.floor(res)
        res = tf.cast(res, dtype)
    res = res.numpy()
    return res


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": tf.bfloat16.as_numpy_dtype,
        "int32": np.int32,
        "bool": np.bool_
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)
    tmp_input_x1 = np.random.choice([0, 0.5, 1, 65504, np.nan, np.inf], size=size)
    tmp_input_x2 = tmp_input.reshape(shape).astype(np_type)
    tmp_golden = real_div_test(tmp_input_x1, tmp_input_x2)

    tmp_input_x1.astype(np_type).tofile(f"{d_type}_input_t_real_div_x1.bin")
    tmp_input_x1.astype(np_type).tofile(f"{d_type}_input_t_real_div_x2.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_real_div.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])



