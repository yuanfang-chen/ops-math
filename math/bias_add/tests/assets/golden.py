#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
bias_add
"""

__golden__ = {
    "kernel": {
        "bias_add": "bias_add_golden"
    }
}

def bias_add_golden(x1, x2, data_format=None, **kwargs):
    import tensorflow as tf

    tf.compat.v1.disable_eager_execution()
    input0 = tf.compat.v1.placeholder(shape=x1.shape, dtype=x1.dtype)
    input1 = tf.compat.v1.placeholder(shape=x2.shape, dtype=x2.dtype)

    out = tf.nn.bias_add(input0, input1, data_format=data_format, name="biasadd")
    feed_dict = {input0: x1, input1: x2}
    init_op = tf.compat.v1.global_variables_initializer()

    with tf.compat.v1.Session() as sess:
        sess.run(init_op)
        res = sess.run(out, feed_dict=feed_dict)
        # TODO
    return res.astype(x1.dtype)