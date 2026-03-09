#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import numpy as np

__golden__ = {
  	"kernel": {
  	    "slice": "slice_golden"
  	    }
  	}
  	
def slice_golden(input_x, input_offsets, input_size,
                 **kwargs):
    '''
    Kernel golden for slice.
    All the parameters follow @slice_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
  	    input_formats, output_formats, input_ori_formats, output_ori_formats,
  	    input_dtypes, output_dtypes.
    '''
    import tensorflow as tf
    tf.compat.v1.disable_eager_execution()

    x_shape = input_x.shape
    x = tf.compat.v1.placeholder(dtype=input_x.dtype, shape=x_shape)

    with tf.compat.v1.Session() as sess:
        gather_res = tf.compat.v1.slice(x, input_offsets, input_size, name=None)
        res = sess.run(gather_res, feed_dict={x: input_x})
    
    return res
