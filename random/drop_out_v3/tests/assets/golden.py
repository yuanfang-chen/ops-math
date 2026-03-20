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
import struct
import copy
from functools import reduce
from typing import List

__golden__ = {
    "kernel": {
        "drop_out_v3": "drop_out_v3_golden"
    }
}


def numpy_bfloat16():
    try:
        from ml_dtypes import bfloat16
    except ModuleNotFoundError:
        try:
            import tensorflow
            bfloat16 = tensorflow.bfloat16.as_numpy_dtype
        except ModuleNotFoundError:
            raise RuntimeError("ml-dtypes or tensorflow is needed to support bfloat16 dtype!!!")
    return bfloat16


PHILOX_M4_32 = [0xD2511F53, 0xCD9E8D57]
PHILOX_W_32 = [0x9E3779B9, 0xBB67AE85]
VAL_1 = 0
VAL_2 = 1
VAL_3 = 2
VAL_4 = 3
MASK_32 = 0xffffffff


class PhiloxRandom(object):
    @staticmethod
    def philox4_round(counter, key, philox_m, len_w, mask_w):
        prod = philox_m[VAL_1] * counter[VAL_1]
        hi_1 = prod >> len_w
        lo_1 = prod & mask_w
        prod = philox_m[VAL_2] * counter[VAL_3]
        hi_2 = prod >> len_w
        lo_2 = prod & mask_w
        counter[VAL_1] = hi_2 ^ counter[VAL_2] ^ key[VAL_1]
        counter[VAL_2] = lo_2
        counter[VAL_3] = hi_1 ^ counter[VAL_4] ^ key[VAL_2]
        counter[VAL_4] = lo_1

    @staticmethod
    def philox4_bumpkey(key, philox_w, mask_w):
        key[VAL_1] = (key[VAL_1] + philox_w[VAL_1]) & mask_w
        key[VAL_2] = (key[VAL_2] + philox_w[VAL_2]) & mask_w

    def philox(self, counter, key, philox_round, philox_m, philox_bumpkey, philox_w, len_w, mask_w, rounds):
        for i in range(rounds - 1):
            philox_round(counter, key, philox_m, len_w, mask_w)
            philox_bumpkey(key, philox_w, mask_w)
        philox_round(counter, key, philox_m, len_w, mask_w)
        return counter

    def philox4_32(self, counter, key, rounds):
        return self.philox(counter, key, self.philox4_round, PHILOX_M4_32, self.philox4_bumpkey, PHILOX_W_32, 32,
                           MASK_32, rounds)

    def inc_counter(self, counter):
        for i in range(4):
            counter[i] = (counter[i] + 1) & MASK_32
            if counter[i] != 0:
                return counter
        return counter

    def philox_random(self, rounds, counter, key, count):
        ret = list()
        for i in range((count + 255) // 256 * 256 // 4):
            ret.extend(self.philox4_32(counter[:], key[:], rounds))
            counter = self.inc_counter(counter[:])
        return np.array(ret)[:count]


def gen_key_and_counter(seed: int, offset: List[int]) -> (List, List):
    seed_low_index = 0
    seed_high_index = 1
    offset_low_index = 2
    offset_high_index = 3
    key_ = [0] * 2
    counter_ = [0] * 4
    key_[seed_low_index] = seed & MASK_32
    key_[seed_high_index] = (seed >> 32) & MASK_32
    counter_[offset_low_index] = offset[1] & MASK_32
    counter_[offset_high_index] = (offset[1] >> 32) & MASK_32
    return key_, counter_


def philox(rounds: int, counter: List, key: List, count: int) -> List:
    obj = PhiloxRandom()
    return obj.philox_random(rounds, counter, key, count)


def update_prob_type(prob, dtype):
    bf16 = numpy_bfloat16()
    if dtype in ["bfloat16", "bfloat16_t"]:
        return np.array(prob).astype(bf16).astype(np.cfloat).astype(bf16).item()
    elif dtype in ["half", "float16", "float16_t"]:
        return np.array(prob).astype(np.half).astype(np.cfloat).astype(np.half).item()
    return prob


def tradition_round(number):
    decimal_part = number - int(number)
    if decimal_part >= 0.5:
        return int(number) + 1
    else:
        return int(number)


def compare_scalar(rst_lst: List, prob):
    rst_np = np.array(rst_lst)
    prob_np = np.array(prob)
    mask = (rst_np <= prob_np)
    rst_np[mask] = 1
    rst_np[~mask] = 0
    return rst_np


def binary_array_to_uint8(binary_array):
    binary_array = np.array(binary_array, dtype=np.uint8)
    padding = 8 - (len(binary_array) % 8)
    if padding != 8:
        binary_array = np.pad(binary_array, (0, padding), mode='constant', constant_values=0)
    uint8_values = np.packbits(binary_array, bitorder='little')
    return uint8_values


def curand_uniform(x: List[int]) -> List[float]:
    CURAND_2POW32_INV = 2 ** (-32)
    return x * CURAND_2POW32_INV + (CURAND_2POW32_INV / 2.0)


def uniform_pt(philox_random, prob, dtype):
    uniform_out = curand_uniform(philox_random)
    prob = update_prob_type(prob, dtype)
    return uniform_out, prob


def drop_out_v3_compute(x_in, prob, seed, offset, dtype='float', rounds=10):
    count = reduce(lambda x, y: x * y, x_in.shape)
    (key, counter) = gen_key_and_counter(seed, offset)
    philox_random = philox(rounds, counter, key, count)
    (uniform_out, prob) = uniform_pt(philox_random, prob, dtype)

    mask_out = compare_scalar(uniform_out, prob)
    mask_uint8 = binary_array_to_uint8(mask_out)
    y_out = copy.deepcopy(x_in.flatten())
    mask_bool = mask_out.astype(bool)[:count]
    y_out[mask_bool] = y_out[mask_bool] * (1 / prob)
    y_out[~mask_bool] = 0
    return y_out, mask_uint8


def drop_out_v3_golden(x_np, **kwargs):
    '''
    Golden function for drop_out_v3.
    All the parameters (names and order) follow @drop_out_v3_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    other_runtime_params = kwargs.get('other_runtime_params', {})
    p = other_runtime_params.get('p')
    seed = other_runtime_params.get('seed')
    offset = other_runtime_params.get('offset')
    x_type = x_np.dtype
    dst, mask = drop_out_v3_compute(x_np, p, seed, offset)
    return [dst.astype(x_type, copy=False), mask.astype(np.uint8)]
