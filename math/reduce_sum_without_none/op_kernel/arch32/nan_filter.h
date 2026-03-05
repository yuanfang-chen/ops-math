/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nan_filter.h
 * \brief NaN filter implementation for reduce sum without none op
 */

#ifndef NAN_FILTER_H
#define NAN_FILTER_H

#include "kernel_operator.h"

namespace ReduceSumWithoutNoneOp {

using namespace AscendC;  // 使用 AscendC 命名空间

// NaN 过滤通用实现
// NaN 值的 IEEE 754 特征：
// - FP16: 符号位=1，指数位=全 1，尾数位≠0
// - FP32: 符号位=1，指数位=全 1，尾数位≠0
// - BF16: 符号位=1，指数位=全 1，尾数位≠0
//
// NaN 判断方法：NaN != NaN（比较任何值（包括自身）返回 false）
// 过滤方法：Compare(src, src) 判断 NaN，Select(mask, src, 0) 替换 NaN 为 0

template <typename T>
__aicore__ inline void NanFilter(
    LocalTensor<T> dst,
    LocalTensor<T> src,
    LocalTensor<uint8_t> maskBuf,
    uint32_t length)
{
    // Step 1: NaN 判断 (Compare 指令)
    // NaN 比较任何值（包括自身）返回 false
    // mask=1 表示非 NaN, mask=0 表示 NaN
    Compare<T, uint8_t>(
        maskBuf,
        src,
        src,
        AscendC::CMPMODE::EQ,
        length);

    // Step 2: 替换 NaN 为 0 (Select 指令)
    // 使用 Select 模式 VSEL_TENSOR_SCALAR_MODE
    // mask=1 (非 NaN) → 保留原值（从 src 选取）
    // mask=0 (NaN)    → 替换为 0（从标量选取）
    Select<T, uint8_t>(
        dst,
        maskBuf,
        src,
        static_cast<T>(0),
        AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
        length);
}

}  // namespace ReduceSumWithoutNoneOp

#endif  // NAN_FILTER_H
