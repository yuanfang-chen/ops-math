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
 * \file hypot_my_kernel.h
 * \brief
 */
#ifndef MY_KERNEL_H
#define MY_KERNEL_H
#include "kernel_operator.h"
using namespace AscendC;
__aicore__ inline uint32_t FindClosestPowerOfTwo(uint32_t n) {
    constexpr uint32_t totalShiftBits = 63;
    return totalShiftBits - ScalarCountLeadingZero(n);
}
template <typename T>
__aicore__ inline void BinaryBroadcastFirstAxis(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor, uint32_t firstAxis, uint32_t lastAxis) {
    uint32_t k = FindClosestPowerOfTwo(firstAxis);
    uint32_t splitK = 1 << k;
    uint32_t remain = firstAxis - splitK;

    LocalTensor<T> currBuff = dstTensor;
    if (splitK >= 1) {
        Adds(currBuff, srcTensor, static_cast<T>(0.0), lastAxis);
    }
    uint32_t stride = 1;
    while (stride < splitK) {
        uint32_t copyRows = stride;
        uint32_t totalRows = stride * 2;
        Adds<T>(currBuff[stride * lastAxis], currBuff, static_cast<T>(0.0), lastAxis * copyRows);
        stride <<= 1;
    }

    if (remain > 0) {
        Adds(currBuff[splitK * lastAxis], currBuff, static_cast<T>(0.0), lastAxis * remain);
    }
}
__aicore__ inline void Compute_iter(const LocalTensor<float> &outLocal, const LocalTensor<float> &inputLocal, const LocalTensor<float> &otherLocal,
                                    uint32_t iterSize) {
    LocalTensor<float> maxLocal = outLocal;
    LocalTensor<float> minLocal = inputLocal;
    Abs(inputLocal, inputLocal, iterSize);
    Abs(otherLocal, otherLocal, iterSize);
    Max(maxLocal, inputLocal, otherLocal, iterSize);
    Min(minLocal, inputLocal, otherLocal, iterSize);
    Div(minLocal, minLocal, maxLocal, iterSize);
    Mul(minLocal, minLocal, minLocal, iterSize);
    Adds(minLocal, minLocal, static_cast<float>(1.0), iterSize);
    Sqrt(minLocal, minLocal, iterSize);
    Mul(outLocal, maxLocal, minLocal, iterSize);
}
#endif // MY_KERNEL_H