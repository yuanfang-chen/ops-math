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
 * \file my_hard_swish.h
 * \brief MyHardSwish kernel implementation
 */
#ifndef __MY_HARD_SWISH_H__
#define __MY_HARD_SWISH_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "my_hard_swish_tiling_data.h"
#include "my_hard_swish_tiling_key.h"

namespace NsMyHardSwish {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // Double buffering

template <typename T>
class MyHardSwish {
public:
    __aicore__ inline MyHardSwish(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const MyHardSwishTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void MyHardSwish<T>::Init(GM_ADDR x, GM_ADDR y, const MyHardSwishTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void MyHardSwish<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, {false, 0, 0, 0});
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void MyHardSwish<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void MyHardSwish<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // HardSwish: y = x * min(max(x + 3, 0), 6) / 6
    // We need to use yLocal as temporary buffer first, then compute final result

    // Step 1: tmp = x + 3 (use yLocal as temporary buffer)
    T scalar3 = static_cast<T>(3.0);
    AscendC::Adds(yLocal, xLocal, scalar3, currentNum);

    // Step 2: tmp = max(tmp, 0) = ReLU(tmp)
    T scalar0 = static_cast<T>(0.0);
    AscendC::Maxs(yLocal, yLocal, scalar0, currentNum);

    // Step 3: tmp = min(tmp, 6) = ReLU6(tmp)
    T scalar6 = static_cast<T>(6.0);
    AscendC::Mins(yLocal, yLocal, scalar6, currentNum);

    // Step 4: tmp = tmp / 6
    T scalarDiv = static_cast<T>(1.0 / 6.0);
    AscendC::Muls(yLocal, yLocal, scalarDiv, currentNum);

    // Step 5: y = x * tmp (now yLocal contains the final result)
    AscendC::Mul(yLocal, xLocal, yLocal, currentNum);

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void MyHardSwish<T>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsMyHardSwish
#endif // __MY_HARD_SWISH_H__
