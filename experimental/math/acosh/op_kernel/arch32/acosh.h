/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 

/*!
 * \file acosh.h
 * \brief Acosh 算子 kernel 类定义（arch32 架构）
 *
 * 算子公式：
 *   acosh(x) = ln(x + sqrt(x² - 1))
 *   定义域：x >= 1
 *
 * 模板参数说明：
 *   - T: 数据类型（float/half）
 *   - BUFFER_MODE: 缓冲模式（0=单缓冲, 1=双缓冲）
 */
#ifndef ACOSH_H
#define ACOSH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "acosh_tiling_data.h"
#include "acosh_tiling_key.h"

namespace NsAcosh {

using namespace AscendC;

template <typename T, int BUFFER_MODE>
class Acosh {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline Acosh(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AcoshTilingData* tilingData);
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

template <typename T, int BUFFER_MODE>
__aicore__ inline void Acosh<T, BUFFER_MODE>::Init(GM_ADDR x, GM_ADDR y, const AcoshTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Acosh<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, {false, 0, 0, 0});
    inputQueueX.EnQue(xLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Acosh<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Acosh<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();

    // 实现 Acosh 公式: acosh(x) = ln(x + sqrt(x² - 1))
    
    // 创建临时tensor
    AscendC::LocalTensor<T> tmp1 = inputQueueX.template AllocTensor<T>();  // x²
    AscendC::LocalTensor<T> tmp2 = inputQueueX.template AllocTensor<T>();  // x² - 1
    AscendC::LocalTensor<T> tmp3 = inputQueueX.template AllocTensor<T>();  // sqrt(x² - 1)
    AscendC::LocalTensor<T> tmp4 = inputQueueX.template AllocTensor<T>();  // x + sqrt(x² - 1)

    // 步骤1: 计算 x²
    AscendC::Mul(tmp1, xLocal, xLocal, currentNum);

    // 步骤2: 计算 x² - 1
    T oneValue = static_cast<T>(1.0);
    AscendC::Adds(tmp2, tmp1, -oneValue, currentNum);

    // 步骤3: 计算 sqrt(x² - 1)
    AscendC::Sqrt(tmp3, tmp2, currentNum);

    // 步骤4: 计算 x + sqrt(x² - 1)
    AscendC::Add(tmp4, xLocal, tmp3, currentNum);

    // 步骤5: 计算 ln(x + sqrt(x² - 1))
    AscendC::Ln(yLocal, tmp4, currentNum);

    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueX.FreeTensor(tmp1);
    inputQueueX.FreeTensor(tmp2);
    inputQueueX.FreeTensor(tmp3);
    inputQueueX.FreeTensor(tmp4);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Acosh<T, BUFFER_MODE>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAcosh
#endif // ACOSH_H
