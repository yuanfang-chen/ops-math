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
 * \file deepnorm_kernel.h
 * \brief DeepNorm Kernel实现
 */
#ifndef DEEPNORM_KERNEL_H
#define DEEPNORM_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch32/deepnorm_tilingdata.h"
#include "arch32/deepnorm_tilingkey.h"

namespace NsDeepnorm {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <uint32_t TEMPLATE_MODE>
class Deepnorm {
public:
    __aicore__ inline Deepnorm(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gx, GM_ADDR gamma, GM_ADDR beta,
        GM_ADDR mean, GM_ADDR rstd, GM_ADDR y,
        const DeepnormTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueGx;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueGamma;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueBeta;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueMean;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueRstd;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<float> inputGMX;
    GlobalTensor<float> inputGMGx;
    GlobalTensor<float> inputGMGamma;
    GlobalTensor<float> inputGMBeta;
    GlobalTensor<float> outputGMMean;
    GlobalTensor<float> outputGMRstd;
    GlobalTensor<float> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t reduceElements_ = 0;
    float alpha_ = 0.3f;
    float epsilon_ = 1e-6f;
};

template <uint32_t TEMPLATE_MODE>
__aicore__ inline void Deepnorm<TEMPLATE_MODE>::Init(
    GM_ADDR x, GM_ADDR gx, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR mean, GM_ADDR rstd, GM_ADDR y,
    const DeepnormTilingData* tilingData)
{
    // Phase 1: AR-全载模式，按照 A1 维度进行核切分
    int64_t a1Elements = tilingData->a1Elements;
    int64_t reduceElements = tilingData->reduceElements;
    alpha_ = tilingData->alpha;
    epsilon_ = tilingData->epsilon;
    reduceElements_ = reduceElements;

    // 计算当前核处理的 A1 切片数
    int64_t remainderLength = a1Elements - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    // 设置 GlobalTensor
    // 每个核处理 blockLength_ * reduceElements 个元素
    int64_t offset = tilingData->blockFactor * AscendC::GetBlockIdx() * reduceElements;
    int64_t totalElementsPerCore = blockLength_ * reduceElements;

    inputGMX.SetGlobalBuffer((__gm__ float*)x + offset, totalElementsPerCore);
    inputGMGx.SetGlobalBuffer((__gm__ float*)gx + offset, totalElementsPerCore);
    inputGMGamma.SetGlobalBuffer((__gm__ float*)gamma, 1);  // Phase 1: gamma 是标量
    inputGMBeta.SetGlobalBuffer((__gm__ float*)beta, 1);    // Phase 1: beta 是标量
    outputGMMean.SetGlobalBuffer((__gm__ float*)mean + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    outputGMRstd.SetGlobalBuffer((__gm__ float*)rstd + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ float*)y + offset, totalElementsPerCore);

    // 初始化 UB buffer
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(float));
    pipe.InitBuffer(inputQueueGx, BUFFER_NUM, ubLength_ * sizeof(float));
    pipe.InitBuffer(inputQueueGamma, BUFFER_NUM, sizeof(float));
    pipe.InitBuffer(inputQueueBeta, BUFFER_NUM, sizeof(float));
    pipe.InitBuffer(outputQueueMean, BUFFER_NUM, sizeof(float));
    pipe.InitBuffer(outputQueueRstd, BUFFER_NUM, sizeof(float));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(float));
}

template <uint32_t TEMPLATE_MODE>
__aicore__ inline void Deepnorm<TEMPLATE_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<float> xLocal = inputQueueX.AllocTensor<float>();
    LocalTensor<float> gxLocal = inputQueueGx.AllocTensor<float>();
    LocalTensor<float> gammaLocal = inputQueueGamma.AllocTensor<float>();
    LocalTensor<float> betaLocal = inputQueueBeta.AllocTensor<float>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, {false, 0, 0, 0});
    DataCopyPad(gxLocal, inputGMGx[progress * ubLength_], copyParams, {false, 0, 0, 0});
    DataCopy(gammaLocal, inputGMGamma[0], 1);
    DataCopy(betaLocal, inputGMBeta[0], 1);

    inputQueueX.EnQue(xLocal);
    inputQueueGx.EnQue(gxLocal);
    inputQueueGamma.EnQue(gammaLocal);
    inputQueueBeta.EnQue(betaLocal);
}

template <uint32_t TEMPLATE_MODE>
__aicore__ inline void Deepnorm<TEMPLATE_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<float> meanLocal = outputQueueMean.DeQue<float>();
    LocalTensor<float> rstdLocal = outputQueueRstd.DeQue<float>();
    LocalTensor<float> yLocal = outputQueueY.DeQue<float>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopy(outputGMMean[progress], meanLocal, 1);
    DataCopy(outputGMRstd[progress], rstdLocal, 1);
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);

    outputQueueMean.FreeTensor(meanLocal);
    outputQueueRstd.FreeTensor(rstdLocal);
    outputQueueY.FreeTensor(yLocal);
}

template <uint32_t TEMPLATE_MODE>
__aicore__ inline void Deepnorm<TEMPLATE_MODE>::Compute(int64_t currentNum)
{
    LocalTensor<float> xLocal = inputQueueX.DeQue<float>();
    LocalTensor<float> gxLocal = inputQueueGx.DeQue<float>();
    LocalTensor<float> gammaLocal = inputQueueGamma.DeQue<float>();
    LocalTensor<float> betaLocal = inputQueueBeta.DeQue<float>();

    LocalTensor<float> meanLocal = outputQueueMean.AllocTensor<float>();
    LocalTensor<float> rstdLocal = outputQueueRstd.AllocTensor<float>();
    LocalTensor<float> yLocal = outputQueueY.AllocTensor<float>();

    // Phase 1: AR-全载模式，A0=1，gamma/beta 是标量
    // 步骤1: x' = alpha * x + gx
    LocalTensor<float> xPrimeLocal = xLocal;
    Muls(xPrimeLocal, xLocal, alpha_, currentNum);
    Add(xPrimeLocal, xPrimeLocal, gxLocal, currentNum);

    // 步骤2: mean = reduce_mean(x')
    float meanVal = 0.0f;
    ReduceSum(meanLocal, xPrimeLocal, currentNum);
    Muls(meanLocal, meanLocal, 1.0f / static_cast<float>(reduceElements_), 1);

    // 步骤3: var = reduce_mean((x' - mean)^2)
    Sub(xPrimeLocal, xPrimeLocal, meanLocal, currentNum);
    Mul(xPrimeLocal, xPrimeLocal, xPrimeLocal, currentNum);
    float varVal = 0.0f;
    ReduceSum(rstdLocal, xPrimeLocal, currentNum);
    Muls(rstdLocal, rstdLocal, 1.0f / static_cast<float>(reduceElements_), 1);

    // 步骤4: rstd = sqrt(var + epsilon)
    Adds(rstdLocal, rstdLocal, epsilon_, 1);
    Sqrt(rstdLocal, rstdLocal, 1);

    // 步骤5: y = ((x' - mean) / rstd) * gamma + beta
    Sub(xPrimeLocal, xPrimeLocal, meanLocal, currentNum);
    Div(xPrimeLocal, xPrimeLocal, rstdLocal, currentNum);
    Mul(xPrimeLocal, xPrimeLocal, gammaLocal, currentNum);
    Add(xPrimeLocal, xPrimeLocal, betaLocal, currentNum);

    // 复制到输出
    DataCopy(yLocal, xPrimeLocal, currentNum);

    outputQueueMean.EnQue(meanLocal);
    outputQueueRstd.EnQue(rstdLocal);
    outputQueueY.EnQue(yLocal);

    inputQueueX.FreeTensor(xLocal);
    inputQueueGx.FreeTensor(gxLocal);
    inputQueueGamma.FreeTensor(gammaLocal);
    inputQueueBeta.FreeTensor(betaLocal);
}

template <uint32_t TEMPLATE_MODE>
__aicore__ inline void Deepnorm<TEMPLATE_MODE>::Process()
{
    int64_t loopCount = (blockLength_ * reduceElements_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ?
            (blockLength_ * reduceElements_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsDeepnorm
#endif // DEEPNORM_KERNEL_H
