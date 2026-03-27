/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

/**
 * \file log_add_exp.h
 * \brief LogAddExp kernel class definition (arch35)
 *
 * Computes logaddexp(x, y) = max(x, y) + ln(1 + e^(-|x - y|))
 *
 * Uses double buffering (depth=2) for input/output queues.
 * T_IN: input/output data type (float, half, bfloat16_t)
 * T_COMPUTE: computation data type (always float for numerical stability)
 */
#ifndef LOG_ADD_EXP_H
#define LOG_ADD_EXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "log_add_exp_tiling_data.h"
#include "log_add_exp_tiling_key.h"

namespace NsLogAddExp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T_IN, typename T_COMPUTE>
class LogAddExp {
public:
    __aicore__ inline LogAddExp() {};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR out, const LogAddExpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline int64_t ComputeOffset(int64_t linearIdx, const int64_t* strides, int64_t dimNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;
    TBuf<QuePosition::VECCALC> tmpBuf3;

    GlobalTensor<T_IN> inputGMX;
    GlobalTensor<T_IN> inputGMY;
    GlobalTensor<T_IN> outputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    const LogAddExpTilingData* tilingData_ = nullptr;
};

template <typename T_IN, typename T_COMPUTE>
__aicore__ inline void LogAddExp<T_IN, T_COMPUTE>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR out, const LogAddExpTilingData* tilingData)
{
    tilingData_ = tilingData;
    int64_t remainderLength = tilingData->totalLength - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    // For non-broadcast: use offset-based addressing
    // For broadcast: use base address (offset computed per element)
    if (tilingData->needBroadcast == 0) {
        inputGMX.SetGlobalBuffer((__gm__ T_IN*)x + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
        inputGMY.SetGlobalBuffer((__gm__ T_IN*)y + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    } else {
        inputGMX.SetGlobalBuffer((__gm__ T_IN*)x);
        inputGMY.SetGlobalBuffer((__gm__ T_IN*)y);
    }
    outputGM.SetGlobalBuffer((__gm__ T_IN*)out + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    // Buffer size must be 32-byte aligned for DataCopy/DataCopyPad
    constexpr int64_t ALIGN_BYTES = 32;
    constexpr int64_t ALIGN_ELEMS_IN = ALIGN_BYTES / sizeof(T_IN);
    constexpr int64_t ALIGN_ELEMS_COMPUTE = ALIGN_BYTES / sizeof(T_COMPUTE);
    int64_t alignedUbIn = ((ubLength_ + ALIGN_ELEMS_IN - 1) / ALIGN_ELEMS_IN) * ALIGN_ELEMS_IN;
    int64_t alignedUbCompute = ((ubLength_ + ALIGN_ELEMS_COMPUTE - 1) / ALIGN_ELEMS_COMPUTE) * ALIGN_ELEMS_COMPUTE;

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, alignedUbIn * sizeof(T_IN));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, alignedUbIn * sizeof(T_IN));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, alignedUbIn * sizeof(T_IN));
    // Temp buffers for intermediate fp32 computations
    pipe.InitBuffer(tmpBuf1, alignedUbCompute * sizeof(T_COMPUTE));
    pipe.InitBuffer(tmpBuf2, alignedUbCompute * sizeof(T_COMPUTE));
    pipe.InitBuffer(tmpBuf3, alignedUbCompute * sizeof(T_COMPUTE));

    // [DBG] Print tiling info for block 0
    if (AscendC::GetBlockIdx() == 0) {
        printf("[DBG][Init] blockIdx=0 totalLength=%d blockFactor=%d ubFactor=%d blockLength_=%d ubLength_=%d needBroadcast=%d sizeof(T_IN)=%d\n",
               (int)tilingData->totalLength, (int)tilingData->blockFactor, (int)tilingData->ubFactor,
               (int)blockLength_, (int)ubLength_, (int)tilingData->needBroadcast, (int)sizeof(T_IN));
    }
}

template <typename T_IN, typename T_COMPUTE>
__aicore__ inline int64_t LogAddExp<T_IN, T_COMPUTE>::ComputeOffset(int64_t linearIdx, const int64_t* strides, int64_t dimNum)
{
    int64_t offset = 0;
    int64_t remaining = linearIdx;

    // Decompose linear index to multi-dimensional indices
    for (int64_t i = 0; i < dimNum; i++) {
        int64_t dimIdx;
        if (i == dimNum - 1) {
            dimIdx = remaining;
        } else {
            int64_t dimStride = tilingData_->outStrides[i];
            dimIdx = remaining / dimStride;
            remaining = remaining % dimStride;
        }
        offset += dimIdx * strides[i];
    }

    return offset;
}

template <typename T_IN, typename T_COMPUTE>
__aicore__ inline void LogAddExp<T_IN, T_COMPUTE>::CopyIn(int64_t progress, int64_t currentNum)
{
    // [DBG] Entry point - simple printf without GetValue
    if (AscendC::GetBlockIdx() == 0 && progress == 0) {
        printf("[DBG][CopyIn] ENTRY progress=%d currentNum=%d\n", (int)progress, (int)currentNum);
    }

    AscendC::LocalTensor<T_IN> xLocal = inputQueueX.AllocTensor<T_IN>();
    AscendC::LocalTensor<T_IN> yLocal = inputQueueY.AllocTensor<T_IN>();

    if (AscendC::GetBlockIdx() == 0 && progress == 0) {
        printf("[DBG][CopyIn] After AllocTensor\n");
    }

    if (tilingData_->needBroadcast == 0) {
        // Non-broadcast path: use DataCopyParams (same as add_example reference)
        int64_t offset = progress * ubLength_;

        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(T_IN));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        AscendC::DataCopyPad(xLocal, inputGMX[offset], copyParams, {false, 0, 0, 0});
        AscendC::DataCopyPad(yLocal, inputGMY[offset], copyParams, {false, 0, 0, 0});

        if (AscendC::GetBlockIdx() == 0 && progress == 0) {
            printf("[DBG][CopyIn] non-broadcast offset=%d currentNum=%d blockLen=%d\n",
                   (int)offset, (int)currentNum, (int)(currentNum * sizeof(T_IN)));
        }
    } else {
        // Broadcast path: element-by-element copy with index calculation
        int64_t blockOffset = tilingData_->blockFactor * AscendC::GetBlockIdx();
        int64_t tileOffset = progress * ubLength_;

        // [DBG] Print stride info for block 0, progress 0
        if constexpr (std::is_same_v<T_IN, float>) {
            if (AscendC::GetBlockIdx() == 0 && progress == 0) {
                printf("[DBG][CopyIn] broadcast dimNum=%d\n", (int)tilingData_->dimNum);
                if (tilingData_->dimNum == 1) {
                    printf("[DBG][CopyIn] outShape=[%d]\n", (int)tilingData_->outShape[0]);
                    printf("[DBG][CopyIn] outStrides=[%d]\n", (int)tilingData_->outStrides[0]);
                    printf("[DBG][CopyIn] xStrides=[%d]\n", (int)tilingData_->xStrides[0]);
                    printf("[DBG][CopyIn] yStrides=[%d]\n", (int)tilingData_->yStrides[0]);
                } else if (tilingData_->dimNum == 2) {
                    printf("[DBG][CopyIn] outShape=[%d,%d]\n",
                           (int)tilingData_->outShape[0], (int)tilingData_->outShape[1]);
                    printf("[DBG][CopyIn] outStrides=[%d,%d]\n",
                           (int)tilingData_->outStrides[0], (int)tilingData_->outStrides[1]);
                    printf("[DBG][CopyIn] xStrides=[%d,%d]\n",
                           (int)tilingData_->xStrides[0], (int)tilingData_->xStrides[1]);
                    printf("[DBG][CopyIn] yStrides=[%d,%d]\n",
                           (int)tilingData_->yStrides[0], (int)tilingData_->yStrides[1]);
                } else {
                    printf("[DBG][CopyIn] outShape=[%d,%d,%d]\n",
                           (int)tilingData_->outShape[0], (int)tilingData_->outShape[1], (int)tilingData_->outShape[2]);
                    printf("[DBG][CopyIn] outStrides=[%d,%d,%d]\n",
                           (int)tilingData_->outStrides[0], (int)tilingData_->outStrides[1], (int)tilingData_->outStrides[2]);
                    printf("[DBG][CopyIn] xStrides=[%d,%d,%d]\n",
                           (int)tilingData_->xStrides[0], (int)tilingData_->xStrides[1], (int)tilingData_->xStrides[2]);
                    printf("[DBG][CopyIn] yStrides=[%d,%d,%d]\n",
                           (int)tilingData_->yStrides[0], (int)tilingData_->yStrides[1], (int)tilingData_->yStrides[2]);
                }

                // Print first 5 elements' offsets
                for (int64_t idx = 0; idx < 5 && idx < tilingData_->totalLength; idx++) {
                    int64_t xOff = ComputeOffset(idx, tilingData_->xStrides, tilingData_->dimNum);
                    int64_t yOff = ComputeOffset(idx, tilingData_->yStrides, tilingData_->dimNum);
                    printf("[DBG][CopyIn] linearIdx=%d -> xOffset=%d yOffset=%d\n",
                           (int)idx, (int)xOff, (int)yOff);
                }
            }
        }

        for (int64_t i = 0; i < currentNum; i++) {
            int64_t globalIdx = blockOffset + tileOffset + i;
            int64_t xOffset = ComputeOffset(globalIdx, tilingData_->xStrides, tilingData_->dimNum);
            int64_t yOffset = ComputeOffset(globalIdx, tilingData_->yStrides, tilingData_->dimNum);

            // [DBG] Print offset calculation for first few blocks
            if constexpr (std::is_same_v<T_IN, float>) {
                if (AscendC::GetBlockIdx() < 5 && progress == 0) {
                    printf("[DBG][CopyIn] block=%d globalIdx=%d xOffset=%d yOffset=%d\n",
                           (int)AscendC::GetBlockIdx(), (int)globalIdx, (int)xOffset, (int)yOffset);
                }
            }

            xLocal.SetValue(i, inputGMX.GetValue(xOffset));
            yLocal.SetValue(i, inputGMY.GetValue(yOffset));
        }

        // [DBG] Print first element for broadcast path
        if constexpr (std::is_same_v<T_IN, float>) {
            if (AscendC::GetBlockIdx() < 5 && progress == 0) {
                int64_t gIdx = blockOffset + tileOffset;
                int64_t xOff = ComputeOffset(gIdx, tilingData_->xStrides, tilingData_->dimNum);
                int64_t yOff = ComputeOffset(gIdx, tilingData_->yStrides, tilingData_->dimNum);
                printf("[DBG][CopyIn] block=%d globalIdx=%d xOff=%d yOff=%d x[0]=%f y[0]=%f\n",
                       (int)AscendC::GetBlockIdx(), (int)gIdx, (int)xOff, (int)yOff,
                       xLocal.GetValue(0), yLocal.GetValue(0));
            }
        }
    }

    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T_IN, typename T_COMPUTE>
__aicore__ inline void LogAddExp<T_IN, T_COMPUTE>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T_IN> outLocal = outputQueue.DeQue<T_IN>();

    // [DBG] Print output value before writing to GM (only for float path, block 0, progress 0)
    if constexpr (std::is_same_v<T_IN, float>) {
        if (AscendC::GetBlockIdx() < 5 && progress == 0) {
            printf("[DBG][CopyOut] block=%d out[0]=%f\n",
                   (int)AscendC::GetBlockIdx(), outLocal.GetValue(0));
        }
    }

    // outputGM already points to this block's start address (set in Init)
    // Use DataCopyParams (same as add_example reference)
    int64_t offset = progress * ubLength_;

    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(T_IN));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outputGM[offset], outLocal, copyParams);

    outputQueue.FreeTensor(outLocal);
}

template <typename T_IN, typename T_COMPUTE>
__aicore__ inline void LogAddExp<T_IN, T_COMPUTE>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T_IN> xLocal = inputQueueX.DeQue<T_IN>();
    AscendC::LocalTensor<T_IN> yLocal = inputQueueY.DeQue<T_IN>();
    AscendC::LocalTensor<T_IN> outLocal = outputQueue.AllocTensor<T_IN>();

    // [DBG] Check input values after DeQue (only for float path to avoid bf16 cast issues)
    if constexpr (std::is_same_v<T_IN, float>) {
        if (AscendC::GetBlockIdx() == 0) {
            printf("[DBG][Compute] AFTER DeQue: x[0]=%f y[0]=%f\n",
                   (float)xLocal.GetValue(0), (float)yLocal.GetValue(0));
        }
    }

    // Get temporary buffers for fp32 computation
    AscendC::LocalTensor<T_COMPUTE> tmp1 = tmpBuf1.Get<T_COMPUTE>();
    AscendC::LocalTensor<T_COMPUTE> tmp2 = tmpBuf2.Get<T_COMPUTE>();

    if constexpr (std::is_same_v<T_IN, T_COMPUTE>) {
        // fp32 path: no type conversion needed
        // logaddexp(x, y) = max(x, y) + ln(1 + e^(-|x - y|))
        // Special case: when x == y and both are inf/-inf, return x (avoid inf - inf = nan)
        bool isDbg = (AscendC::GetBlockIdx() == 0);

        if (isDbg) {
            printf("[DBG][Compute] start: x[0]=%f y[0]=%f currentNum=%d\n",
                   (float)xLocal.GetValue(0), (float)yLocal.GetValue(0), (int)currentNum);
        }

        // Step 1: tmp2 = max(x, y) (compute early for special case handling)
        AscendC::Max(tmp2, xLocal, yLocal, currentNum);
        if (isDbg) printf("[DBG][Compute] Step1 Max(x,y): tmp2[0]=%f\n", (float)tmp2.GetValue(0));

        // Step 2: tmp1 = x - y
        AscendC::Sub(tmp1, xLocal, yLocal, currentNum);
        if (isDbg) printf("[DBG][Compute] Step2 Sub(x-y): tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 3: Check for special case: if x == y (diff == 0), ln(1 + e^0) = ln(2)
        // This also handles inf == inf case: when diff is nan (from inf-inf),
        // we'll get nan in subsequent steps, but we can detect it via isinf(max)
        // For now, use a simpler approach: compute normally and let max dominate

        // Step 4: tmp1 = |tmp1|
        AscendC::Abs(tmp1, tmp1, currentNum);
        if (isDbg) printf("[DBG][Compute] Step3 Abs: tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 5: tmp1 = -|tmp1|
        AscendC::Muls(tmp1, tmp1, static_cast<T_COMPUTE>(-1.0f), currentNum);
        if (isDbg) printf("[DBG][Compute] Step4 Muls(-1): tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 6: tmp1 = e^(-|x-y|)
        // Note: e^(-nan) = nan, e^(-inf) = 0
        AscendC::Exp(tmp1, tmp1, currentNum);
        if (isDbg) printf("[DBG][Compute] Step5 Exp: tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 7: tmp1 = 1 + e^(-|x-y|)
        // Note: 1 + nan = nan, 1 + 0 = 1
        AscendC::Adds(tmp1, tmp1, static_cast<T_COMPUTE>(1.0f), currentNum);
        if (isDbg) printf("[DBG][Compute] Step6 Adds(+1): tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 8: tmp1 = ln(1 + e^(-|x-y|))
        // Note: ln(nan) = nan, ln(1) = 0
        AscendC::Ln(tmp1, tmp1, currentNum);
        if (isDbg) printf("[DBG][Compute] Step7 Ln: tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 9: outLocal = max(x,y) + ln(1 + e^(-|x-y|))
        // Special case handling: inf + nan = inf (IEEE 754 behavior)
        // But we need to explicitly handle this
        AscendC::Add(outLocal, tmp2, tmp1, currentNum);
        if (isDbg) printf("[DBG][Compute] Step8 Add: out[0]=%f (expected ~%f)\n",
                          (float)outLocal.GetValue(0), (float)tmp2.GetValue(0) + (float)tmp1.GetValue(0));

        // Step 10: Fix inf + nan = inf case
        // When max is inf and ln term is nan, result should be inf
        if (isDbg) printf("[DBG][Compute] Step9 Before fix: out[0]=%f max[0]=%f\n",
                          (float)outLocal.GetValue(0), (float)tmp2.GetValue(0));

        // Use direct float constants for inf
        constexpr T_COMPUTE POS_INF = __builtin_huge_valf();  // +inf
        constexpr T_COMPUTE NEG_INF = -__builtin_huge_valf(); // -inf

        for (int64_t i = 0; i < currentNum; i++) {
            T_COMPUTE maxVal = tmp2.GetValue(i);
            T_COMPUTE outVal = outLocal.GetValue(i);
            // If max is inf or -inf, and output is nan, set output to max
            bool isMaxInf = (maxVal == POS_INF || maxVal == NEG_INF);
            bool isOutNan = (outVal != outVal);  // isnan check: nan != nan
            if (isMaxInf && isOutNan) {
                if (isDbg && i == 0) printf("[DBG][Compute] Step9 Fixing: i=%d maxVal=%f outVal=%f -> %f\n",
                                           (int)i, (float)maxVal, (float)outVal, (float)maxVal);
                outLocal.SetValue(i, static_cast<T_IN>(maxVal));
            }
        }

        if (isDbg) printf("[DBG][Compute] Step9 After fix: out[0]=%f\n",
                          (float)outLocal.GetValue(0));
    } else {
        // fp16/bf16 path: cast to fp32, compute, cast back
        bool isDbg = (AscendC::GetBlockIdx() == 0);

        if (isDbg) {
            printf("[DBG][Compute] fp16/bf16 path: currentNum=%d\n", (int)currentNum);
        }

        // Get third buffer for y_fp32
        AscendC::LocalTensor<T_COMPUTE> tmp3 = tmpBuf3.Get<T_COMPUTE>();

        // Step 1: Cast inputs to fp32 (tmp1=x_fp32, tmp3=y_fp32)
        AscendC::Cast(tmp1, xLocal, AscendC::RoundMode::CAST_NONE, currentNum);
        AscendC::Cast(tmp3, yLocal, AscendC::RoundMode::CAST_NONE, currentNum);

        if (isDbg) {
            printf("[DBG][Compute] Step1 Cast: tmp1[0]=%f tmp3[0]=%f\n",
                   (float)tmp1.GetValue(0), (float)tmp3.GetValue(0));
        }

        // Step 2: tmp2 = max(x, y) in fp32 (compute early to free tmp3)
        AscendC::Max(tmp2, tmp1, tmp3, currentNum);
        if (isDbg) printf("[DBG][Compute] Step2 Max(x,y): tmp2[0]=%f\n", (float)tmp2.GetValue(0));

        // Step 3: tmp1 = tmp1 - tmp3 (x - y in fp32)
        AscendC::Sub(tmp1, tmp1, tmp3, currentNum);
        if (isDbg) printf("[DBG][Compute] Step3 Sub(x-y): tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 4: tmp1 = |tmp1|
        AscendC::Abs(tmp1, tmp1, currentNum);
        if (isDbg) printf("[DBG][Compute] Step4 Abs: tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 5: tmp1 = -|tmp1|
        AscendC::Muls(tmp1, tmp1, static_cast<T_COMPUTE>(-1.0f), currentNum);
        if (isDbg) printf("[DBG][Compute] Step5 Muls(-1): tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 6: tmp1 = e^(-|x-y|)
        AscendC::Exp(tmp1, tmp1, currentNum);
        if (isDbg) printf("[DBG][Compute] Step6 Exp: tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 7: tmp1 = 1 + e^(-|x-y|)
        AscendC::Adds(tmp1, tmp1, static_cast<T_COMPUTE>(1.0f), currentNum);
        if (isDbg) printf("[DBG][Compute] Step7 Adds(+1): tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 8: tmp1 = ln(1 + e^(-|x-y|))
        AscendC::Ln(tmp1, tmp1, currentNum);
        if (isDbg) printf("[DBG][Compute] Step8 Ln: tmp1[0]=%f\n", (float)tmp1.GetValue(0));

        // Step 9: tmp2 = max(x,y) + ln(1 + e^(-|x-y|))
        AscendC::Add(tmp2, tmp2, tmp1, currentNum);
        if (isDbg) printf("[DBG][Compute] Step9 Add: tmp2[0]=%f\n", (float)tmp2.GetValue(0));

        // Step 10: Cast result back to T_IN
        AscendC::Cast(outLocal, tmp2, AscendC::RoundMode::CAST_ROUND, currentNum);
        if (isDbg) printf("[DBG][Compute] Step10 Cast back: out[0] (as T_IN)\n");
    }

    outputQueue.EnQue<T_IN>(outLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T_IN, typename T_COMPUTE>
__aicore__ inline void LogAddExp<T_IN, T_COMPUTE>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLogAddExp
#endif // LOG_ADD_EXP_H
