/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DROP_OUT_V3_IMPL_H
#define DROP_OUT_V3_IMPL_H

#include "../../random_common/arch35/random_kernel_base.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"

namespace DropOutV3 {
using namespace AscendC;
using namespace RandomKernelBase;
constexpr static int32_t STEP = 4;
constexpr static int32_t SIZE2 = 2;
constexpr static int32_t SIZE4 = 4;
constexpr static int32_t SIZE8 = 8;
constexpr static int32_t SIZE16 = 16;
constexpr static int32_t SIZE624 = 624;
constexpr static int32_t UNROLL = 4;
constexpr static int32_t CUTHREADS = 256;
constexpr uint16_t CORE_THREAD_NUM = 1024;
template <typename T, typename U>
class DropOutV3Impl {
public:
    __aicore__ inline DropOutV3Impl(){};
    __aicore__ inline void Init(GM_ADDR p);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR mask, const DropOutV3TilingData *tilingData);

private:
    TPipe *pipe_;
    GlobalTensor<U> probInputGm_;
    float prob_ = 0.0f;
};

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Init(GM_ADDR p)
{
    // SetBuffer
    probInputGm_.SetGlobalBuffer((__gm__ U *)p);

    U currProb = probInputGm_.GetValue(0);
    if constexpr (AscendC::IsSameType<U, half>::value) {
        prob_ = static_cast<float>(currProb);
    } else if constexpr (AscendC::IsSameType<U, float>::value) {
        prob_ = static_cast<U>(currProb);
    } else if constexpr (AscendC::IsSameType<U, bfloat16_t>::value) {
        prob_ = AscendC::ToFloat(currProb);
    }
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(CORE_THREAD_NUM) inline void SimtDropOutVec(
    __gm__ volatile T *inputGM, __gm__ volatile T *outputGM, __gm__ volatile uint8_t *maskGM, uint64_t totalThreads, uint64_t magic, uint64_t shift, 
    int64_t elementNum, int64_t seed, int64_t offset, float p, int64_t vec, int64_t scal)
{
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    // todo 除0
    float scale = 1.0f / p;
    PhiloxAlgParsInit(key, counter, seed, offset);
    int64_t idx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
    int32_t randSize = (vec + SIZE4 - 1) / 4;
    for (int64_t linearIndex = idx * vec; linearIndex < elementNum; 
         linearIndex += Simt::GetThreadNum() * Simt::GetBlockNum() * vec) {
        float resultsAll[SIZE16] = {0.0};
        for (uint8_t randIdx = 0; randIdx < randSize; randIdx++) {
            uint32_t counterTmp[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            CopyArray<ALG_COUNTER_SIZE>(counterTmp, counter);
            ThreadMappingAndSkip<STEP, 0>((linearIndex + randIdx * SIZE4) * scal, counterTmp, magic, shift, totalThreads);
            float results[ALG_COUNTER_SIZE];
            PhiloxRandomSimt(key, counterTmp, results);
            for (uint8_t i = 0; i < SIZE4; i++) {
                resultsAll[randIdx * SIZE4 + i] = results[i];
            }
        }
        for (uint8_t iVec = 0; iVec < vec; iVec++) {
            uint8_t maskBit = (resultsAll[iVec] < p) ? 1 : 0;
            float fMaskBit = (resultsAll[iVec] < p) ? 1.0f : 0.0f;
            outputGM[linearIndex + iVec] = inputGM[linearIndex + iVec] * scale * fMaskBit;

            int64_t maskIndex = (linearIndex + iVec) / SIZE8;
            int64_t bitPos = (linearIndex + iVec) % SIZE8;
            uint8_t bitMask = maskBit << bitPos;
            if (maskBit == 1) {
                maskGM[maskIndex] |= bitMask;
            } else {
                maskGM[maskIndex] &= ~bitMask;
            }
        }
    }
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(CORE_THREAD_NUM) inline void SimtDropOut(
    __gm__ volatile T *inputGM, __gm__ volatile T *outputGM, __gm__ volatile uint8_t *maskGM, uint64_t roundedSize, uint64_t magic, uint64_t shift, 
    int64_t elementNum, int64_t seed, int64_t offset, float p)
{
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    float scale = 1.0f / p;
    PhiloxAlgParsInit(key, counter, seed, offset);
    int64_t idx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
    for (int64_t linearIndex = idx; linearIndex < roundedSize; 
         linearIndex += Simt::GetThreadNum() * Simt::GetBlockNum() * STEP) {
        uint32_t counterTmp[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
        CopyArray<ALG_COUNTER_SIZE>(counterTmp, counter);
        ThreadMappingAndSkip<STEP, 1>(linearIndex, counterTmp, magic, shift, roundedSize);
        float results[ALG_COUNTER_SIZE];
        PhiloxRandomSimt(key, counterTmp, results);
        for (uint8_t iStep = 0; iStep < STEP; iStep++) {
            int64_t li = linearIndex + Simt::GetBlockNum() * Simt::GetThreadNum() * iStep;
            if (li < elementNum) {
                uint8_t maskBit = (results[iStep] < p) ? 1 : 0;
                float fMaskBit = (results[iStep] < p) ? 1.0f : 0.0f;
                outputGM[li] = inputGM[li] * fMaskBit * scale;
                int64_t maskIndex = li / SIZE8;
                int64_t bitPos = li % SIZE8;
                uint8_t bitMask = maskBit << bitPos;
                if (maskBit == 1) {
                    maskGM[maskIndex] |= bitMask;
                } else {
                    maskGM[maskIndex] &= ~bitMask;
                }
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Process(
    GM_ADDR x, GM_ADDR y, GM_ADDR mask, const DropOutV3TilingData *tilingData)
{
    if (GetBlockIdx() >= tilingData->usedCoreNum) {
        return;
    }
    AscendC::printf("tilingData->elementNum = %ld", tilingData->elementNum);
    AscendC::printf("tilingData->usedCoreNum = %ld", tilingData->usedCoreNum);
    AscendC::printf("tilingData->key = %ld", tilingData->key);
    AscendC::printf("tilingData->counter = %ld", tilingData->counter);

    // 2048 / 256 * 78 * 256 = 159744

    int64_t blockSize = 256;
    int64_t maxThreadsPerMultiProcessor = 2048;
    int64_t blocksPerSM = maxThreadsPerMultiProcessor / blockSize;
    int64_t multiProcessorCount = 78;
    int64_t grid = (tilingData->elementNum + blockSize - 1) / blockSize;
    grid = (multiProcessorCount * blocksPerSM < grid) ? multiProcessorCount * blocksPerSM : grid;
    int64_t counterOffset = ((tilingData->elementNum - 1) / (blockSize * grid * UNROLL) + 1) * UNROLL;

    AscendC::printf("blockSize = %ld", blockSize);
    AscendC::printf("maxThreadsPerMultiProcessor = %ld", maxThreadsPerMultiProcessor);
    AscendC::printf("blocksPerSM = %ld", blocksPerSM);
    AscendC::printf("multiProcessorCount = %ld", multiProcessorCount);
    AscendC::printf("grid = %ld", grid);
    AscendC::printf("counterOffset = %ld", counterOffset);

    if (tilingData->elementNum % 2 == 0) {

        uint64_t blockNums = (tilingData->elementNum + CUTHREADS - 1) / CUTHREADS;
        uint64_t totalThreads = blockNums * CUTHREADS;
        uint64_t magic, shift;
        GetUintDivMagicAndShift(magic, shift, totalThreads);
        int64_t vec = 2;
        int64_t scal = 1;
        if (tilingData->elementNum % SIZE16 == 0) {
            vec = SIZE16;
        } else if (tilingData->elementNum % SIZE8 == 0) {
            vec = SIZE8;
        } else if (tilingData->elementNum % SIZE4 == 0) {
            vec = SIZE4;
        } else {
            scal = 2;
        }

        AscendC::Simt::VF_CALL<SimtDropOutVec<T>>(AscendC::Simt::Dim3(CORE_THREAD_NUM),
            (__gm__ volatile T*)x, (__gm__ volatile T*)y, (__gm__ volatile uint8_t*)mask,
            totalThreads, magic, shift, tilingData->elementNum, tilingData->key, tilingData->counter, prob_, vec, scal);
    } else {
        uint64_t blockNums = ((tilingData->elementNum + CUTHREADS -1) / CUTHREADS < SIZE624) ? 
            ((tilingData->elementNum + CUTHREADS -1) / CUTHREADS) : SIZE624; 
        uint64_t roundedSize = ((tilingData->elementNum - 1) / (CUTHREADS * blockNums * STEP) + 1) * (CUTHREADS * blockNums * STEP);
        uint64_t magic, shift;
        GetUintDivMagicAndShift(magic, shift, roundedSize);
        AscendC::Simt::VF_CALL<SimtDropOut<T>>(AscendC::Simt::Dim3(CORE_THREAD_NUM),
            (__gm__ volatile T*)x, (__gm__ volatile T*)y, (__gm__ volatile uint8_t*)mask,
            roundedSize, magic, shift, tilingData->elementNum, tilingData->key, tilingData->counter, prob_);
    }
}

}  // namespace DropOutV3

#endif  // DROP_OUT_V3_IMPL_H