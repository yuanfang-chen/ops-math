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
constexpr static int32_t CUTHREADS = 256;
constexpr uint16_t CORE_THREAD_NUM = 1024;
template <typename T, typename U>
class DropOutV3Impl {
public:
    __aicore__ inline DropOutV3Impl(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR noiseShape, GM_ADDR p, GM_ADDR seed, GM_ADDR offset, GM_ADDR y, GM_ADDR mask,
        GM_ADDR workspace, const DropOutV3TilingData *tilingData, TPipe *pipeIn);
    __aicore__ inline void Process(const DropOutV3TilingData *tilingData);

private:

private:
    TPipe *pipe_;
    GlobalTensor<T> xInputGm_;
    GlobalTensor<U> probInputGm_;
    GlobalTensor<T> yOutputGm_;
    GlobalTensor<uint8_t> maskOutputGm_;

    float prob_ = 0.0f;
};

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Init(
    GM_ADDR x, GM_ADDR noiseShape, GM_ADDR p, GM_ADDR seed, GM_ADDR offset, GM_ADDR y, GM_ADDR mask, 
    GM_ADDR workspace, const DropOutV3TilingData *tilingData, TPipe *pipeIn)
{
    // SetBuffer
    xInputGm_.SetGlobalBuffer((__gm__ T*)x);
    probInputGm_.SetGlobalBuffer((__gm__ U*)p);
    yOutputGm_.SetGlobalBuffer((__gm__ T*)y);
    maskOutputGm_.SetGlobalBuffer((__gm__ uint8_t*)mask);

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
    __gm__ volatile T* inputGM, __gm__ volatile T* outputGM, __gm__ volatile uint8_t* maskGM, 
    uint64_t totalThreads, uint64_t magic, uint64_t shift, int64_t elementNum,
    int64_t coreNum, int64_t seed, int64_t offset, float p, int64_t VEC)
{
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    float results[ALG_COUNTER_SIZE];
    float scale = 1.0f / p;
    PhiloxAlgParsInit(key, counter, seed, offset);
    int64_t idx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
    for (int64_t linearIndex = idx * VEC; linearIndex < elementNum; linearIndex += Simt::GetThreadNum() * Simt::GetBlockNum() * VEC) {
        ThreadMappingAndSkip<STEP, 0>(static_cast<uint32_t>(linearIndex), counter, magic, shift, totalThreads);
        PhiloxRandomSimt(key, counter, results);
        for (int64_t ii = 0; ii < VEC; ii ++) {
            int8_t maskBit = (results[ii] < p) ? 1 : 0;
            float tmpMul = scale * maskBit;
            outputGM[linearIndex + ii] = inputGM[linearIndex + ii] * tmpMul;
            int64_t maskIndex = (linearIndex + ii) / 8;
            int64_t bitPos = (linearIndex + ii) % 8;
            int8_t bitMask = 1 << bitPos;
            if (maskBit == 1) {
                maskGM[maskIndex] |= bitMask;
            }
            else {
                maskGM[maskIndex] &= ~bitMask;
            }
        }
    }
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(CORE_THREAD_NUM) inline void SimtDropOut(
    __gm__ volatile T* inputGM, __gm__ volatile T* outputGM, __gm__ volatile uint8_t* maskGM, 
    uint64_t roundedSize, uint64_t magic, uint64_t shift, int64_t elementNum,
    int64_t coreNum, int64_t seed, int64_t offset, float p)
{
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    float results[ALG_COUNTER_SIZE];
    float scale = 1.0f / p;
    PhiloxAlgParsInit(key, counter, seed, offset);
    int64_t idx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
    for (int64_t linearIndex = idx; linearIndex < roundedSize; linearIndex += Simt::GetThreadNum() * Simt::GetBlockNum() * STEP) {
        ThreadMappingAndSkip<STEP, 1>(static_cast<uint32_t>(linearIndex), counter, magic, shift, roundedSize);
        PhiloxRandomSimt(key, counter, results);
        for (int64_t ii = 0; ii < STEP; ii ++) {
            int64_t li = linearIndex + Simt::GetBlockNum() * Simt::GetThreadNum() * ii;
            if (li < elementNum) {
                int8_t maskBit = (results[ii] < p) ? 1 : 0;
                outputGM[li] = inputGM[li] * maskBit*scale;
                int64_t maskIndex = li / 8;
                int64_t bitPos = li % 8;
                int8_t bitMask = 1 << bitPos;
                if (maskBit == 1) {
                    maskGM[maskIndex] |= bitMask;
                }
                else {
                    maskGM[maskIndex] &= ~bitMask;
                }
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Process(const DropOutV3TilingData *tilingData)
{
    if (GetBlockIdx() >= tilingData->usedCoreNum) {
        return;
    }
    AscendC::printf("tilingData->elementNum = %ld", tilingData->elementNum);
    AscendC::printf("tilingData->usedCoreNum = %ld", tilingData->usedCoreNum);
    AscendC::printf("tilingData->key = %ld", tilingData->key);
    AscendC::printf("tilingData->counter = %ld", tilingData->counter);

    if (tilingData->elementNum % 2 == 0) {
        uint64_t blockNums = (tilingData->elementNum + CUTHREADS -1) / CUTHREADS;
        uint64_t totalThreads = blockNums * CUTHREADS;
        uint64_t magic, shift;
        GetUintDivMagicAndShift(magic, shift, totalThreads);
        int64_t VEC = (tilingData->elementNum % 4 == 0) ? 4 : 2;
        AscendC::Simt::VF_CALL<SimtDropOutVec<T>>(AscendC::Simt::Dim3(CORE_THREAD_NUM),
            (__gm__ volatile T*)(xInputGm_.GetPhyAddr()), (__gm__ volatile T*)(yOutputGm_.GetPhyAddr()), (__gm__ volatile uint8_t*)(maskOutputGm_.GetPhyAddr()),
            totalThreads, magic, shift, tilingData->elementNum, 
            tilingData->key,tilingData->counter, prob_, VEC);
    } else {
        uint64_t blockNums = ((tilingData->elementNum + CUTHREADS -1) / CUTHREADS < 624) ? ((tilingData->elementNum + CUTHREADS -1) / CUTHREADS) : 624; 
        uint64_t roundedSize = ((tilingData->elementNum - 1) / (CUTHREADS * blockNums * STEP) + 1) * (CUTHREADS * blockNums * STEP);
        uint64_t magic, shift;
        GetUintDivMagicAndShift(magic, shift, roundedSize);
        AscendC::Simt::VF_CALL<SimtDropOut<T>>(AscendC::Simt::Dim3(CORE_THREAD_NUM),
            (__gm__ volatile T*)(xInputGm_.GetPhyAddr()), (__gm__ volatile T*)(yOutputGm_.GetPhyAddr()), (__gm__ volatile uint8_t*)(maskOutputGm_.GetPhyAddr()),
            roundedSize, magic, shift, tilingData->elementNum,
            tilingData->key,tilingData->counter, prob_);
    }
}

}  // namespace DropOutV3

#endif  // DROP_OUT_V3_IMPL_H