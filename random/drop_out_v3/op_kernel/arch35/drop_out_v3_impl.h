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
constexpr static int32_t SIZE256 = 256;
constexpr static int32_t SIZE624 = 624;
constexpr int64_t CORE_ALIGN_SIZE = 512;
constexpr static int32_t UNROLL = 4;
constexpr static int32_t CUTHREADS = 256;
constexpr uint16_t CORE_THREAD_NUM = 1024;
constexpr static uint32_t byteBitRatio = 8;
template <typename T, typename U>
class DropOutV3Impl {
public:
    __aicore__ inline DropOutV3Impl(){};
    __aicore__ inline void Init(GM_ADDR p, GM_ADDR mask, GM_ADDR workspace, const DropOutV3TilingData *tilingData);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR mask, const DropOutV3TilingData *tilingData);
    __aicore__ inline void CopyInMask(const int64_t offset, const int64_t count);
    __aicore__ inline void CompareMask(uint32_t dataCount);
    __aicore__ inline void CopyOutMask(const int64_t offset, const int64_t count);
    __aicore__ inline void UpdateMask(const DropOutV3TilingData *tilingData);

private:
    TPipe *pipe_;
    GlobalTensor<U> probInputGm_;
    GlobalTensor<uint8_t> maskGM_;
    GlobalTensor<uint8_t> maskWorkspace_;
    TQue<QuePosition::VECIN, bufferNum_> maskInQueue_;
    TQue<QuePosition::VECOUT, bufferNum_> maskOutQueue_;


    float prob_ = 0.0f;
    uint32_t blockIdx_ = 0;
};

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Init(GM_ADDR p, GM_ADDR mask, GM_ADDR workspace, const DropOutV3TilingData *tilingData)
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
    
    maskGM_.SetGlobalBuffer((__gm__ uint8_t*)mask);
    maskWorkspace_.SetGlobalBuffer((__gm__ uint8_t*)workspace);

    pipe_->InitBuffer(maskInQueue_, SIZE2, tilingData->ubSize / SIZE4);  // 向下对齐256
    pipe_->InitBuffer(maskOutQueue_, SIZE2, tilingData->ubSize / SIZE4);

    prob_ = 1.0f - prob_;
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

            // int64_t maskIndex = (linearIndex + iVec) / SIZE8;
            // int64_t bitPos = (linearIndex + iVec) % SIZE8;
            // uint8_t bitMask = maskBit << bitPos;
            // maskGM[maskIndex] &= ~(1 << bitPos);
            // maskGM[maskIndex] |= bitMask;
            maskGM[linearIndex + iVec] = maskBit;
        }
    }
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(CORE_THREAD_NUM) inline void SimtDropOut(
    __gm__ volatile T *inputGM, __gm__ volatile T *outputGM, __gm__ volatile uint8_t *maskGM, uint64_t totalThreads, uint64_t magic, uint64_t shift, 
    int64_t elementNum, int64_t seed, int64_t offset, float p)
{
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    float scale = 1.0f / p;
    PhiloxAlgParsInit(key, counter, seed, offset);
    int64_t idx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
    for (int64_t linearIndex = idx; linearIndex < elementNum; 
         linearIndex += Simt::GetThreadNum() * Simt::GetBlockNum() * STEP) {
        uint32_t counterTmp[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
        CopyArray<ALG_COUNTER_SIZE>(counterTmp, counter);
        ThreadMappingAndSkip<STEP, 1>(linearIndex, counterTmp, magic, shift, totalThreads);
        float results[ALG_COUNTER_SIZE];
        PhiloxRandomSimt(key, counterTmp, results);
        for (uint8_t iStep = 0; iStep < STEP; iStep++) {
            int64_t li = linearIndex + Simt::GetBlockNum() * Simt::GetThreadNum() * iStep;
            if (li < elementNum) {
                uint8_t maskBit = (results[iStep] < p) ? 1 : 0;
                float fMaskBit = (results[iStep] < p) ? 1.0f : 0.0f;
                outputGM[li] = inputGM[li] * fMaskBit * scale;
                // int64_t maskIndex = li / SIZE8;
                // int64_t bitPos = li % SIZE8;
                // uint8_t bitMask = maskBit << bitPos;
                // maskGM[maskIndex] &= ~(1 << bitPos);
                // maskGM[maskIndex] |= bitMask;
                maskGM[li] = maskBit;
            }
        }
    }
}

__aicore__ inline void DropOutV3Impl<T, U>::CopyInMask(const int64_t offset, const int64_t count)
{
    LocalTensor<uint8_t> maskUb = maskInQueue_.AllocTensor<uint8_t>();
    DataCopyExtParams copyParams {
        static_cast<uint16_t>(1),
        static_cast<uint32_t>(count * sizeof(uint8_t)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<T> padParams {
        true,
        static_cast<uint8_t>(0),
        static_cast<uint8_t>(Ops::Base::CeilAlign(count, SIZE256) - count),
        static_cast<T>(0)
    };

    DataCopyPad(maskUb, maskWorkspace_[offset], copyParams, padParams);
    maskInQueue_.EnQue(maskUb);
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::CompareMask(uint32_t dataCount)
{
    LocalTensor<uint8_t> maskIn = maskInQueue_.DeQue<uint8_t>();
    LocalTensor<uint8_t> maskOut = maskOutQueue_.AllocTensor<uint8_t>();
    uint32_t countAlign256 = Ops::Base::CeilAlign(dataCount, SIZE256);
    AscendC::CompareScalar(maskOut, maskIn, static_cast<uint8_t>(0), CMPMODE::GE, countAlign256);

    maskOutQueue_.EnQue<T>(maskOut);
    maskInQueue_.FreeTensor(maskIn);
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::CopyOutMask(const int64_t offset, const int64_t count)
{
    LocalTensor<uint8_t> maskOutputUb = maskOutQueue_.DeQue<uint8_t>();
    DataCopyExtParams copyParamsMaskOut {
        static_cast<uint16_t>(1),
        static_cast<uint32_t>(Ops::Base::CeilDiv(count, byteBitRatio) * sizeof(uint8_t)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPad(maskGM_[offset / byteBitRatio], maskOutputUb, copyParamsMaskOut);
    maskOutQueue_.FreeTensor(maskOutputUb);
}

__aicore__ inline void DropOutV3Impl<T, U>::UpdateMask(const DropOutV3TilingData *tilingData)
{
    auto valueSize = sizeof(uint8_t);
    int64_t perCoreHandleMaskAlign =
        Ops::Base::CeilAlign(Ops::Base::CeilDiv(tilingData->elementNum, tilingData->blockNum), CORE_ALIGN_SIZE);
    int64_t simdBlockNum = Ops::Base::CeilDiv(tilingData->elementNum, perCoreHandleMaskAlign);
    if (blockIdx_ >= simdBlockNum) {
        return;
    }

    auto alignFactor = Ops::Base::GetUbBlockSize() / valueSize;
    int64_t ubFactor = Ops::Base::FloorAlign((tilingData->ubSize) / (valueSize * DOUBLE_BUFFER), alignFactor);
    int64_t blockFactor = Ops::Base::CeilDiv(perCoreHandleMaskAlign, ubFactor);
    int64_t tailUbFactor = perCoreHandleMaskAlign - (blockFactor - 1) * ubFactor;
    auto tailCoreHandleRandom = tilingData->elementNum - (simdBlockNum - 1) * perCoreHandleMaskAlign;
    if (blockIdx_ == simdBlockNum - 1) {
        blockFactor = Ops::Base::CeilDiv(tailCoreHandleRandom, ubFactor);
        tailUbFactor = tailCoreHandleRandom - (blockFactor - 1) * ubFactor;
    }
    int64_t blockOffSet = blockIdx_ * perCoreHandleMaskAlign;

    for (auto idx = 0; idx < blockFactor; idx++) {
        int64_t currUbTilingSize = ubFactor;
        if (idx == blockFactor - 1) {
            currUbTilingSize = tailUbFactor;
        }
        CopyInMask(blockOffSet + idx * ubFactor, currUbTilingSize);
        CompareMask(currUbTilingSize);
        CopyOutMask(blockOffSet + idx * ubFactor, currUbTilingSize);
    }
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Process(
    GM_ADDR x, GM_ADDR y, GM_ADDR mask, const DropOutV3TilingData *tilingData)
{
    if (GetBlockIdx() >= tilingData->usedCoreNum) {
        return;
    }
    // 2048 / 256 * 78 * 256 = 159744

    int64_t blockSize = 256;
    int64_t maxThreadsPerMultiProcessor = 2048;
    int64_t blocksPerSM = maxThreadsPerMultiProcessor / blockSize;
    int64_t multiProcessorCount = 78;
    int64_t grid = (tilingData->elementNum + blockSize - 1) / blockSize;
    grid = (multiProcessorCount * blocksPerSM < grid) ? multiProcessorCount * blocksPerSM : grid;
    int64_t counterOffset = ((tilingData->elementNum - 1) / (blockSize * grid * UNROLL) + 1) * UNROLL;

    if (tilingData->elementNum % 2 == 0) {
        // uint64_t blockNums = (tilingData->elementNum + CUTHREADS - 1) / CUTHREADS;
        uint64_t totalThreads = grid * CUTHREADS;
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
            (__gm__ volatile T*)x, (__gm__ volatile T*)y, (__gm__ volatile uint8_t*)(maskWorkspace_.GetPhyAddr()), (__gm__ volatile uint8_t*)(maskGM_.GetPhyAddr()),
            totalThreads, magic, shift, tilingData->elementNum, tilingData->key, tilingData->counter, prob_, vec, scal);
    } else {
        // uint64_t blockNums = ((tilingData->elementNum + CUTHREADS -1) / CUTHREADS < SIZE624) ? 
        //     ((tilingData->elementNum + CUTHREADS -1) / CUTHREADS) : SIZE624; 
        // uint64_t totalThreads = ((tilingData->elementNum - 1) / (CUTHREADS * blockNums * STEP) + 1) * (CUTHREADS * blockNums * STEP);
        
        uint64_t totalThreads = grid * CUTHREADS;
        uint64_t magic, shift;
        GetUintDivMagicAndShift(magic, shift, totalThreads);
        AscendC::Simt::VF_CALL<SimtDropOut<T>>(AscendC::Simt::Dim3(CORE_THREAD_NUM),
            (__gm__ volatile T*)x, (__gm__ volatile T*)y, (__gm__ volatile uint8_t*)(maskWorkspace_.GetPhyAddr()),
            totalThreads, magic, shift, tilingData->elementNum, tilingData->key, tilingData->counter, prob_);
    }
    SyncAll();
    UpdateMask(tilingData);
}

}  // namespace DropOutV3

#endif  // DROP_OUT_V3_IMPL_H