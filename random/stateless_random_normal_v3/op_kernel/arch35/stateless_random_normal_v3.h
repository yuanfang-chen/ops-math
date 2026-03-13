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
 * \file stateless_random_normal_v3.h
 * \brief
 */

#ifndef STATELESS_RANDOM_NORMAL_V3_H
#define STATELESS_RANDOM_NORMAL_V3_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "../../random_common/arch35/random_kernel_base.h"

namespace StatelessRandomNormalV3Simd {
using namespace AscendC;
using namespace RandomKernelBase;

constexpr uint16_t BUFFER_NUM = 2;
constexpr uint16_t DOUBLE_UNIFORM_RESULT = 2;
constexpr uint16_t RESULT_ELEMENT_CNT = 4;
constexpr uint16_t CONST_64 = 64;
constexpr uint16_t CONST_128 = 128;

template <typename T>
class StatelessRandomNormalV3 {
public:
    __aicore__ inline StatelessRandomNormalV3() {};
    __aicore__ inline void Init(GM_ADDR y, GM_ADDR mean, GM_ADDR stdev, const RandomUnifiedTilingDataStruct* __restrict tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const RandomUnifiedTilingDataStruct* __restrict tilingData);
    __aicore__ inline void ApplyMeanStdev(const uint32_t calCount);
    __aicore__ inline uint32_t ROUND_UP32(const uint32_t x) const;
private:
    TPipe* pipe_;

    static constexpr uint32_t MEAN_SCALAR_FLAG = 0x1;
    static constexpr uint32_t STDEV_SCALAR_FLAG = 0x2;

    GlobalTensor<T> outputGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> stdevGm_;

    TBuf<QuePosition::VECCALC> philoxQueBuf_;
    TBuf<QuePosition::VECCALC> philoxQueBufY_;
    TBuf<QuePosition::VECCALC> uniformResult_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQue_;

    uint32_t blockNum_ = 0;
    uint32_t blockTilingSize_ = 0;
    uint32_t tailBlockTilingSize_ = 0;
    uint32_t ubTilingSize_ = 0;
    uint32_t currBlockTilingSize_ = 0;
    uint32_t currUbTilingSize_ = 0;
    uint64_t blockOffset_ = 0;
    uint64_t currOffset_ = 0;
    uint32_t ubLoopCnt_ = 0;
    uint32_t key_[ALG_KEY_SIZE] = {0};
    uint32_t counter_[ALG_COUNTER_SIZE] = {0};
    uint32_t israndom_ = 0;
    static constexpr AscendC::MicroAPI::CastTrait castTraitB16ToB32 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::MicroAPI::CastTrait castTraitB32ToB16 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
};

template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::Init(
    GM_ADDR y, GM_ADDR mean, GM_ADDR stdev, const RandomUnifiedTilingDataStruct* __restrict tilingData, TPipe* pipe)
{
    ParseTilingData(tilingData);
    auto blockIdx = GetBlockIdx();
    blockOffset_ = blockIdx * blockTilingSize_;

    if (blockIdx == blockNum_ - 1) {
        currBlockTilingSize_ = tailBlockTilingSize_;
    } else {
        currBlockTilingSize_ = blockTilingSize_;
    }

    // ubTiling size less than block tiling size
    if (ubTilingSize_ > currBlockTilingSize_) {
        ubTilingSize_ = currBlockTilingSize_;
    }

    outputGm_.SetGlobalBuffer((__gm__ T*)y);
    meanGm_.SetGlobalBuffer((__gm__ float*)mean);
    stdevGm_.SetGlobalBuffer((__gm__ float*)stdev);
    uint32_t bufSize = static_cast<uint32_t>((ubTilingSize_ * sizeof(float) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE);
    pipe_ = pipe;
    pipe_->InitBuffer(philoxQueBuf_, bufSize);
    pipe_->InitBuffer(philoxQueBufY_, bufSize);
    pipe_->InitBuffer(uniformResult_, bufSize);
    pipe_->InitBuffer(outQue_, BUFFER_NUM, bufSize);
}

template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::Process()
{
    auto groupCnt = (blockOffset_ + RESULT_ELEMENT_CNT - 1) / RESULT_ELEMENT_CNT;
    SkipLo(counter_, groupCnt);
    ubLoopCnt_ = (currBlockTilingSize_ + ubTilingSize_ - 1) / ubTilingSize_;
    for (auto idx = 0; idx < ubLoopCnt_; idx++) {
        currUbTilingSize_ = ubTilingSize_;
        if ((idx == ubLoopCnt_ - 1) && (currBlockTilingSize_ % ubTilingSize_ != 0)) {
            currUbTilingSize_ = currBlockTilingSize_ % ubTilingSize_;
        }
        currOffset_ = blockOffset_ + idx * ubTilingSize_;
        LocalTensor<uint32_t> philoxRes = philoxQueBuf_.Get<uint32_t>();
        LocalTensor<float> yOutputTmp = uniformResult_.Get<float>();
        uint32_t uniformResCount = Ops::Base::CeilDiv(currUbTilingSize_, static_cast<uint32_t>(DOUBLE_UNIFORM_RESULT)) * DOUBLE_UNIFORM_RESULT;
        PhiloxRandom<10>(
            philoxRes, {key_[0], key_[1]}, {counter_[0], counter_[1], counter_[2], counter_[3]}, uniformResCount);
        Uint32ToFloat(yOutputTmp, philoxRes, uniformResCount);

        LocalTensor<float> v1Result = philoxQueBuf_.Get<float>();
        LocalTensor<float> u2Result = philoxQueBufY_.Get<float>();
        BoxMullerFloatSIMD<T>(yOutputTmp, v1Result, u2Result, uniformResCount);

        LocalTensor<float> yOutput = outQue_.AllocTensor<float>();
        BoxMullerMulSIMD<T>(yOutputTmp, v1Result, u2Result, yOutput, uniformResCount);
        outQue_.EnQue(yOutput);
        yOutput = outQue_.DeQue<float>();
        outQue_.FreeTensor(yOutput);

        LocalTensor<float> normalFloatResult = philoxQueBuf_.Get<float>();
        LocalTensor<T> typedOutput = outQue_.AllocTensor<T>();
        Float32Conversion(typedOutput, normalFloatResult, currUbTilingSize_);
        outQue_.EnQue(typedOutput);

        ApplyMeanStdev(currUbTilingSize_);

        LocalTensor<T> copyOutput = outQue_.DeQue<T>();
        CopyOut(copyOutput, outputGm_, static_cast<uint32_t>(1),
                static_cast<uint32_t>(currUbTilingSize_ * sizeof(T)), static_cast<int64_t>(currOffset_));
        outQue_.FreeTensor(copyOutput);

        groupCnt = (currUbTilingSize_ + RESULT_ELEMENT_CNT - 1) / RESULT_ELEMENT_CNT;
        SkipLo(counter_, groupCnt);
    }
}

template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ParseTilingData(
    const RandomUnifiedTilingDataStruct* __restrict tilingData)
{
    blockNum_ = tilingData->usedCoreNum;
    blockTilingSize_ = tilingData->normalCoreProNum;
    tailBlockTilingSize_ = tilingData->tailCoreProNum;
    ubTilingSize_ = tilingData->singleBufferSize;
    israndom_ = tilingData->israndom; 
    for (uint32_t i = 0; i < ALG_KEY_SIZE; i++) {
        key_[i] = tilingData->key[i];
    }
    for (uint32_t i = 0; i < ALG_COUNTER_SIZE; i++) {
        counter_[i] = tilingData->counter[i];
    }
}

template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ApplyMeanStdev(const uint32_t calCount)
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    uint32_t Count = calCount;
    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();

    bool meanIsTensor = !(israndom_ & MEAN_SCALAR_FLAG);
    bool stdevIsTensor = !(israndom_ & STDEV_SCALAR_FLAG);

    if (meanIsTensor || stdevIsTensor) { //判断 mean 或 stdev 中是否有任何一个是 tensor
        // === Tensor path: DataCopyPad + Mul/Add in float domain ===
        float meanScalar, stdevScalar;                                                                                                                                                                                                      
        if (!meanIsTensor) {                                                                                                                                                                                                              
            meanScalar = meanGm_(0);
        }
        if (!stdevIsTensor) {
            stdevScalar = stdevGm_(0);
        }
        __local_mem__ float* meanAddr = nullptr;
        __local_mem__ float* stdevAddr = nullptr;

        if (meanIsTensor) {
            LocalTensor<float> meanLocal = philoxQueBufY_.Get<float>();
            meanAddr = (__local_mem__ float*)meanLocal.GetPhyAddr();
            DataCopyExtParams cp;
            cp.blockCount = 1;
            cp.blockLen = ROUND_UP32(calCount * sizeof(float));
            DataCopyPadExtParams<float> pp{false, 0, 0, 0};
            DataCopyPad(meanLocal, meanGm_[currOffset_], cp, pp);
        }
        if (stdevIsTensor) {
            LocalTensor<float> stdevLocal = uniformResult_.Get<float>();
            stdevAddr = (__local_mem__ float*)stdevLocal.GetPhyAddr();
            DataCopyExtParams cp;
            cp.blockCount = 1;
            cp.blockLen = ROUND_UP32(calCount * sizeof(float));
            DataCopyPadExtParams<float> pp{false, 0, 0, 0};
            DataCopyPad(stdevLocal, stdevGm_[currOffset_], cp, pp);
        }
        event_t eventId = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);

        uint32_t loopsize = Ops::Base::GetVRegSize() / sizeof(float);
        uint16_t looptimes = Ops::Base::CeilDiv(Count, loopsize);

        __VEC_SCOPE__
        {
            if constexpr (AscendC::IsSameType<T, float>::value) {
                MicroAPI::RegTensor<float> vRegY, vRegOther, vRegTmp, vRegResult;
                for (uint16_t i = 0; i < looptimes; i++) {
                    uint32_t cnt = static_cast<uint32_t>(
                        (i < looptimes - 1) ? loopsize : Count - i * loopsize);
                    MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(cnt);
                    MicroAPI::DataCopy(vRegY, yOutputAddr + i * loopsize);
                    if (stdevIsTensor) {
                        MicroAPI::DataCopy(vRegOther, stdevAddr + i * loopsize);
                        MicroAPI::Mul(vRegTmp, vRegY, vRegOther, curMask);
                    } else {
                        MicroAPI::Muls(vRegTmp, vRegY, stdevScalar, curMask);
                    }
                    if (meanIsTensor) {
                        MicroAPI::DataCopy(vRegOther, meanAddr + i * loopsize);
                        MicroAPI::Add(vRegResult, vRegTmp, vRegOther, curMask);
                    } else {
                        MicroAPI::Adds(vRegResult, vRegTmp, meanScalar, curMask);
                    }
                    MicroAPI::DataCopy(yOutputAddr + i * loopsize, vRegResult, curMask);
                }
            } else {
                MicroAPI::RegTensor<T> vRegY;
                MicroAPI::RegTensor<float> vRegYF, vRegOther, vRegTmp, vRegResult;
                MicroAPI::RegTensor<T> vRegOut;
                for (uint16_t i = 0; i < looptimes; i++) {
                    uint32_t cnt = static_cast<uint32_t>(
                        (i < looptimes - 1) ? loopsize : Count - i * loopsize);
                    MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(cnt);
                    MicroAPI::DataCopy(vRegY, yOutputAddr + i * loopsize);
                    MicroAPI::Cast<float, T, castTraitB16ToB32>(vRegYF, vRegY, curMask);
                    if (stdevIsTensor) {
                        MicroAPI::DataCopy(vRegOther, stdevAddr + i * loopsize);
                        MicroAPI::Mul(vRegTmp, vRegYF, vRegOther, curMask);
                    } else {
                        MicroAPI::Muls(vRegTmp, vRegYF, stdevScalar, curMask);
                    }
                    if (meanIsTensor) {
                        MicroAPI::DataCopy(vRegOther, meanAddr + i * loopsize);
                        MicroAPI::Add(vRegResult, vRegTmp, vRegOther, curMask);
                    } else {
                        MicroAPI::Adds(vRegResult, vRegTmp, meanScalar, curMask);
                    }
                    MicroAPI::Cast<T, float, castTraitB32ToB16>(vRegOut, vRegResult, curMask);
                    MicroAPI::Pack((MicroAPI::RegTensor<uint16_t>&)vRegOut,
                                   (MicroAPI::RegTensor<uint32_t>&)vRegOut);
                    MicroAPI::DataCopy(yOutputAddr + i * loopsize, vRegOut, curMask);
                }
            }
        }
    } else {
        // === All-scalar path: Muls/Adds, loopsize by sizeof(T) ===
        float mean_ = meanGm_(0);
        float stdev_ = stdevGm_(0);
        uint32_t loopsize = Ops::Base::GetVRegSize() / sizeof(float);
        AscendC::printf("loopsize:%u",loopsize);
        uint16_t looptimes = Ops::Base::CeilDiv(Count, loopsize);

        __VEC_SCOPE__
        {
            if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
                MicroAPI::RegTensor<T> vReg0;
                MicroAPI::RegTensor<T> vReg1;
                MicroAPI::RegTensor<T> vReg2;
                MicroAPI::RegTensor<T> vReg3;
                MicroAPI::RegTensor<T> vRegMeanBf16;
                // 使用标量 Cast 直接将 float 转为 bfloat16_t
                bfloat16_t bf16Stdev = Cast(stdev_);
                bfloat16_t bf16Mean = Cast(mean_);
                uint32_t cnt = CONST_64;
                MicroAPI::MaskReg curMask2 = AscendC::MicroAPI::UpdateMask<T>(cnt);
                // 用 bfloat16 标量直接填充 bfloat16 向量寄存器
                MicroAPI::Duplicate(vReg1, bf16Stdev, curMask2);
                MicroAPI::Duplicate(vRegMeanBf16, bf16Mean, curMask2);

                for (uint16_t i = 0; i < looptimes; i++) {
                    AscendC::MicroAPI::DataCopy(vReg0, yOutputAddr + i * loopsize);
                    AscendC::MicroAPI::Mul(vReg2, vReg0, vReg1, curMask2);
                    AscendC::MicroAPI::Add(vReg3, vReg2, vRegMeanBf16, curMask2);
                    AscendC::MicroAPI::DataCopy(yOutputAddr + i * loopsize, vReg3, curMask2);
                }
            } else {
                uint32_t loopsize = Ops::Base::GetVRegSize() / sizeof(T);
                uint16_t looptimes = Ops::Base::CeilDiv(Count, loopsize);
                MicroAPI::RegTensor<T> vReg0;
                MicroAPI::RegTensor<T> vReg1;
                MicroAPI::RegTensor<T> vReg2;
                MicroAPI::RegTensor<T> vReg3;
                MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<T, MicroAPI::MaskPattern::ALL>();
                T scaleMean = static_cast<T>(mean_);
                T scaleStdev = static_cast<T>(stdev_);
                MicroAPI::Duplicate(vReg1, scaleStdev, maskAll);
                uint32_t cnt = sizeof(T) == sizeof(float) ? CONST_64 : CONST_128;
                MicroAPI::MaskReg curMask = AscendC::MicroAPI::UpdateMask<T>(cnt);
                for (uint16_t i = 0; i < looptimes; i++) {
                    AscendC::MicroAPI::DataCopy(vReg0, yOutputAddr + i * loopsize);
                    AscendC::MicroAPI::Mul(vReg2, vReg0, vReg1, curMask);
                    AscendC::MicroAPI::Adds(vReg3, vReg2, scaleMean, curMask);
                    AscendC::MicroAPI::DataCopy(yOutputAddr + i * loopsize, vReg3, curMask);
                }
            }
        }
    }
    outQue_.EnQue(yOutput);
}


template <typename T>
__aicore__ inline uint32_t StatelessRandomNormalV3<T>::ROUND_UP32(const uint32_t x) const
{
    if (x % BLOCK_SIZE != 0) {
        return (x / BLOCK_SIZE + 1) * BLOCK_SIZE;
    }
    return x;
}
} // namespace StatelessRandomNormalV3Simd

#endif // STATELESS_RANDOM_NORMAL_V3_H