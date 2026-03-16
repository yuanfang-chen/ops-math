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
 * \brief Refactored with CopyIn/Compute separation per RegBase programming model.
 *        - CopyInMeanStdev: dedicated DMA function for mean/stdev GM->UB transfer
 *        - ApplyMeanStdev*: pure VF compute functions, no GM access, no if inside VLOOP
 *        - Tiling-driven buffer allocation: extra TQue for Tensor mean/stdev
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

template <typename T>
class StatelessRandomNormalV3 {
public:
    __aicore__ inline StatelessRandomNormalV3() {};
    __aicore__ inline void Init(GM_ADDR y, GM_ADDR mean, GM_ADDR stdev,
                                const RandomUnifiedTilingDataStruct* __restrict tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const RandomUnifiedTilingDataStruct* __restrict tilingData);
    // CopyIn: 将 mean/stdev Tensor 数据从 GM 搬运到 UB（搬运与计算分离）
    __aicore__ inline void CopyInMeanStdev(const uint32_t calCount);

    // 四种 ApplyMeanStdev 变体，按 mean/stdev 的 scalar/tensor 组合分离，VF 内无 if 分支
    __aicore__ inline void ApplyMeanStdevBothTensor(const uint32_t calCount);
    __aicore__ inline void ApplyMeanStdevMeanScalar(const uint32_t calCount);
    __aicore__ inline void ApplyMeanStdevStdevScalar(const uint32_t calCount);
    __aicore__ inline void ApplyMeanStdevBothScalar(const uint32_t calCount);

    __aicore__ inline uint32_t ROUND_UP32(const uint32_t x) const;

private:
    TPipe* pipe_;

    static constexpr uint32_t MEAN_SCALAR_FLAG = 1;
    static constexpr uint32_t STDEV_SCALAR_FLAG = 2;

    GlobalTensor<T> outputGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> stdevGm_;

    // 基础 buffer（Philox 生成 + Box-Muller 变换）
    TBuf<QuePosition::VECCALC> philoxQueBuf_;
    TBuf<QuePosition::VECCALC> philoxQueBufY_;
    TBuf<QuePosition::VECCALC> uniformResult_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQue_;

    // Tensor 场景下 mean/stdev 的独立搬运 buffer（CopyIn 专用）
    // 仅在对应输入为 Tensor 时由 Init 初始化
    TQue<QuePosition::VECIN, 1> meanInQue_;
    TQue<QuePosition::VECIN, 1> stdevInQue_;

    uint32_t blockNum_ = 0;
    uint64_t blockTilingSize_ = 0;
    uint64_t tailBlockTilingSize_ = 0;
    uint32_t ubTilingSize_ = 0;
    uint64_t currBlockTilingSize_ = 0;
    uint32_t currUbTilingSize_ = 0;
    uint64_t blockOffset_ = 0;
    uint64_t currOffset_ = 0;
    uint32_t ubLoopCnt_ = 0;
    uint32_t key_[ALG_KEY_SIZE] = {0};
    uint32_t counter_[ALG_COUNTER_SIZE] = {0};
    uint32_t isRandom_ = 0;

    bool meanIsTensor_ = false;
    bool stdevIsTensor_ = false;

    // 标量场景下缓存的 mean/stdev 值，Init 中一次性从 GM 读取
    float meanScalar_ = 0.0f;
    float stdevScalar_ = 0.0f;

    static constexpr AscendC::MicroAPI::CastTrait castTraitB16ToB32 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::MicroAPI::CastTrait castTraitB32ToB16 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
};

// ======================== Init ========================
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::Init(
    GM_ADDR y, GM_ADDR mean, GM_ADDR stdev,
    const RandomUnifiedTilingDataStruct* __restrict tilingData, TPipe* pipe)
{
    ParseTilingData(tilingData);
    auto blockIdx = GetBlockIdx();
    blockOffset_ = blockIdx * blockTilingSize_;

    if (blockIdx == blockNum_ - 1) {
        currBlockTilingSize_ = tailBlockTilingSize_;
    } else {
        currBlockTilingSize_ = blockTilingSize_;
    }

    if (ubTilingSize_ > currBlockTilingSize_) {
        ubTilingSize_ = currBlockTilingSize_;
    }

    outputGm_.SetGlobalBuffer((__gm__ T*)y);
    meanGm_.SetGlobalBuffer((__gm__ float*)mean);
    stdevGm_.SetGlobalBuffer((__gm__ float*)stdev);

    uint32_t bufSize = static_cast<uint32_t>(
        (ubTilingSize_ * sizeof(float) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE);
    pipe_ = pipe;
    pipe_->InitBuffer(philoxQueBuf_, bufSize);
    pipe_->InitBuffer(philoxQueBufY_, bufSize);
    pipe_->InitBuffer(uniformResult_, bufSize);
    pipe_->InitBuffer(outQue_, BUFFER_NUM, bufSize);

    // Tensor 场景：为 mean/stdev 分配独立的 CopyIn buffer
    // Scalar 场景：一次性从 GM 读取标量值并缓存
    meanIsTensor_ = !(isRandom_ & MEAN_SCALAR_FLAG);
    stdevIsTensor_ = !(isRandom_ & STDEV_SCALAR_FLAG);
    if (meanIsTensor_) {
        pipe_->InitBuffer(meanInQue_, 1, bufSize);
    } else {
        meanScalar_ = meanGm_.GetValue(0);
    }
    if (stdevIsTensor_) {
        pipe_->InitBuffer(stdevInQue_, 1, bufSize);
    } else {
        stdevScalar_ = stdevGm_.GetValue(0);
    }
}

// ======================== Process ========================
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

        // Step 1: Philox 随机数生成
        LocalTensor<uint32_t> philoxRes = philoxQueBuf_.Get<uint32_t>();
        LocalTensor<float> yOutputTmp = uniformResult_.Get<float>();
        uint32_t uniformResCount = Ops::Base::CeilDiv(currUbTilingSize_,
            static_cast<uint32_t>(DOUBLE_UNIFORM_RESULT)) * DOUBLE_UNIFORM_RESULT;
        PhiloxRandom<10>(
            philoxRes, {key_[0], key_[1]},
            {counter_[0], counter_[1], counter_[2], counter_[3]}, uniformResCount);
        Uint32ToFloat(yOutputTmp, philoxRes, uniformResCount);

        // Step 2: Box-Muller 变换
        LocalTensor<float> v1Result = philoxQueBuf_.Get<float>();
        LocalTensor<float> u2Result = philoxQueBufY_.Get<float>();
        BoxMullerFloatSIMD<T>(yOutputTmp, v1Result, u2Result, uniformResCount);

        LocalTensor<float> yOutput = outQue_.AllocTensor<float>();
        BoxMullerMulSIMD<T>(yOutputTmp, v1Result, u2Result, yOutput, uniformResCount);
        outQue_.EnQue(yOutput);
        yOutput = outQue_.DeQue<float>();
        outQue_.FreeTensor(yOutput);

        // Step 3: Float32 → 目标类型转换
        LocalTensor<float> normalFloatResult = philoxQueBuf_.Get<float>();
        LocalTensor<T> typedOutput = outQue_.AllocTensor<T>();
        Float32Conversion(typedOutput, normalFloatResult, currUbTilingSize_);
        outQue_.EnQue(typedOutput);

        // Step 4: CopyIn mean/stdev（搬运阶段，仅 Tensor 场景执行）
        CopyInMeanStdev(currUbTilingSize_);

        // Step 5: ApplyMeanStdev（纯计算阶段，根据 isRandom_ 选择无分支变体）
        if (meanIsTensor_ && stdevIsTensor_) {
            ApplyMeanStdevBothTensor(currUbTilingSize_);
        } else if (meanIsTensor_) {
            ApplyMeanStdevStdevScalar(currUbTilingSize_);
        } else if (stdevIsTensor_) {
            ApplyMeanStdevMeanScalar(currUbTilingSize_);
        } else {
            ApplyMeanStdevBothScalar(currUbTilingSize_);
        }

        // Step 6: CopyOut
        LocalTensor<T> copyOutput = outQue_.DeQue<T>();
        CopyOut(copyOutput, outputGm_, static_cast<uint32_t>(1),
                static_cast<uint32_t>(currUbTilingSize_ * sizeof(T)),
                static_cast<int64_t>(currOffset_));
        outQue_.FreeTensor(copyOutput);

        groupCnt = (currUbTilingSize_ + RESULT_ELEMENT_CNT - 1) / RESULT_ELEMENT_CNT;
        SkipLo(counter_, groupCnt);
    }
}

// ======================== ParseTilingData ========================
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ParseTilingData(
    const RandomUnifiedTilingDataStruct* __restrict tilingData)
{
    blockNum_ = tilingData->usedCoreNum;
    blockTilingSize_ = tilingData->normalCoreProNum;
    tailBlockTilingSize_ = tilingData->tailCoreProNum;
    ubTilingSize_ = tilingData->singleBufferSize;
    isRandom_ = tilingData->isRandom;
    for (uint32_t i = 0; i < ALG_KEY_SIZE; i++) {
        key_[i] = tilingData->key[i];
    }
    for (uint32_t i = 0; i < ALG_COUNTER_SIZE; i++) {
        counter_[i] = tilingData->counter[i];
    }
}

// ======================== CopyInMeanStdev ========================
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::CopyInMeanStdev(const uint32_t calCount)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(calCount * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

    if (meanIsTensor_) {
        LocalTensor<float> meanLocal = meanInQue_.AllocTensor<float>();
        DataCopyPad(meanLocal, meanGm_[currOffset_], copyParams, padParams);
        meanInQue_.EnQue(meanLocal);
    }
    if (stdevIsTensor_) {
        LocalTensor<float> stdevLocal = stdevInQue_.AllocTensor<float>();
        DataCopyPad(stdevLocal, stdevGm_[currOffset_], copyParams, padParams);
        stdevInQue_.EnQue(stdevLocal);
    }
}

// ======================== ApplyMeanStdevBothTensor ========================
// mean=Tensor, stdev=Tensor: y = y * stdev_tensor + mean_tensor
// VF 内无 if 分支，标量计算外提
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ApplyMeanStdevBothTensor(const uint32_t calCount)
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    LocalTensor<float> meanLocal = meanInQue_.DeQue<float>();
    LocalTensor<float> stdevLocal = stdevInQue_.DeQue<float>();

    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();
    __local_mem__ float* meanAddr = (__local_mem__ float*)meanLocal.GetPhyAddr();
    __local_mem__ float* stdevAddr = (__local_mem__ float*)stdevLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        if constexpr (AscendC::IsSameType<T, float>::value) {
            uint32_t loopsize = Ops::Base::GetVRegSize() / sizeof(T);
            uint16_t looptimes = Ops::Base::CeilDiv(calCount, loopsize);
            uint32_t Count = calCount;
            MicroAPI::RegTensor<float> vRegY, vRegStdev, vRegMean, vRegTmp, vRegResult;
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<T>(Count);
                MicroAPI::DataCopy(vRegY, yOutputAddr + i * loopsize);
                MicroAPI::DataCopy(vRegStdev, stdevAddr + i * loopsize);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                MicroAPI::DataCopy(vRegMean, meanAddr + i * loopsize);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy(yOutputAddr + i * loopsize, vRegResult, curMask);
            }
        } else {
            // mean/stdev 从 float32 Cast 到 T，在 T 域做计算，与 golden 逻辑一致
            // loopsize 基于 float，DataCopy 用 DIST_UNPACK_B16/DIST_PACK_B32 自动处理 bf16/fp16 拆包/打包
            uint32_t loopsize = Ops::Base::GetVRegSize() / sizeof(float);
            uint16_t looptimes = Ops::Base::CeilDiv(calCount, loopsize);
            uint32_t Count = calCount;
            MicroAPI::RegTensor<T> vRegY, vRegStdev, vRegMean, vRegTmp, vRegResult;
            MicroAPI::RegTensor<float> vRegStdevF, vRegMeanF;
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(Count);
                // 读取 bf16/fp16 y 数据，DIST_UNPACK_B16 自动 unpack 到 float32 宽度
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    vRegY, yOutputAddr + i * loopsize);
                // stdev: float32 → T
                MicroAPI::DataCopy(vRegStdevF, stdevAddr + i * loopsize);
                MicroAPI::Cast<T, float, castTraitB32ToB16>(vRegStdev, vRegStdevF, curMask);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                // mean: float32 → T
                MicroAPI::DataCopy(vRegMeanF, meanAddr + i * loopsize);
                MicroAPI::Cast<T, float, castTraitB32ToB16>(vRegMean, vRegMeanF, curMask);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                // 写回 bf16/fp16，DIST_PACK_B32 自动 pack
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(
                    yOutputAddr + i * loopsize, vRegResult, curMask);
            }
        }
    }

    meanInQue_.FreeTensor(meanLocal);
    stdevInQue_.FreeTensor(stdevLocal);
    outQue_.EnQue(yOutput);
}

// ======================== ApplyMeanStdevMeanScalar ========================
// mean=Scalar, stdev=Tensor: y = y * stdev_tensor + mean_scalar
// VF 内无 if 分支
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ApplyMeanStdevMeanScalar(const uint32_t calCount)
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    LocalTensor<float> stdevLocal = stdevInQue_.DeQue<float>();

    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();
    __local_mem__ float* stdevAddr = (__local_mem__ float*)stdevLocal.GetPhyAddr();

    // mean 标量类型转换在 VEC_SCOPE 外完成
    T scaleMean;
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        scaleMean = Cast(meanScalar_);
    } else {
        scaleMean = static_cast<T>(meanScalar_);
    }

    uint32_t loopsize = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t looptimes = Ops::Base::CeilDiv(calCount, loopsize);
    uint32_t Count = calCount;

    __VEC_SCOPE__
    {
        if constexpr (AscendC::IsSameType<T, float>::value) {
            MicroAPI::RegTensor<float> vRegY, vRegStdev, vRegTmp, vRegResult, vRegMean;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(vRegMean, scaleMean, maskAll);
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(Count);
                MicroAPI::DataCopy(vRegY, yOutputAddr + i * loopsize);
                MicroAPI::DataCopy(vRegStdev, stdevAddr + i * loopsize);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy(yOutputAddr + i * loopsize, vRegResult, curMask);
            }
        } else {
            // stdev Tensor: float32 Cast 到 T（参考 BothTensor）
            // mean Scalar: Duplicate 填充寄存器（参考 BothScalar）
            MicroAPI::RegTensor<T> vRegY, vRegStdev, vRegTmp, vRegResult, vRegMean;
            MicroAPI::RegTensor<float> vRegStdevF;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(vRegMean, scaleMean, maskAll);
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(Count);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    vRegY, yOutputAddr + i * loopsize);
                // stdev: float32 → T
                MicroAPI::DataCopy(vRegStdevF, stdevAddr + i * loopsize);
                MicroAPI::Cast<T, float, castTraitB32ToB16>(vRegStdev, vRegStdevF, curMask);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(
                    yOutputAddr + i * loopsize, vRegResult, curMask);
            }
        }
    }

    stdevInQue_.FreeTensor(stdevLocal);
    outQue_.EnQue(yOutput);
}

// ======================== ApplyMeanStdevStdevScalar ========================
// mean=Tensor, stdev=Scalar: y = y * stdev_scalar + mean_tensor
// VF 内无 if 分支
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ApplyMeanStdevStdevScalar(const uint32_t calCount)
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    LocalTensor<float> meanLocal = meanInQue_.DeQue<float>();

    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();
    __local_mem__ float* meanAddr = (__local_mem__ float*)meanLocal.GetPhyAddr();

    // stdev 标量类型转换在 VEC_SCOPE 外完成
    T scaleStdev;
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        scaleStdev = Cast(stdevScalar_);
    } else {
        scaleStdev = static_cast<T>(stdevScalar_);
    }

    uint32_t loopsize = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t looptimes = Ops::Base::CeilDiv(calCount, loopsize);
    uint32_t Count = calCount;

    __VEC_SCOPE__
    {
        if constexpr (AscendC::IsSameType<T, float>::value) {
            MicroAPI::RegTensor<float> vRegY, vRegMean, vRegTmp, vRegResult, vRegStdev;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(vRegStdev, scaleStdev, maskAll);
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(Count);
                MicroAPI::DataCopy(vRegY, yOutputAddr + i * loopsize);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                MicroAPI::DataCopy(vRegMean, meanAddr + i * loopsize);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy(yOutputAddr + i * loopsize, vRegResult, curMask);
            }
        } else {
            // stdev Scalar: Duplicate 填充寄存器（参考 BothScalar）
            // mean Tensor: float32 Cast 到 T（参考 BothTensor）
            MicroAPI::RegTensor<T> vRegY, vRegMean, vRegTmp, vRegResult, vRegStdev;
            MicroAPI::RegTensor<float> vRegMeanF;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(vRegStdev, scaleStdev, maskAll);
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(Count);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    vRegY, yOutputAddr + i * loopsize);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                // mean: float32 → T
                MicroAPI::DataCopy(vRegMeanF, meanAddr + i * loopsize);
                MicroAPI::Cast<T, float, castTraitB32ToB16>(vRegMean, vRegMeanF, curMask);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(
                    yOutputAddr + i * loopsize, vRegResult, curMask);
            }
        }
    }

    meanInQue_.FreeTensor(meanLocal);
    outQue_.EnQue(yOutput);
}

// ======================== ApplyMeanStdevBothScalar ========================
// mean=Scalar, stdev=Scalar: y = y * stdev_scalar + mean_scalar
// VF 内无 if 分支，无 GM 搬运
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ApplyMeanStdevBothScalar(const uint32_t calCount)
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();

    // 标量值已在 Init 中缓存到 meanScalar_ / stdevScalar_
    // 类型转换在 VEC_SCOPE 外完成，减少 VF 内分支
    T scaleStdev;
    T scaleMean;
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        scaleStdev = Cast(stdevScalar_);
        scaleMean = Cast(meanScalar_);
    } else {
        scaleStdev = static_cast<T>(stdevScalar_);
        scaleMean = static_cast<T>(meanScalar_);
    }

    uint32_t loopsize = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t looptimes = Ops::Base::CeilDiv(calCount, loopsize);
    uint32_t Count = calCount;

    __VEC_SCOPE__
    {
        if constexpr (AscendC::IsSameType<T, float>::value) {
            MicroAPI::RegTensor<float> vReg0, vReg1, vReg2, vReg3, vRegMean;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(vReg1, scaleStdev, maskAll);
            MicroAPI::Duplicate(vRegMean, scaleMean, maskAll);
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(Count);
                MicroAPI::DataCopy(vReg0, yOutputAddr + i * loopsize);
                MicroAPI::Mul(vReg2, vReg0, vReg1, curMask);
                MicroAPI::Add(vReg3, vReg2, vRegMean, curMask);
                MicroAPI::DataCopy(yOutputAddr + i * loopsize, vReg3, curMask);
            }
        } else {
            // bf16/fp16: 用 DIST_UNPACK_B16/DIST_PACK_B32 处理数据搬运
            MicroAPI::RegTensor<T> vReg0, vReg1, vReg2, vReg3, vRegMean;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(vReg1, scaleStdev, maskAll);
            MicroAPI::Duplicate(vRegMean, scaleMean, maskAll);
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(Count);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    vReg0, yOutputAddr + i * loopsize);
                MicroAPI::Mul(vReg2, vReg0, vReg1, curMask);
                MicroAPI::Add(vReg3, vReg2, vRegMean, curMask);
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(
                    yOutputAddr + i * loopsize, vReg3, curMask);
            }
        }
    }

    outQue_.EnQue(yOutput);
}

// ======================== ROUND_UP32 ========================
template <typename T>
__aicore__ inline uint32_t StatelessRandomNormalV3<T>::ROUND_UP32(const uint32_t x) const
{
    return (x + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
}

} // namespace StatelessRandomNormalV3Simd

#endif // STATELESS_RANDOM_NORMAL_V3_H