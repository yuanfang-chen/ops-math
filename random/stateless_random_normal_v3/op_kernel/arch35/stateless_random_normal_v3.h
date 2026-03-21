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
static constexpr uint16_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();

template <typename T>
class StatelessRandomNormalV3 {
public:
    __aicore__ inline StatelessRandomNormalV3() {};
    __aicore__ inline void Init(GM_ADDR y, GM_ADDR mean, GM_ADDR stdev,
                                const RandomUnifiedTilingDataStruct* __restrict tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    // CopyIn: 将 mean/stdev Tensor 数据从 GM 搬运到 UB（搬运与计算分离）
    __aicore__ inline void CopyInMeanStdev(const uint32_t calCount);
    __aicore__ static inline T ScalarCastToT(float val);
    // 四种 ApplyMeanStdev 变体，按 mean/stdev 的 scalar/tensor 组合分离，VF 内无 if 分支
    __aicore__ inline void ApplyMeanStdevBothTensor(const uint32_t calCount);
    __aicore__ inline void ApplyMeanStdevMeanScalar(const uint32_t calCount);
    __aicore__ inline void ApplyMeanStdevStdevScalar(const uint32_t calCount);
    __aicore__ inline void ApplyMeanStdevBothScalar(const uint32_t calCount);

private:
    TPipe* pipe_;

    static constexpr uint32_t MEAN_SCALAR_FLAG = 1;
    static constexpr uint32_t STDEV_SCALAR_FLAG = 2;

    const RandomUnifiedTilingDataStruct* tiling_ = nullptr;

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

    // uint32_t blockNum_ = 0;
    // uint64_t blockTilingSize_ = 0;
    // uint64_t tailBlockTilingSize_ = 0;
    uint32_t ubTilingSize_ = 0;
    int64_t currBlockTilingSize_ = 0;
    uint32_t currUbTilingSize_ = 0;
    uint64_t blockOffset_ = 0;
    uint64_t currOffset_ = 0;
    uint32_t ubLoopCnt_ = 0;
    uint32_t counter_[ALG_COUNTER_SIZE] = {0};


    bool meanIsTensor_ = false;
    bool stdevIsTensor_ = false;

    // 标量场景下缓存的 mean/stdev 值，Init 中一次性从 GM 读取
    float meanScalar_ = 0.0f;
    float stdevScalar_ = 0.0f;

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
    tiling_ = tilingData;
    RandomKernelBase::CopyArray<RandomKernelBase::ALG_COUNTER_SIZE>(counter_, tiling_->counter);

    auto blockIdx = GetBlockIdx();
    blockOffset_ = static_cast<int64_t>(tiling_->normalCoreProNum) * blockIdx;

    if (blockIdx == tiling_->usedCoreNum - 1) {
        currBlockTilingSize_ = tiling_->tailCoreProNum;
    } else {
        currBlockTilingSize_ = tiling_->normalCoreProNum;
    }

    ubTilingSize_ = tiling_->singleBufferSize;
    if (ubTilingSize_ > currBlockTilingSize_) {
        ubTilingSize_ = currBlockTilingSize_;
    }

    outputGm_.SetGlobalBuffer((__gm__ T*)y);
    meanGm_.SetGlobalBuffer((__gm__ float*)mean);
    stdevGm_.SetGlobalBuffer((__gm__ float*)stdev);

    uint32_t bufSize = Ops::Base::CeilAlign(
        ubTilingSize_ * static_cast<uint32_t>(sizeof(float)), static_cast<uint32_t>(BLOCK_SIZE));
    pipe_ = pipe;
    pipe_->InitBuffer(philoxQueBuf_, bufSize);
    pipe_->InitBuffer(philoxQueBufY_, bufSize);
    pipe_->InitBuffer(uniformResult_, bufSize);
    pipe_->InitBuffer(outQue_, BUFFER_NUM, bufSize);

    // Tensor 场景：为 mean/stdev 分配独立的 CopyIn buffer
    // Scalar 场景：一次性从 GM 读取标量值并缓存
    meanIsTensor_ = !(tiling_->isRandom & MEAN_SCALAR_FLAG);
    stdevIsTensor_ = !(tiling_->isRandom & STDEV_SCALAR_FLAG);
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
            philoxRes, {tiling_->key[0], tiling_->key[1]},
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

        LocalTensor<float> normalFloatResult = philoxQueBuf_.Get<float>();
        LocalTensor<T> typedOutput = outQue_.AllocTensor<T>();
        Float32Conversion(typedOutput, normalFloatResult, currUbTilingSize_);
        outQue_.EnQue(typedOutput);
        PipeBarrier<PIPE_ALL>();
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
                currOffset_);
        outQue_.FreeTensor(copyOutput);

        groupCnt = (currUbTilingSize_ + RESULT_ELEMENT_CNT - 1) / RESULT_ELEMENT_CNT;
        SkipLo(counter_, groupCnt);
    }
}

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
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ApplyMeanStdevBothTensor(const uint32_t calCount)
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    LocalTensor<float> meanLocal = meanInQue_.DeQue<float>();
    LocalTensor<float> stdevLocal = stdevInQue_.DeQue<float>();

    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();
    __local_mem__ float* meanAddr = (__local_mem__ float*)meanLocal.GetPhyAddr();
    __local_mem__ float* stdevAddr = (__local_mem__ float*)stdevLocal.GetPhyAddr();
    uint32_t loopsize = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t looptimes = Ops::Base::CeilDiv(calCount, loopsize);
    uint32_t Count = calCount;
    __VEC_SCOPE__
    {
        if constexpr (AscendC::IsSameType<T, float>::value) {
            MicroAPI::RegTensor<float> vRegY, vRegStdev, vRegMean, vRegTmp, vRegResult;
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<T>(Count);
                AscendC::MicroAPI::AddrReg aReg = AscendC::MicroAPI::CreateAddrReg<float>(i, loopsize);
                MicroAPI::DataCopy(vRegY, yOutputAddr, aReg);
                MicroAPI::DataCopy(vRegStdev, stdevAddr, aReg);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                MicroAPI::DataCopy(vRegMean, meanAddr, aReg);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy(yOutputAddr, vRegResult, aReg, curMask);
            }
        } else {
            // mean/stdev 从 float32 Cast 到 T，在 T 域做计算，与 golden 逻辑一致
            // loopsize 基于 float，DataCopy 用 DIST_UNPACK_B16/DIST_PACK_B32 自动处理 bf16/fp16 拆包/打包
            MicroAPI::RegTensor<T> vRegY, vRegStdev, vRegMean, vRegTmp, vRegResult;
            MicroAPI::RegTensor<float> vRegStdevF, vRegMeanF;
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(Count);
                // yOutputAddr 是 T*（2字节），meanAddr/stdevAddr 是 float*（4字节），偏移单位不同需要两个 AddrReg
                AscendC::MicroAPI::AddrReg aRegT = AscendC::MicroAPI::CreateAddrReg<T>(i, loopsize);
                AscendC::MicroAPI::AddrReg aRegF = AscendC::MicroAPI::CreateAddrReg<float>(i, loopsize);
                // 读取 bf16/fp16 y 数据，DIST_UNPACK_B16 自动 unpack 到 float32 宽度
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(vRegY, yOutputAddr, aRegT);
                // stdev: float32 → T
                MicroAPI::DataCopy(vRegStdevF, stdevAddr, aRegF);
                MicroAPI::Cast<T, float, castTraitB32ToB16>(vRegStdev, vRegStdevF, curMask);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                // mean: float32 → T
                MicroAPI::DataCopy(vRegMeanF, meanAddr, aRegF);
                MicroAPI::Cast<T, float, castTraitB32ToB16>(vRegMean, vRegMeanF, curMask);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                // 写回 bf16/fp16，DIST_PACK_B32 自动 pack
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(yOutputAddr, vRegResult, aRegT, curMask);
            }
        }
    }

    meanInQue_.FreeTensor(meanLocal);
    stdevInQue_.FreeTensor(stdevLocal);
    outQue_.EnQue(yOutput);
}

// ======================== ApplyMeanStdevMeanScalar ========================
// mean=Scalar, stdev=Tensor: y = y * stdev_tensor + mean_scalar
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ApplyMeanStdevMeanScalar(const uint32_t calCount)
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    LocalTensor<float> stdevLocal = stdevInQue_.DeQue<float>();

    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();
    __local_mem__ float* stdevAddr = (__local_mem__ float*)stdevLocal.GetPhyAddr();

    // mean 标量类型转换在 VEC_SCOPE 外完成
    T scaleMean = ScalarCastToT(meanScalar_);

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
                AscendC::MicroAPI::AddrReg aReg = AscendC::MicroAPI::CreateAddrReg<float>(i, loopsize);
                MicroAPI::DataCopy(vRegY, yOutputAddr, aReg);
                MicroAPI::DataCopy(vRegStdev, stdevAddr, aReg);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy(yOutputAddr, vRegResult, aReg, curMask);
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
                AscendC::MicroAPI::AddrReg aRegT = AscendC::MicroAPI::CreateAddrReg<T>(i, loopsize);
                AscendC::MicroAPI::AddrReg aRegF = AscendC::MicroAPI::CreateAddrReg<float>(i, loopsize);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(vRegY, yOutputAddr, aRegT);
                // stdev: float32 → T
                MicroAPI::DataCopy(vRegStdevF, stdevAddr, aRegF);
                MicroAPI::Cast<T, float, castTraitB32ToB16>(vRegStdev, vRegStdevF, curMask);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(yOutputAddr, vRegResult, aRegT, curMask);
            }
        }
    }

    stdevInQue_.FreeTensor(stdevLocal);
    outQue_.EnQue(yOutput);
}

// ======================== ApplyMeanStdevStdevScalar ========================
// mean=Tensor, stdev=Scalar: y = y * stdev_scalar + mean_tensor
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ApplyMeanStdevStdevScalar(const uint32_t calCount)
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    LocalTensor<float> meanLocal = meanInQue_.DeQue<float>();

    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();
    __local_mem__ float* meanAddr = (__local_mem__ float*)meanLocal.GetPhyAddr();

    // stdev 标量类型转换在 VEC_SCOPE 外完成
    T scaleStdev = ScalarCastToT(stdevScalar_);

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
                AscendC::MicroAPI::AddrReg aReg = AscendC::MicroAPI::CreateAddrReg<float>(i, loopsize);
                MicroAPI::DataCopy(vRegY, yOutputAddr, aReg);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                MicroAPI::DataCopy(vRegMean, meanAddr, aReg);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy(yOutputAddr, vRegResult, aReg, curMask);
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
                AscendC::MicroAPI::AddrReg aRegT = AscendC::MicroAPI::CreateAddrReg<T>(i, loopsize);
                AscendC::MicroAPI::AddrReg aRegF = AscendC::MicroAPI::CreateAddrReg<float>(i, loopsize);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(vRegY, yOutputAddr, aRegT);
                MicroAPI::Mul(vRegTmp, vRegY, vRegStdev, curMask);
                // mean: float32 → T
                MicroAPI::DataCopy(vRegMeanF, meanAddr, aRegF);
                MicroAPI::Cast<T, float, castTraitB32ToB16>(vRegMean, vRegMeanF, curMask);
                MicroAPI::Add(vRegResult, vRegTmp, vRegMean, curMask);
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(yOutputAddr, vRegResult, aRegT, curMask);
            }
        }
    }

    meanInQue_.FreeTensor(meanLocal);
    outQue_.EnQue(yOutput);
}

// ======================== ApplyMeanStdevBothScalar ========================
// mean=Scalar, stdev=Scalar: y = y * stdev_scalar + mean_scalar
template <typename T>
__aicore__ inline void StatelessRandomNormalV3<T>::ApplyMeanStdevBothScalar(const uint32_t calCount)
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();

    // 标量值已在 Init 中缓存到 meanScalar_ / stdevScalar_
    // 类型转换在 VEC_SCOPE 外完成，减少 VF 内分支
    T scaleStdev = ScalarCastToT(stdevScalar_);
    T scaleMean = ScalarCastToT(meanScalar_);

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
                AscendC::MicroAPI::AddrReg aReg = AscendC::MicroAPI::CreateAddrReg<float>(i, loopsize);
                MicroAPI::DataCopy(vReg0, yOutputAddr, aReg);
                MicroAPI::Mul(vReg2, vReg0, vReg1, curMask);
                MicroAPI::Add(vReg3, vReg2, vRegMean, curMask);
                MicroAPI::DataCopy(yOutputAddr, vReg3, aReg, curMask);
            }
        } else {
            // bf16/fp16: 用 DIST_UNPACK_B16/DIST_PACK_B32 处理数据搬运
            MicroAPI::RegTensor<T> vReg0, vReg1, vReg2, vReg3, vRegMean;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(vReg1, scaleStdev, maskAll);
            MicroAPI::Duplicate(vRegMean, scaleMean, maskAll);
            for (uint16_t i = 0; i < looptimes; i++) {
                MicroAPI::MaskReg curMask = MicroAPI::UpdateMask<float>(Count);
                AscendC::MicroAPI::AddrReg aRegT = AscendC::MicroAPI::CreateAddrReg<T>(i, loopsize);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(vReg0, yOutputAddr, aRegT);
                MicroAPI::Mul(vReg2, vReg0, vReg1, curMask);
                MicroAPI::Add(vReg3, vReg2, vRegMean, curMask);
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(yOutputAddr, vReg3, aRegT, curMask);
            }
        }
    }

    outQue_.EnQue(yOutput);
}

template <typename T>
__aicore__ inline T StatelessRandomNormalV3<T>::ScalarCastToT(float val)
{
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        return Cast(val);
    } else {
        return static_cast<T>(val);
    }
}
} // namespace StatelessRandomNormalV3Simd

#endif // STATELESS_RANDOM_NORMAL_V3_H