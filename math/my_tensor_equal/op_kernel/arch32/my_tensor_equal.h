/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, either EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_tensor_equal.h
 * \brief MyTensorEqual kernel implementation for Ascend910B (arch32)
 *         支持 half, float, int8_t, int16_t, int32_t, bfloat16_t 类型（共6种）
 *         
 *         实现方案（arch32 架构限制）：
 *         - half/float: Sub+Abs+ReduceMax（浮点运算，无精度损失）
 *         - int8_t: Cast(int8→half) + Sub(half) + Abs + ReduceMax（无精度损失）
 *         - int16_t/int32_t: Sub(int) + Cast(int→float) + Abs + ReduceMax（无精度损失）
 *         - bfloat16_t: Cast(bf16→float) + Sub(float) + Abs + ReduceMax（无精度损失）
 *         
 *         精度说明（arch32 限制）：
 *         - arch32 的 Sub/Abs/ReduceMax API 只支持 half/float 类型
 *         - int8_t: 范围-128~127，half可精确表示±2048，无精度损失
 *         - int16_t: 先Sub(整数精确)再Cast到float，完全无精度损失
 *         - int32_t: 先Sub(整数精确)再Cast到float，绝大部分无精度损失（差值<2^24）
 *         - bfloat16_t: 先Cast到float(float完全覆盖bf16范围)，无精度损失
 *         
 *         不支持: uint8_t, uint16_t, uint32_t, uint64_t, int64_t, bool（arch32 架构限制）
 */

#ifndef MY_TENSOR_EQUAL_H_
#define MY_TENSOR_EQUAL_H_

#include "kernel_operator.h"
#include "../my_tensor_equal_tiling_struct.h"

namespace MyTensorEqual {
using namespace AscendC;
using optiling::MyTensorEqualTilingData;

constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t EMPTY_SHAPE_TILINGKEY = 101;
constexpr int64_t DIFF_SHAPE_TILINGKEY = 111;
constexpr int64_t OUTPUT_SIZE = 256;
constexpr uint8_t NORMAL_OUTPUT = 1;
constexpr uint8_t DIFF_SHAPE_OUTPUT = 0;

template <typename T>
struct ComputeTypeTraits {
    using ComputeType = half;
    static constexpr bool needCast = true;
};

template <>
struct ComputeTypeTraits<half> {
    using ComputeType = half;
    static constexpr bool needCast = false;
};

template <>
struct ComputeTypeTraits<float> {
    using ComputeType = float;
    static constexpr bool needCast = false;
};

template <>
struct ComputeTypeTraits<int8_t> {
    using ComputeType = half;
    static constexpr bool needCast = true;
};

template <>
struct ComputeTypeTraits<int16_t> {
    using ComputeType = float;
    static constexpr bool needCast = true;
};

template <>
struct ComputeTypeTraits<int32_t> {
    using ComputeType = float;
    static constexpr bool needCast = true;
};

template <>
struct ComputeTypeTraits<bfloat16_t> {
    using ComputeType = float;
    static constexpr bool needCast = true;
};

template <typename T>
class MyTensorEqualKernel {
    using ComputeT = typename ComputeTypeTraits<T>::ComputeType;
    static constexpr bool NEED_CAST = ComputeTypeTraits<T>::needCast;
    
public:
    __aicore__ inline MyTensorEqualKernel(const MyTensorEqualTilingData& tilingData, TPipe& pipe) :
    tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR input_x, GM_ADDR input_y, GM_ADDR output_z, GM_ADDR workspace);
    __aicore__ inline void Process();
private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t dataLen);
    __aicore__ inline void Compute(int64_t dataLen);
private:
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inputXQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inputYQueue_;
    TBuf<QuePosition::VECCALC> castBufX_;
    TBuf<QuePosition::VECCALC> castBufY_;
    TBuf<QuePosition::VECCALC> diffBuf_;
    TBuf<QuePosition::VECCALC> reduceBuf_;
    TBuf<QuePosition::VECCALC> workspaceBuf_;
    TBuf<QuePosition::VECCALC> saveBuf_;

    GlobalTensor<T> inputXGm_;
    GlobalTensor<T> inputYGm_;
    GlobalTensor<uint8_t> outputZGm_;

    int64_t blockIdx_ = 0;
    int64_t blockOffset_ = 0;

    int64_t totalCoreNum_;
    int64_t ubFactor_;
    int64_t bufferSize_;
    int64_t computeBufferSize_;
    TPipe& pipe_;
    const MyTensorEqualTilingData& tilingData_;
};

template <typename T>
__aicore__ inline void MyTensorEqualKernel<T>::Init(GM_ADDR input_x, GM_ADDR input_y, GM_ADDR output_z, GM_ADDR workspace)
{
    blockIdx_ = GetBlockIdx();
    
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }

    blockOffset_ = blockIdx_ * ((tilingData_.perCoreLoopTimes - 1) * tilingData_.ubFactor + tilingData_.perCoreTailFactor);
    bufferSize_ = tilingData_.ubFactor * sizeof(T);
    computeBufferSize_ = tilingData_.ubFactor * sizeof(ComputeT);
    
    inputXGm_.SetGlobalBuffer((__gm__ T *)(input_x) + blockOffset_);
    inputYGm_.SetGlobalBuffer((__gm__ T *)(input_y) + blockOffset_);
    outputZGm_.SetGlobalBuffer((__gm__ uint8_t *)(output_z));

    if (blockIdx_ == 0) {
        uint8_t globalInitValue = tilingData_.tilingKey == DIFF_SHAPE_TILINGKEY ? DIFF_SHAPE_OUTPUT : NORMAL_OUTPUT;
        outputZGm_.SetValue(0, globalInitValue);
        auto mteWaitMTE3EventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(mteWaitMTE3EventID);
        WaitFlag<HardEvent::MTE3_MTE2>(mteWaitMTE3EventID);
    }

    pipe_.InitBuffer(inputXQueue_, DOUBLE_BUFFER, bufferSize_);
    pipe_.InitBuffer(inputYQueue_, DOUBLE_BUFFER, bufferSize_);
    
    if constexpr (NEED_CAST) {
        if constexpr (std::is_same_v<T, int8_t>) {
            pipe_.InitBuffer(castBufX_, tilingData_.ubFactor * sizeof(half));
            pipe_.InitBuffer(castBufY_, tilingData_.ubFactor * sizeof(half));
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            pipe_.InitBuffer(castBufX_, tilingData_.ubFactor * sizeof(float));
            pipe_.InitBuffer(castBufY_, tilingData_.ubFactor * sizeof(float));
        } else {
            pipe_.InitBuffer(castBufX_, tilingData_.ubFactor * sizeof(T));
            pipe_.InitBuffer(castBufY_, tilingData_.ubFactor * sizeof(T));
        }
    }
    
    pipe_.InitBuffer(diffBuf_, computeBufferSize_);
    pipe_.InitBuffer(reduceBuf_, computeBufferSize_);
    pipe_.InitBuffer(workspaceBuf_, computeBufferSize_);
    pipe_.InitBuffer(saveBuf_, OUTPUT_SIZE);
    
    SyncAll();
}

template <typename T>
__aicore__ inline void MyTensorEqualKernel<T>::CopyIn(int64_t offset, int64_t dataLen)
{
    DataCopyExtParams inParams = { 1, static_cast<uint32_t>(dataLen * sizeof(T)), 0, 0, 0 };
    DataCopyPadExtParams<T> padParams = { false, 0, 0, 0};

    LocalTensor<T> xLocal = inputXQueue_.AllocTensor<T>();
    LocalTensor<T> yLocal = inputYQueue_.AllocTensor<T>();

    DataCopyPad(xLocal, inputXGm_[offset], inParams, padParams);
    DataCopyPad(yLocal, inputYGm_[offset], inParams, padParams);

    inputXQueue_.EnQue(xLocal);
    inputYQueue_.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void MyTensorEqualKernel<T>::Compute(int64_t dataLen)
{
    LocalTensor<T> xLocal = inputXQueue_.DeQue<T>();
    LocalTensor<T> yLocal = inputYQueue_.DeQue<T>();
    
    LocalTensor<ComputeT> diffLocal = diffBuf_.Get<ComputeT>();
    LocalTensor<ComputeT> absLocal = reduceBuf_.Get<ComputeT>();
    LocalTensor<ComputeT> maxBuf = workspaceBuf_.Get<ComputeT>();
    
    if constexpr (NEED_CAST) {
        if constexpr (std::is_same_v<T, int8_t>) {
            LocalTensor<half> castXLocal = castBufX_.Get<half>();
            LocalTensor<half> castYLocal = castBufY_.Get<half>();
            Cast(castXLocal, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(dataLen));
            Cast(castYLocal, yLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(dataLen));
            Sub(diffLocal, castXLocal, castYLocal, static_cast<uint32_t>(dataLen));
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            LocalTensor<float> castXLocal = castBufX_.Get<float>();
            LocalTensor<float> castYLocal = castBufY_.Get<float>();
            Cast(castXLocal, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(dataLen));
            Cast(castYLocal, yLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(dataLen));
            Sub(diffLocal, castXLocal, castYLocal, static_cast<uint32_t>(dataLen));
        } else {
            LocalTensor<T> intDiffLocal = castBufX_.Get<T>();
            Sub(intDiffLocal, xLocal, yLocal, static_cast<uint32_t>(dataLen));
            Cast(diffLocal, intDiffLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(dataLen));
        }
    } else {
        LocalTensor<ComputeT> xComputeLocal = xLocal.template ReinterpretCast<ComputeT>();
        LocalTensor<ComputeT> yComputeLocal = yLocal.template ReinterpretCast<ComputeT>();
        Sub(diffLocal, xComputeLocal, yComputeLocal, static_cast<uint32_t>(dataLen));
    }
    
    Abs(absLocal, diffLocal, static_cast<uint32_t>(dataLen));
    
    ReduceMax<ComputeT>(maxBuf, absLocal, absLocal, static_cast<int32_t>(dataLen), false);
    
    ComputeT maxVal = maxBuf.GetValue(0);
    LocalTensor<uint32_t> saveLocal = saveBuf_.Get<uint32_t>();
    float maxValFloat = static_cast<float>(maxVal);
    uint32_t diffCount = (maxValFloat > 0e0f) ? 1 : 0;
    
    saveLocal.SetValue(0, saveLocal.GetValue(0) + diffCount);

    inputXQueue_.FreeTensor(xLocal);
    inputYQueue_.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void MyTensorEqualKernel<T>::Process()
{
    if (blockIdx_ >= tilingData_.usedCoreNum || tilingData_.tilingKey == DIFF_SHAPE_TILINGKEY || tilingData_.tilingKey == EMPTY_SHAPE_TILINGKEY) {
        return;
    }
    
    LocalTensor<uint32_t> saveLocal = saveBuf_.Get<uint32_t>();
    AscendC::Duplicate<uint32_t>(saveLocal, 0, 1);

    int64_t loopSize_ = blockIdx_ == tilingData_.usedCoreNum - 1 ? tilingData_.tailCoreLoopTimes : tilingData_.perCoreLoopTimes;
    int64_t tailFactor_ = blockIdx_ == tilingData_.usedCoreNum - 1 ? tilingData_.tailCoreTailFactor : tilingData_.perCoreTailFactor;

    int64_t offset = 0;

    // Pipeline optimization: overlap CopyIn and Compute
    // Step 1: Load first block
    if (loopSize_ > 0) {
        CopyIn(0, tilingData_.ubFactor);
    }

    // Step 2: Pipeline loop - overlap CopyIn(next) with Compute(current)
    for (int64_t idx = 0; idx < loopSize_ - 1; idx++) {
        offset = (idx + 1) * tilingData_.ubFactor;
        CopyIn(offset, tilingData_.ubFactor);  // Load next block
        Compute(tilingData_.ubFactor);          // Compute current block
    }
    
    // Step 3: Compute last block (tail)
    if (loopSize_ > 0) {
        Compute(tailFactor_);
    }

    auto sWaitVEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(sWaitVEventID);
    WaitFlag<HardEvent::V_S>(sWaitVEventID);

    uint32_t diffCount = saveLocal.GetValue(0);
    
    if (diffCount != 0 && outputZGm_.GetValue(0) == NORMAL_OUTPUT) {
        outputZGm_.SetValue(0, DIFF_SHAPE_OUTPUT);
        AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_ALL>(outputZGm_);
    }
}

}  // namespace MyTensorEqual

#endif  // MY_TENSOR_EQUAL_H_
