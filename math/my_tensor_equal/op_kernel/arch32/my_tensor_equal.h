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
 *         Phase 2: 支持 half, float, int8_t, int16_t, int32_t 类型（共5种）
 *         
 *         实现方案：
 *         - half, float: Sub+Abs+ReduceMax（浮点运算）
 *         - int8_t, int16_t, int32_t: Cast到half + Sub+Abs+ReduceMax
 *         
 *         精度说明：
 *         - 整型转换为half（FP16）可能有精度损失
 *         - half只能精确表示±2048范围内的整数
 *         - 对于大整数（>2048），可能存在精度问题
 *         - 如需完全精确的整型比较，建议使用arch35架构（MicroAPI）
 *         
 *         不支持: uint8_t, uint16_t, uint32_t, uint64_t, int64_t, bfloat16_t, bool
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
    using ComputeType = T;
    static constexpr bool needCast = false;
};

template <>
struct ComputeTypeTraits<int8_t> {
    using ComputeType = half;
    static constexpr bool needCast = true;
};

template <>
struct ComputeTypeTraits<int16_t> {
    using ComputeType = half;
    static constexpr bool needCast = true;
};

template <>
struct ComputeTypeTraits<int32_t> {
    using ComputeType = half;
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
        pipe_.InitBuffer(castBufX_, computeBufferSize_);
        pipe_.InitBuffer(castBufY_, computeBufferSize_);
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
    LocalTensor<ComputeT> xComputeLocal;
    LocalTensor<ComputeT> yComputeLocal;
    
    if constexpr (NEED_CAST) {
        LocalTensor<ComputeT> castXLocal = castBufX_.Get<ComputeT>();
        LocalTensor<ComputeT> castYLocal = castBufY_.Get<ComputeT>();
        Cast(castXLocal, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(dataLen));
        Cast(castYLocal, yLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(dataLen));
        xComputeLocal = castXLocal;
        yComputeLocal = castYLocal;
    } else {
        xComputeLocal = xLocal.template ReinterpretCast<ComputeT>();
        yComputeLocal = yLocal.template ReinterpretCast<ComputeT>();
    }
    
    LocalTensor<ComputeT> diffLocal = diffBuf_.Get<ComputeT>();
    LocalTensor<ComputeT> absLocal = reduceBuf_.Get<ComputeT>();
    LocalTensor<ComputeT> maxBuf = workspaceBuf_.Get<ComputeT>();
    
    Sub(diffLocal, xComputeLocal, yComputeLocal, static_cast<uint32_t>(dataLen));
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

    for (int64_t idx = 0; idx < loopSize_ - 1; idx++) {
        offset = idx * tilingData_.ubFactor;
        CopyIn(offset, tilingData_.ubFactor);
        Compute(tilingData_.ubFactor);
    }
    
    offset = (loopSize_ - 1) * tilingData_.ubFactor;
    CopyIn(offset, tailFactor_);
    Compute(tailFactor_);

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
