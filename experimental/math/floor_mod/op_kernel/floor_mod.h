/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file floor_mod.h
 * \brief FloorMod operator implementation
 */

#ifndef FLOOR_MOD_H
#define FLOOR_MOD_H

#include "kernel_operator.h"
#include "floor_mod_tiling_data.h"
#include "floor_mod_tiling_key.h"
#include <limits>

namespace FloorModNs {
using namespace AscendC;

template <typename T>
class FloorMod {
public:
    __aicore__ inline FloorMod(){};
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, const FloorModTilingData* tilingData);
    __aicore__ inline void Process();

    uint8_t bufferNum = 2;
    constexpr static uint8_t DATA_BLOCK = 64;

private:
    __aicore__ inline void CopyIn(uint64_t offset, int32_t calCount);
    __aicore__ inline void CopyOut(uint64_t offset, int32_t calCount);
    __aicore__ inline void ParseTilingData(const FloorModTilingData* tilingData);
    __aicore__ inline void Compute(int32_t computeCount);

    template <typename T1, typename T2>
    __aicore__ inline T1 CeilAlign(T1 a, T2 b)
    {
        return (a + b - 1) / b * b;
    };

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputx1Queue;
    TQue<QuePosition::VECIN, 2> inputx2Queue;
    TQue<QuePosition::VECOUT, 2> outputQueue;

    TQue<TPosition::VECCALC, 1> tmpQue;

    // Computational Buffers
    TBuf<TPosition::VECCALC> ResQuotTensorBuff;
    TBuf<TPosition::VECCALC> ResRemTensorBuff;
    TBuf<TPosition::VECCALC> ResultTensorBuff;
    
    // Auxiliary Buffers (Constants & Temps)
    TBuf<TPosition::VECCALC> OneTensorBuff;
    TBuf<TPosition::VECCALC> ZeroTensorBuff;
    TBuf<TPosition::VECCALC> InfTensorBuff;
    TBuf<TPosition::VECCALC> NanTensorBuff;
    TBuf<TPosition::VECCALC> MaskTensorBuff;
    TBuf<TPosition::VECCALC> EpsilonTensorBuff;

    // Type Conversion Buffers
    TBuf<TPosition::VECCALC> x1TensorFP32Buff;
    TBuf<TPosition::VECCALC> x2TensorFP32Buff;

    // Int32 High Precision Buffers
    TBuf<TPosition::VECCALC> FP32MaxValidBuff;
    TBuf<TPosition::VECCALC> INT32MaxValidBuff;
    TBuf<TPosition::VECCALC> SplitQuotInt32Buff; 
    TBuf<TPosition::VECCALC> SplitRemInt32Buff; 
    
    // Local Tensors (Members to hold handles across functions)
    LocalTensor<float> ResQuotTensor;
    LocalTensor<float> ResRemTensor;
    LocalTensor<float> ResultTensor;
    LocalTensor<float> OneTensor;
    LocalTensor<float> ZeroTensor;
    LocalTensor<float> InfTensor;
    LocalTensor<float> NanTensor;
    LocalTensor<uint8_t> MaskTensor;
    LocalTensor<float> EpsilonTensor;

    LocalTensor<float> x1TensorFP32Tensor;
    LocalTensor<float> x2TensorFP32Tensor;

    // Int32 Specific Tensors
    LocalTensor<float> FP32MaxValidTensor;
    LocalTensor<int32_t> INT32MaxValidTensor;
    LocalTensor<int32_t> SplitQuotInt32Tensor;
    LocalTensor<int32_t> SplitRemInt32Tensor;

    GlobalTensor<T> inputx1GM;
    GlobalTensor<T> inputx2GM;
    GlobalTensor<T> outputGM;

    // Tiling Parameters
    uint32_t coreNum = 0;
    uint64_t tailCoreNum = 0;
    uint64_t perCoreDataCount = 0;
    uint64_t blockOffset = 0;
    uint32_t blockIdx = 0;
    uint32_t maxDataCount = 0;
    uint32_t actualMaxDataCount = 0;
    uint32_t usableUbSize = 0;

    // Constants
    int32_t ShiftParam = 24;
    float infValue = std::numeric_limits<float>::infinity();
    float nanValue = std::numeric_limits<float>::quiet_NaN();
    float One = float(1);
    float Zero = float(0);
    float Epsilon = 1e-20f;
    float FP32MaxValid = 16777216.0f; // 2^24
    int32_t INT32MaxValid = 16777216; // 2^24
};

template <typename T>
__aicore__ inline void FloorMod<T>::Init(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, const FloorModTilingData* tilingData)
{
    inputx1GM.SetGlobalBuffer((__gm__ T*)x1);
    inputx2GM.SetGlobalBuffer((__gm__ T*)x2);
    outputGM.SetGlobalBuffer((__gm__ T*)y);

    ParseTilingData(tilingData);

    // -------------------------------------------------------------
    // Configure Data Tiling Strategy
    // -------------------------------------------------------------
    uint32_t targetMaxData = 2048;

    if (perCoreDataCount < targetMaxData) {
        maxDataCount = perCoreDataCount;
        bufferNum = 1; 
    } else {
        maxDataCount = targetMaxData;
        bufferNum = 2;
    }

    // Align to DATA_BLOCK
    if (maxDataCount < DATA_BLOCK) maxDataCount = DATA_BLOCK; 
    maxDataCount = (maxDataCount + DATA_BLOCK - 1 ) / DATA_BLOCK * DATA_BLOCK;
    actualMaxDataCount = maxDataCount;
    
    // -------------------------------------------------------------
    // Initialize Buffers
    // -------------------------------------------------------------
    pipe.InitBuffer(inputx1Queue, bufferNum, actualMaxDataCount * sizeof(T));
    pipe.InitBuffer(inputx2Queue, bufferNum, actualMaxDataCount * sizeof(T));
    pipe.InitBuffer(outputQueue, bufferNum, actualMaxDataCount * sizeof(T));
    pipe.InitBuffer(tmpQue, 1, maxDataCount * sizeof(uint8_t));

    // 2. 非 Int32 类型 (Float16, Bfloat16, Float32)
    if constexpr (!std::is_same_v<T, int>) {
        pipe.InitBuffer(ResQuotTensorBuff, maxDataCount * sizeof(float));
        pipe.InitBuffer(ResRemTensorBuff, maxDataCount * sizeof(float));
        pipe.InitBuffer(OneTensorBuff, maxDataCount * sizeof(float));
        pipe.InitBuffer(ZeroTensorBuff, maxDataCount * sizeof(float));
        pipe.InitBuffer(InfTensorBuff, maxDataCount * sizeof(float));
        pipe.InitBuffer(NanTensorBuff, maxDataCount * sizeof(float));
        pipe.InitBuffer(MaskTensorBuff, maxDataCount * sizeof(uint8_t));
        
        if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
            pipe.InitBuffer(x1TensorFP32Buff, maxDataCount * sizeof(float));
            pipe.InitBuffer(x2TensorFP32Buff, maxDataCount * sizeof(float));
        }
    }

    // 3. Int32 类型专属优化
    if constexpr (std::is_same_v<T, int>) {
        pipe.InitBuffer(x1TensorFP32Buff, maxDataCount * sizeof(float));
        pipe.InitBuffer(x2TensorFP32Buff, maxDataCount * sizeof(float));
        
        // 核心中间 Buffer
        pipe.InitBuffer(ResQuotTensorBuff, maxDataCount * sizeof(float));
        pipe.InitBuffer(ResRemTensorBuff, maxDataCount * sizeof(float)); // 高精度下用于存 q2_float

        #if defined(HIGH_PRECISION) && HIGH_PRECISION == 1
            // [高精度模式] 申请独立 Buffer 以支持常量 Process 级初始化 (Scalar 优化)
            pipe.InitBuffer(FP32MaxValidBuff, maxDataCount * sizeof(float));
            pipe.InitBuffer(INT32MaxValidBuff, maxDataCount * sizeof(int32_t));
            pipe.InitBuffer(SplitQuotInt32Buff, maxDataCount * sizeof(int32_t));
            pipe.InitBuffer(SplitRemInt32Buff, maxDataCount * sizeof(int32_t));
            
            pipe.InitBuffer(EpsilonTensorBuff, maxDataCount * sizeof(float));
            pipe.InitBuffer(ZeroTensorBuff, maxDataCount * sizeof(float)); 
            pipe.InitBuffer(MaskTensorBuff, maxDataCount * sizeof(uint8_t));
        #endif
    }
}

template <typename T>
__aicore__ inline void FloorMod<T>::ParseTilingData(const FloorModTilingData* tilingData)
{
    blockIdx = GetBlockIdx();
    coreNum = tilingData->needCoreNum;
    usableUbSize = tilingData->usableUbSize;
    perCoreDataCount = tilingData->perCoreDataCount;
    tailCoreNum = tilingData->tailDataCoreNum;

    if (tailCoreNum == 0) {
        blockOffset = perCoreDataCount * blockIdx;
    } else {
        if ((blockIdx + 1) <= tailCoreNum) {
            perCoreDataCount += DATA_BLOCK;
            blockOffset = perCoreDataCount * blockIdx;
        } else {
            blockOffset = ((perCoreDataCount + DATA_BLOCK) * tailCoreNum) + (perCoreDataCount * (blockIdx - tailCoreNum));
        }
    }

    if (blockIdx == coreNum - 1) {
        perCoreDataCount = tilingData->lastCoreDataCount;
    }
}

template <typename T>
__aicore__ inline void FloorMod<T>::Process()
{
    uint32_t loopCount = perCoreDataCount / maxDataCount;
    uint32_t tailDataCount = perCoreDataCount % maxDataCount;
    uint64_t actualInOffset = blockOffset;
    uint64_t actualOutOffset = blockOffset;

    // Int32 高精度模式常量
    if constexpr (std::is_same_v<T, int>) {
        #if defined(HIGH_PRECISION) && HIGH_PRECISION == 1
            FP32MaxValidTensor = FP32MaxValidBuff.Get<float>();
            Duplicate(FP32MaxValidTensor, FP32MaxValid, maxDataCount);
            
            INT32MaxValidTensor = INT32MaxValidBuff.Get<int32_t>();
            Duplicate(INT32MaxValidTensor, INT32MaxValid, maxDataCount);
            
            ZeroTensor = ZeroTensorBuff.Get<float>();
            Duplicate(ZeroTensor, Zero, maxDataCount);

            EpsilonTensor = EpsilonTensorBuff.Get<float>();
            Duplicate(EpsilonTensor, Epsilon, maxDataCount);
        #endif
    }
    // 浮点模式常量
    else {
        OneTensor = OneTensorBuff.Get<float>();
        ZeroTensor = ZeroTensorBuff.Get<float>();
        InfTensor = InfTensorBuff.Get<float>();
        NanTensor = NanTensorBuff.Get<float>();
        
        Duplicate(OneTensor, One, maxDataCount);
        Duplicate(ZeroTensor, Zero, maxDataCount);
        Duplicate(InfTensor, infValue, maxDataCount);
        Duplicate(NanTensor, nanValue, maxDataCount);
    }

    // Process full blocks
    for (uint32_t i = 0; i < loopCount; i++) {
        CopyIn(actualInOffset, maxDataCount);
        Compute(maxDataCount);
        CopyOut(actualOutOffset, maxDataCount);
        actualInOffset += maxDataCount;
        actualOutOffset += maxDataCount;
    }

    // Process tail block
    if (tailDataCount > 0) {
        CopyIn(actualInOffset, tailDataCount);
        Compute(tailDataCount); 
        CopyOut(actualOutOffset, tailDataCount);
    }
}

template <typename T>
__aicore__ inline void FloorMod<T>::CopyIn(const uint64_t offset, const int32_t calCount)
{
    LocalTensor<T> datax1Local = inputx1Queue.AllocTensor<T>();
    LocalTensor<T> datax2Local = inputx2Queue.AllocTensor<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = calCount * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(datax1Local, inputx1GM[offset], copyParams, {false, 0, 0, 0});
    DataCopyPad(datax2Local, inputx2GM[offset], copyParams, {false, 0, 0, 0});

    inputx1Queue.EnQue(datax1Local);
    inputx2Queue.EnQue(datax2Local);
}

template <typename T>
__aicore__ inline void FloorMod<T>::CopyOut(const uint64_t offset, const int32_t calCount)
{
    LocalTensor<T> dstLocal = outputQueue.DeQue<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = calCount * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(outputGM[offset], dstLocal, copyParams);

    outputQueue.FreeTensor(dstLocal);
}

template <typename T>
__aicore__ inline void FloorMod<T>::Compute(const int32_t calCount)
{
    LocalTensor<T> x1Tensor = inputx1Queue.DeQue<T>();
    LocalTensor<T> x2Tensor = inputx2Queue.DeQue<T>();
    LocalTensor<T> dstTensor = outputQueue.AllocTensor<T>();
    LocalTensor<uint8_t> sharedTmpBuffer = tmpQue.AllocTensor<uint8_t>();

    int32_t alignedCalCount = (calCount + DATA_BLOCK - 1) / DATA_BLOCK * DATA_BLOCK;

    // =============================================================
    // 分支 1: Int32 专属实现
    // =============================================================
    if constexpr (std::is_same_v<T, int>) {
        
        #if defined(HIGH_PERFORMANCE) && HIGH_PERFORMANCE == 1
        // [高性能模式] (无变化，最简路径)
        x1TensorFP32Tensor = x1TensorFP32Buff.Get<float>();
        x2TensorFP32Tensor = x2TensorFP32Buff.Get<float>();
        ResQuotTensor = ResQuotTensorBuff.Get<float>();
        ResRemTensor = ResRemTensorBuff.Get<float>(); 

        Cast(x1TensorFP32Tensor, x1Tensor, AscendC::RoundMode::CAST_NONE, calCount);
        Cast(x2TensorFP32Tensor, x2Tensor, AscendC::RoundMode::CAST_NONE, calCount);
        
        Div(ResRemTensor, x1TensorFP32Tensor, x2TensorFP32Tensor, calCount);
        Floor(ResQuotTensor, ResRemTensor, sharedTmpBuffer, calCount);
        Mul(ResQuotTensor, ResQuotTensor, x2TensorFP32Tensor, calCount);
        Sub(ResRemTensor, x1TensorFP32Tensor, ResQuotTensor, calCount);
        
        Cast(dstTensor, ResRemTensor, AscendC::RoundMode::CAST_RINT, calCount);
        
        #else 
        // [高精度模式] 
        
        FP32MaxValidTensor = FP32MaxValidBuff.Get<float>();
        INT32MaxValidTensor = INT32MaxValidBuff.Get<int32_t>();
        EpsilonTensor = EpsilonTensorBuff.Get<float>();
        
        // 计算辅助 Buffer
        x2TensorFP32Tensor = x2TensorFP32Buff.Get<float>();
        SplitRemInt32Tensor = SplitRemInt32Buff.Get<int32_t>();
        SplitQuotInt32Tensor = SplitQuotInt32Buff.Get<int32_t>();
        
        LocalTensor<float> q1FloatTensor = ResQuotTensorBuff.Get<float>();
        LocalTensor<float> q2FloatTensor = ResRemTensorBuff.Get<float>();
        LocalTensor<int32_t> q2IntTensor = dstTensor; 
        
        Cast(x2TensorFP32Tensor, x2Tensor, AscendC::RoundMode::CAST_NONE, calCount);
        Add(x2TensorFP32Tensor, x2TensorFP32Tensor, EpsilonTensor, calCount);
        Div(q2FloatTensor, FP32MaxValidTensor, x2TensorFP32Tensor, calCount); 
        ShiftRight(SplitQuotInt32Tensor, x1Tensor, 24, calCount); 
        ShiftLeft(SplitRemInt32Tensor, SplitQuotInt32Tensor, 24, calCount);
        Sub(SplitRemInt32Tensor, x1Tensor, SplitRemInt32Tensor, calCount);
        Floor(q2FloatTensor, q2FloatTensor, sharedTmpBuffer, calCount);
        Cast(q2IntTensor, q2FloatTensor, AscendC::RoundMode::CAST_RINT, calCount);
        Mul(q2IntTensor, q2IntTensor, x2Tensor, calCount);
        Sub(q2IntTensor, INT32MaxValidTensor, q2IntTensor, calCount); 
        Mul(SplitQuotInt32Tensor, SplitQuotInt32Tensor, q2IntTensor, calCount);
        Add(SplitQuotInt32Tensor, SplitQuotInt32Tensor, SplitRemInt32Tensor, calCount);
        Cast(q1FloatTensor, SplitQuotInt32Tensor, AscendC::RoundMode::CAST_NONE, calCount);
        Div(q1FloatTensor, q1FloatTensor, x2TensorFP32Tensor, calCount);
        Floor(q1FloatTensor, q1FloatTensor, sharedTmpBuffer, calCount);
        Cast(SplitRemInt32Tensor, q1FloatTensor, AscendC::RoundMode::CAST_RINT, calCount);
        Mul(SplitRemInt32Tensor, SplitRemInt32Tensor, x2Tensor, calCount);
        Sub(dstTensor, SplitQuotInt32Tensor, SplitRemInt32Tensor, calCount);
        #endif
    }
    // =============================================================
    // 分支 2: 浮点类型 (Half, Bfloat16, Float32)
    // =============================================================
    else {
        ResQuotTensor = ResQuotTensorBuff.Get<float>();
        ResRemTensor = ResRemTensorBuff.Get<float>();
        
        OneTensor = OneTensorBuff.Get<float>();
        ZeroTensor = ZeroTensorBuff.Get<float>();
        InfTensor = InfTensorBuff.Get<float>();
        NanTensor = NanTensorBuff.Get<float>();
        MaskTensor = MaskTensorBuff.Get<uint8_t>();

        // ---------------------------------------------------------
        // FP16 (Half) Implementation
        // ---------------------------------------------------------
        if constexpr (std::is_same_v<T, half>) {
            x1TensorFP32Tensor = x1TensorFP32Buff.Get<float>();
            x2TensorFP32Tensor = x2TensorFP32Buff.Get<float>();

            Cast(x1TensorFP32Tensor, x1Tensor, AscendC::RoundMode::CAST_NONE, calCount);
            Cast(x2TensorFP32Tensor, x2Tensor, AscendC::RoundMode::CAST_NONE, calCount);

            Div(ResRemTensor, x1TensorFP32Tensor, x2TensorFP32Tensor, calCount);
            Floor(ResQuotTensor, ResRemTensor, sharedTmpBuffer, calCount);
            Mul(ResQuotTensor, ResQuotTensor, x2TensorFP32Tensor, calCount);
            Sub(ResRemTensor, x1TensorFP32Tensor, ResQuotTensor, calCount);

            Abs(ResQuotTensor, x2TensorFP32Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, alignedCalCount);
            Select(ResRemTensor, MaskTensor, x1TensorFP32Tensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedCalCount);

            Abs(ResQuotTensor, x1TensorFP32Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, alignedCalCount);
            Select(ResRemTensor, MaskTensor, NanTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedCalCount);

            Mul(OneTensor, ResRemTensor, x2TensorFP32Tensor, calCount); // 计算用 calCount
            Compare(MaskTensor, OneTensor, ZeroTensor, AscendC::CMPMODE::LT, alignedCalCount); // 比较用 aligned
            Add(OneTensor, ResRemTensor, x2TensorFP32Tensor, calCount);
            Select(ResRemTensor, MaskTensor, OneTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedCalCount);

            Cast(dstTensor, ResRemTensor, AscendC::RoundMode::CAST_NONE, calCount);
        }
        // ---------------------------------------------------------
        // Bfloat16 Implementation
        // ---------------------------------------------------------
        else if constexpr (std::is_same_v<T, bfloat16_t>) {
            x1TensorFP32Tensor = x1TensorFP32Buff.Get<float>();
            x2TensorFP32Tensor = x2TensorFP32Buff.Get<float>();

            Cast(x1TensorFP32Tensor, x1Tensor, AscendC::RoundMode::CAST_NONE, calCount);
            Cast(x2TensorFP32Tensor, x2Tensor, AscendC::RoundMode::CAST_NONE, calCount);

            Div(ResRemTensor, x1TensorFP32Tensor, x2TensorFP32Tensor, calCount);
            Floor(ResQuotTensor, ResRemTensor, sharedTmpBuffer, calCount);
            Mul(ResQuotTensor, ResQuotTensor, x2TensorFP32Tensor, calCount);
            Sub(ResRemTensor, x1TensorFP32Tensor, ResQuotTensor, calCount);

            Abs(ResQuotTensor, x2TensorFP32Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, alignedCalCount);
            Select(ResRemTensor, MaskTensor, x1TensorFP32Tensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedCalCount);

            Abs(ResQuotTensor, x1TensorFP32Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, alignedCalCount);
            Select(ResRemTensor, MaskTensor, NanTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedCalCount);

            Mul(OneTensor, ResRemTensor, x2TensorFP32Tensor, calCount);
            Compare(MaskTensor, OneTensor, ZeroTensor, AscendC::CMPMODE::LT, alignedCalCount);
            Add(OneTensor, ResRemTensor, x2TensorFP32Tensor, calCount);
            Select(ResRemTensor, MaskTensor, OneTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedCalCount);

            Cast(dstTensor, ResRemTensor, AscendC::RoundMode::CAST_RINT, calCount);
        }
        // ---------------------------------------------------------
        // Float32 Implementation
        // ---------------------------------------------------------
        else {
            Div(ResRemTensor, x1Tensor, x2Tensor, calCount);
            Floor(ResQuotTensor, ResRemTensor, sharedTmpBuffer, calCount);
            Mul(ResQuotTensor, ResQuotTensor, x2Tensor, calCount);
            Sub(ResRemTensor, x1Tensor, ResQuotTensor, calCount);

            Abs(ResQuotTensor, x2Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, alignedCalCount);
            Select(ResRemTensor, MaskTensor, x1Tensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedCalCount);

            Abs(ResQuotTensor, x1Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, alignedCalCount);
            Select(ResRemTensor, MaskTensor, NanTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedCalCount);

            Mul(ResQuotTensor, ResRemTensor, x2Tensor, calCount); 
            
            Compare(MaskTensor, ResQuotTensor, ZeroTensor, AscendC::CMPMODE::LT, alignedCalCount); // Check < 0

            Add(OneTensor, ResRemTensor, x2Tensor, calCount);
            Select(dstTensor, MaskTensor, OneTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedCalCount);
        }
    }

    inputx1Queue.FreeTensor(x1Tensor);
    inputx2Queue.FreeTensor(x2Tensor);
    outputQueue.EnQue(dstTensor);
    tmpQue.FreeTensor(sharedTmpBuffer);
}

template <int D_T_X1, int D_T_X2, int D_T_Y>
__aicore__ inline void FloorModKernelImpl(
    __gm__ uint8_t* x1, __gm__ uint8_t* x2, __gm__ uint8_t* y, const FloorModNs::FloorModTilingData* tilingData)
{
    GM_ADDR userWS = nullptr;

    if constexpr (D_T_X1 == FLOOR_MOD_TPL_INT32 && D_T_X2 == FLOOR_MOD_TPL_INT32 && D_T_Y == FLOOR_MOD_TPL_INT32) {
        FloorModNs::FloorMod<int> op;
        op.Init(x1,x2,y, userWS, tilingData);
        op.Process();
    } else if constexpr (D_T_X1 == FLOOR_MOD_TPL_FP16 && D_T_X2 == FLOOR_MOD_TPL_FP16 && D_T_Y == FLOOR_MOD_TPL_FP16) {
        FloorModNs::FloorMod<half> op;
        op.Init(x1,x2,y, userWS, tilingData);
        op.Process();
    } else if constexpr (D_T_X1 == FLOOR_MOD_TPL_FP32 && D_T_X2 == FLOOR_MOD_TPL_FP32 && D_T_Y == FLOOR_MOD_TPL_FP32) {
        FloorModNs::FloorMod<float> op;
        op.Init(x1,x2,y, userWS, tilingData);
        op.Process();
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
    } else if constexpr (D_T_X1 == FLOOR_MOD_TPL_BF16 && D_T_X2 == FLOOR_MOD_TPL_BF16 && D_T_Y == FLOOR_MOD_TPL_BF16) {
        FloorModNs::FloorMod<bfloat16_t> op;
        op.Init(x1,x2,y, userWS, tilingData);
        op.Process();
#endif
    }
}

} // namespace FloorModNs
#endif // FLOOR_MOD_H