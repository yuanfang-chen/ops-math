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
#include "floor_mod_struct.h"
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
    // Create queues for input/output, depth is equal to buffer num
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

    // Type Conversion Buffers
    TBuf<TPosition::VECCALC> x1TensorFP32Buff;
    TBuf<TPosition::VECCALC> x2TensorFP32Buff;

    // Int32 High Precision Buffers
    TBuf<TPosition::VECCALC> FP32MaxValidBuff;
    TBuf<TPosition::VECCALC> INT32MaxValidBuff;
    TBuf<TPosition::VECCALC> SplitQuotInt32Buff; // Stores quotient (q)
    TBuf<TPosition::VECCALC> SplitRemInt32Buff;  // Stores remainder (r)
    
    // Local Tensors
    LocalTensor<float> ResQuotTensor;
    LocalTensor<float> ResRemTensor;
    LocalTensor<float> ResultTensor;
    LocalTensor<float> OneTensor;
    LocalTensor<float> ZeroTensor;
    LocalTensor<float> InfTensor;
    LocalTensor<float> NanTensor;
    LocalTensor<uint8_t> MaskTensor;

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
    
    // Hardcoded maxDataCount for performance optimization on small data
    uint32_t targetMaxData = 2048;

    // Adjust maxDataCount if total data is smaller than target
    if (perCoreDataCount < targetMaxData) {
        maxDataCount = perCoreDataCount;
        // 【关键修改】：数据量太小，没必要双缓冲，强制设为 1
        bufferNum = 1;
    } else {
        maxDataCount = targetMaxData;
        bufferNum = 2;
    }

    // Align to DATA_BLOCK (64 elements) for vector instruction requirements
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

    // 2. 非 Int32 类型 (保持原样)
    if constexpr (!std::is_same_v<T, int>) {
        // ... (原有的浮点类型 Buffer 初始化代码) ...
        pipe.InitBuffer(ResQuotTensorBuff, maxDataCount * sizeof(float));
        pipe.InitBuffer(ResRemTensorBuff, maxDataCount * sizeof(float));
        pipe.InitBuffer(ResultTensorBuff, maxDataCount * sizeof(float));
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

    // 3. Int32 类型专属优化 (极致复用)
    if constexpr (std::is_same_v<T, int>) {
        pipe.InitBuffer(x1TensorFP32Buff, maxDataCount * sizeof(float));
        pipe.InitBuffer(x2TensorFP32Buff, maxDataCount * sizeof(float));
        
        // 核心中间 Buffer
        pipe.InitBuffer(ResQuotTensorBuff, maxDataCount * sizeof(float));
        // [复用]：高性能模式存Rem，高精度模式存q2_float
        pipe.InitBuffer(ResRemTensorBuff, maxDataCount * sizeof(float));

        #if defined(HIGH_PRECISION) && HIGH_PRECISION == 1
            // 仅高精度需要的拆分 Buffer
            pipe.InitBuffer(FP32MaxValidBuff, maxDataCount * sizeof(float));  // 后期复用为 ZeroTensor
            pipe.InitBuffer(INT32MaxValidBuff, maxDataCount * sizeof(int32_t)); // 后期复用为 MaskTensor
            pipe.InitBuffer(SplitQuotInt32Buff, maxDataCount * sizeof(int32_t));
            pipe.InitBuffer(SplitRemInt32Buff, maxDataCount * sizeof(int32_t));
            
            // 【优化】：不再申请 Result, Zero, Mask，节省 UB 空间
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
        // Align compute count to DATA_BLOCK to meet vector instruction requirements
        uint32_t dataBlock = DATA_BLOCK / sizeof(T);
        uint32_t dataCount = tailDataCount;
        uint32_t alignSize = DATA_BLOCK;
        uint32_t alignedComputeCount = (tailDataCount + alignSize - 1) / alignSize * alignSize;

#if __CCE_AICORE__ == 220
        CopyIn(actualInOffset, tailDataCount);
        Compute(alignedComputeCount);
        CopyOut(actualOutOffset, tailDataCount);
#else   
        dataCount = CeilAlign(tailDataCount, dataBlock);
        CopyIn(actualInOffset, dataCount);
        Compute(dataCount);
        CopyOut(actualOutOffset, dataCount);
#endif
    }
}

template <typename T>
__aicore__ inline void FloorMod<T>::CopyIn(const uint64_t offset, const int32_t calCount)
{
    LocalTensor<T> datax1Local = inputx1Queue.AllocTensor<T>();
    LocalTensor<T> datax2Local = inputx2Queue.AllocTensor<T>();

#if __CCE_AICORE__ == 220
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = calCount * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(datax1Local, inputx1GM[offset], copyParams, {false, 0, 0, 0});
    DataCopyPad(datax2Local, inputx2GM[offset], copyParams, {false, 0, 0, 0});
#else
    DataCopy(datax1Local, inputx1GM[offset], calCount);
    DataCopy(datax2Local, inputx2GM[offset], calCount);
#endif

    inputx1Queue.EnQue(datax1Local);
    inputx2Queue.EnQue(datax2Local);
}

template <typename T>
__aicore__ inline void FloorMod<T>::CopyOut(const uint64_t offset, const int32_t calCount)
{
    LocalTensor<T> dstLocal = outputQueue.DeQue<T>();

#if __CCE_AICORE__ == 220
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = calCount * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(outputGM[offset], dstLocal, copyParams);
#else
    DataCopy(outputGM[offset], dstLocal, calCount);
#endif

    outputQueue.FreeTensor(dstLocal);
}

template <typename T>
__aicore__ inline void FloorMod<T>::Compute(const int32_t calCount)
{
LocalTensor<T> x1Tensor = inputx1Queue.DeQue<T>();
    LocalTensor<T> x2Tensor = inputx2Queue.DeQue<T>();
    LocalTensor<T> dstTensor = outputQueue.AllocTensor<T>();
    LocalTensor<uint8_t> sharedTmpBuffer = tmpQue.AllocTensor<uint8_t>();

    // =============================================================
    // 分支 1: Int32 专属实现
    // =============================================================
    if constexpr (std::is_same_v<T, int>) {
        
        #if defined(HIGH_PERFORMANCE) && HIGH_PERFORMANCE == 1
        // [高性能模式] (无变化，最简路径)
        x1TensorFP32Tensor = x1TensorFP32Buff.Get<float>();
        x2TensorFP32Tensor = x2TensorFP32Buff.Get<float>();
        ResQuotTensor = ResQuotTensorBuff.Get<float>();
        ResRemTensor = ResRemTensorBuff.Get<float>(); // 正常用于存余数

        Cast(x1TensorFP32Tensor, x1Tensor, AscendC::RoundMode::CAST_NONE, calCount);
        Cast(x2TensorFP32Tensor, x2Tensor, AscendC::RoundMode::CAST_NONE, calCount);
        Div(ResRemTensor, x1TensorFP32Tensor, x2TensorFP32Tensor, calCount);
        Floor(ResQuotTensor, ResRemTensor, sharedTmpBuffer, calCount);
        Mul(ResQuotTensor, ResQuotTensor, x2TensorFP32Tensor, calCount);
        Sub(ResRemTensor, x1TensorFP32Tensor, ResQuotTensor, calCount);
        Cast(dstTensor, ResRemTensor, AscendC::RoundMode::CAST_RINT, calCount);
        
        #else 
        // [高精度模式] (Buffer 复用 + 指令并发)
        
        // 1. 初始化常量
        FP32MaxValidTensor = FP32MaxValidBuff.Get<float>();
        Duplicate(FP32MaxValidTensor, FP32MaxValid, calCount);
        INT32MaxValidTensor = INT32MaxValidBuff.Get<int32_t>();
        Duplicate(INT32MaxValidTensor, INT32MaxValid, calCount);
        
        // 2. 获取 Buffer
        x1TensorFP32Tensor = x1TensorFP32Buff.Get<float>();
        x2TensorFP32Tensor = x2TensorFP32Buff.Get<float>();
        SplitRemInt32Tensor = SplitRemInt32Buff.Get<int32_t>();
        SplitQuotInt32Tensor = SplitQuotInt32Buff.Get<int32_t>();
        
        // [复用 A]：q1_float 使用 ResQuotBuff
        LocalTensor<float> q1FloatTensor = ResQuotTensorBuff.Get<float>();
        // [复用 B]：q2_float 使用 ResRemBuff (反正最后结果直接写 dstTensor，不需要中间 Rem 存 float)
        LocalTensor<float> q2FloatTensor = ResRemTensorBuff.Get<float>();
        // [复用 C]：q2_int 使用 dstTensor 暂存
        LocalTensor<int32_t> q2IntTensor = dstTensor; 

        // 3. 准备数据 & 并发计算
        Cast(x1TensorFP32Tensor, x1Tensor, AscendC::RoundMode::CAST_NONE, calCount);
        Cast(x2TensorFP32Tensor, x2Tensor, AscendC::RoundMode::CAST_NONE, calCount);

        // 并发发射 Div -> Floor -> Cast
        Div(q1FloatTensor, x1TensorFP32Tensor, FP32MaxValidTensor, calCount); 
        Div(q2FloatTensor, FP32MaxValidTensor, x2TensorFP32Tensor, calCount); 
        
        Floor(q1FloatTensor, q1FloatTensor, sharedTmpBuffer, calCount);
        Floor(q2FloatTensor, q2FloatTensor, sharedTmpBuffer, calCount);
        
        Cast(SplitQuotInt32Tensor, q1FloatTensor, AscendC::RoundMode::CAST_RINT, calCount);
        Cast(q2IntTensor, q2FloatTensor, AscendC::RoundMode::CAST_RINT, calCount);

        // 4. 重组 (Int32)
        // Chain 1 (r1)
        Mul(SplitRemInt32Tensor, SplitQuotInt32Tensor, INT32MaxValidTensor, calCount); // Use INT32MaxValid
        Sub(SplitRemInt32Tensor, x1Tensor, SplitRemInt32Tensor, calCount); 
        
        // Chain 2 (r2)
        Mul(q2IntTensor, q2IntTensor, x2Tensor, calCount);
        Sub(q2IntTensor, INT32MaxValidTensor, q2IntTensor, calCount); // Use INT32MaxValid

        // Intermediate
        Mul(SplitQuotInt32Tensor, SplitQuotInt32Tensor, q2IntTensor, calCount);
        Add(SplitQuotInt32Tensor, SplitQuotInt32Tensor, SplitRemInt32Tensor, calCount);

        // 5. 最终取模
        Cast(q1FloatTensor, SplitQuotInt32Tensor, AscendC::RoundMode::CAST_NONE, calCount);
        Div(q1FloatTensor, q1FloatTensor, x2TensorFP32Tensor, calCount);
        Floor(q1FloatTensor, q1FloatTensor, sharedTmpBuffer, calCount);
        Cast(SplitRemInt32Tensor, q1FloatTensor, AscendC::RoundMode::CAST_RINT, calCount);
        Mul(SplitRemInt32Tensor, SplitRemInt32Tensor, x2Tensor, calCount);
        Sub(dstTensor, SplitQuotInt32Tensor, SplitRemInt32Tensor, calCount);

        // 6. 零值保护 (复用 Buffer 阶段)
        // 此时 FP32MaxValidTensor 和 INT32MaxValidTensor 已经使命必达，可以覆盖了
        
        // [复用 D]：FP32MaxValidBuff -> ZeroTensor
        ZeroTensor = FP32MaxValidBuff.Get<float>();
        Duplicate(ZeroTensor, Zero, calCount); // 重新刷为 0.0
        
        // [复用 E]：INT32MaxValidBuff -> MaskTensor
        // Int32 buffer 足够大，可以放 uint8
        MaskTensor = INT32MaxValidBuff.Get<uint8_t>();
        
        Compare(MaskTensor, x2TensorFP32Tensor, ZeroTensor, AscendC::CMPMODE::EQ, calCount);
        
        LocalTensor<float> dstAsFloat = dstTensor.template ReinterpretCast<float>();
        LocalTensor<float> x1AsFloat  = x1Tensor.template ReinterpretCast<float>();
        Select(dstAsFloat, MaskTensor, x1AsFloat, dstAsFloat, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);
        #endif
    }
    // =============================================================
    // 分支 2: 浮点类型 (Half, Bfloat16, Float32)
    // =============================================================
    else {
        // 统一获取浮点计算需要的 Buffer
        ResQuotTensor = ResQuotTensorBuff.Get<float>();
        ResRemTensor = ResRemTensorBuff.Get<float>();
        
        // 浮点逻辑才需要这些常量，Int32 不需要！
        OneTensor = OneTensorBuff.Get<float>();
        ZeroTensor = ZeroTensorBuff.Get<float>();
        InfTensor = InfTensorBuff.Get<float>();
        NanTensor = NanTensorBuff.Get<float>();
        MaskTensor = MaskTensorBuff.Get<uint8_t>();
        
        // 统一初始化常量
        Duplicate(OneTensor, One, calCount);
        Duplicate(ZeroTensor, Zero, calCount);
        Duplicate(InfTensor, infValue, calCount);
        Duplicate(NanTensor, nanValue, calCount);

        // ---------------------------------------------------------
        // FP16 (Half) Implementation
        // ---------------------------------------------------------
        if constexpr (std::is_same_v<T, half>) {
            x1TensorFP32Tensor = x1TensorFP32Buff.Get<float>();
            x2TensorFP32Tensor = x2TensorFP32Buff.Get<float>();

            // Convert to Float32
            Cast(x1TensorFP32Tensor, x1Tensor, AscendC::RoundMode::CAST_NONE, calCount);
            Cast(x2TensorFP32Tensor, x2Tensor, AscendC::RoundMode::CAST_NONE, calCount);

            // Core Calculation
            Div(ResRemTensor, x1TensorFP32Tensor, x2TensorFP32Tensor, calCount);
            Floor(ResQuotTensor, ResRemTensor, sharedTmpBuffer, calCount);
            Mul(ResQuotTensor, ResQuotTensor, x2TensorFP32Tensor, calCount);
            Sub(ResRemTensor, x1TensorFP32Tensor, ResQuotTensor, calCount);

            // Validation: Check for Inf/NaN
            Abs(ResQuotTensor, x2TensorFP32Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, calCount);
            Select(ResRemTensor, MaskTensor, x1TensorFP32Tensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);

            Abs(ResQuotTensor, x1TensorFP32Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, calCount);
            Select(ResRemTensor, MaskTensor, NanTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);

            // Sign Correction
            Mul(OneTensor, ResRemTensor, x2TensorFP32Tensor, calCount);
            Compare(MaskTensor, OneTensor, ZeroTensor, AscendC::CMPMODE::LT, calCount);
            Add(OneTensor, ResRemTensor, x2TensorFP32Tensor, calCount);
            Select(ResRemTensor, MaskTensor, OneTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);

            // Output
            Cast(dstTensor, ResRemTensor, AscendC::RoundMode::CAST_NONE, calCount);
        }
        // ---------------------------------------------------------
        // Bfloat16 Implementation
        // ---------------------------------------------------------
        else if constexpr (std::is_same_v<T, bfloat16_t>) {
            x1TensorFP32Tensor = x1TensorFP32Buff.Get<float>();
            x2TensorFP32Tensor = x2TensorFP32Buff.Get<float>();

            // Convert to Float32
            Cast(x1TensorFP32Tensor, x1Tensor, AscendC::RoundMode::CAST_NONE, calCount);
            Cast(x2TensorFP32Tensor, x2Tensor, AscendC::RoundMode::CAST_NONE, calCount);

            // Core Calculation
            Div(ResRemTensor, x1TensorFP32Tensor, x2TensorFP32Tensor, calCount);
            Floor(ResQuotTensor, ResRemTensor, sharedTmpBuffer, calCount);
            Mul(ResQuotTensor, ResQuotTensor, x2TensorFP32Tensor, calCount);
            Sub(ResRemTensor, x1TensorFP32Tensor, ResQuotTensor, calCount);

            // Validation
            Abs(ResQuotTensor, x2TensorFP32Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, calCount);
            Select(ResRemTensor, MaskTensor, x1TensorFP32Tensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);

            Abs(ResQuotTensor, x1TensorFP32Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, calCount);
            Select(ResRemTensor, MaskTensor, NanTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);

            // Sign Correction
            Mul(OneTensor, ResRemTensor, x2TensorFP32Tensor, calCount);
            Compare(MaskTensor, OneTensor, ZeroTensor, AscendC::CMPMODE::LT, calCount);
            Add(OneTensor, ResRemTensor, x2TensorFP32Tensor, calCount);
            Select(ResRemTensor, MaskTensor, OneTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);

            // Output (Use RINT for BF16 cast)
            Cast(dstTensor, ResRemTensor, AscendC::RoundMode::CAST_RINT, calCount);
        }
        // ---------------------------------------------------------
        // Float32 Implementation
        // ---------------------------------------------------------
        else {
            // Core Calculation
            Div(ResRemTensor, x1Tensor, x2Tensor, calCount);
            Floor(ResQuotTensor, ResRemTensor, sharedTmpBuffer, calCount);
            Mul(ResQuotTensor, ResQuotTensor, x2Tensor, calCount);
            Sub(ResRemTensor, x1Tensor, ResQuotTensor, calCount);

            // Validation
            Abs(ResQuotTensor, x2Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, calCount);
            Select(ResRemTensor, MaskTensor, x1Tensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);

            Abs(ResQuotTensor, x1Tensor, calCount);
            Compare(MaskTensor, ResQuotTensor, InfTensor, AscendC::CMPMODE::EQ, calCount);
            Select(ResRemTensor, MaskTensor, NanTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);

            // Sign Correction (Reuse ZeroTensor/InfTensor to save memory)
            Mul(ZeroTensor, ResRemTensor, x2Tensor, calCount); 
            Duplicate(InfTensor, Zero, calCount); 
            Compare(MaskTensor, ZeroTensor, InfTensor, AscendC::CMPMODE::LT, calCount);

            Add(OneTensor, ResRemTensor, x2Tensor, calCount);
            Select(dstTensor, MaskTensor, OneTensor, ResRemTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);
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