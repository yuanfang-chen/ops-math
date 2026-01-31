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
 * \file reduce_all.h
 * \brief ReduceAll kernel implementation
 *
 * 优化设计：
 * 1. 按元素均匀切分到各核心
 * 2. 使用坐标公式直接定位元素，避免遍历
 * 3. 利用 DataCache 的高速随机访问特性
 * 4. 发现 0 立即标记并跳过
 */

#ifndef REDUCE_ALL_H_
#define REDUCE_ALL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_all_tiling_data.h"
#include "reduce_all_tiling_key.h"

namespace NsReduceAll {

using namespace AscendC;
using namespace optiling;

class KernelReduceAll {
public:
    __aicore__ inline KernelReduceAll() {}

    __aicore__ inline void Init(GM_ADDR selfGM, GM_ADDR outGM, GM_ADDR workspace,
                                const ReduceAllTilingData* tilingData);

    __aicore__ inline void Process();

private:
    const ReduceAllTilingData* tiling_;

    GlobalTensor<int8_t> inputGM_;
    GlobalTensor<int8_t> outputGM_;
    GlobalTensor<int8_t> workGm_;

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TBuf<QuePosition::VECCALC> workBuf_;

    uint32_t coreId_;
    uint32_t coreNum_;
    uint64_t myStart_;
    uint64_t myCount_;
    uint32_t ubSize_;
    uint32_t tileSize_;
    uint64_t workGmSize_;
    uint64_t totalOutputSize_;
    uint64_t totalInputSize_;
    uint64_t alignedWorkspace_;

    __aicore__ inline void InitOutputAndWorkGm(GM_ADDR workGM, GM_ADDR outGM);
    __aicore__ inline void ComputeCoreRange();
    __aicore__ inline void FillOneInt8(LocalTensor<int8_t>& dst, uint32_t count);
    __aicore__ inline void FillOneHalf(LocalTensor<half>& dst, uint32_t count);

    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment);
    __aicore__ inline uint32_t AlignDown(uint32_t value, uint32_t alignment);
    __aicore__ inline uint32_t GlobalIdxToOutputIdx(uint64_t globalIdx);

    __aicore__ inline void TileCopyIn(uint64_t gmOffset, uint32_t copySize);
    __aicore__ inline void CopyWorkGmToOutput();
    __aicore__ inline void CopyWorkGmToOutputV2();

    __aicore__ inline void ProcessAllReduce();
    __aicore__ inline void ProcessRK();
    __aicore__ inline void ProcessKR();
    __aicore__ inline void ProcessRKR();
    __aicore__ inline void ProcessKRK();
    __aicore__ inline void ProcessGeneral();

};

__aicore__ inline void KernelReduceAll::Init(GM_ADDR selfGM, GM_ADDR outGM, GM_ADDR workspace,
                                              const ReduceAllTilingData* tilingData) {

    tiling_ = tilingData;
    ubSize_ = tiling_->ubSize;
    coreId_ = GetBlockIdx();
    coreNum_ = tiling_->coreNum;
    tileSize_ = tiling_->tileSize;
    workGmSize_ = tiling_->workGmSize;
    totalInputSize_  = tiling_->totalInputSize;
    totalOutputSize_ = tiling_->totalOutputSize;
    alignedWorkspace_ = ((reinterpret_cast<uint64_t>(workspace) + 63) / 64) * 64;

    uint64_t workGmAddrU64 = alignedWorkspace_ + coreId_ * workGmSize_;
    GM_ADDR workGmAddr = reinterpret_cast<GM_ADDR>(workGmAddrU64);
    
    inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(selfGM), totalInputSize_);
    outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(outGM), totalOutputSize_);
    workGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(workGmAddr), workGmSize_);

    inputGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    outputGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    InitOutputAndWorkGm(workGmAddr, outGM);

    pipe_.InitBuffer(inputQueue_, BUFFER_NUM, tileSize_ * sizeof(int8_t));
    pipe_.InitBuffer(workBuf_, tileSize_ * sizeof(half));

    ComputeCoreRange();

}

__aicore__ inline void KernelReduceAll::InitOutputAndWorkGm(GM_ADDR workGM, GM_ADDR outGM) {
    // 初始化 outputGM_ 为全1
    uint64_t totalInt16Count = totalOutputSize_ / 2;
    if (totalInt16Count == 0) {
        outputGM_.SetValue(0, static_cast<int8_t>(1));
        DataCacheCleanAndInvalid<int8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(outputGM_);
        return;
    }

    if (totalInt16Count > 0 && coreId_ == 0) {
        GlobalTensor<int16_t> outputGMInt16;
        outputGMInt16.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(outGM), totalInt16Count);
        Fill(outputGMInt16, totalInt16Count, static_cast<int16_t>(0x0101));
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);    
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);

        if (totalOutputSize_ & 1) {
            outputGM_.SetValue(totalOutputSize_ - 1, static_cast<int8_t>(1));
        }
        DataCacheCleanAndInvalid<int8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(outputGM_);
    }

    // 初始化 workGm_ 为全1
    uint64_t workInt16Count = workGmSize_ / 2;
    if (workInt16Count > 0) {
        GlobalTensor<int16_t> workGmInt16;
        workGmInt16.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(workGM), workInt16Count);
        Fill(workGmInt16, workInt16Count, static_cast<int16_t>(0x0101));
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }

    SyncAll();
}

__aicore__ inline void KernelReduceAll::ComputeCoreRange() {
    if (coreId_ >= coreNum_) {
        myStart_ = 0;
        myCount_ = 0;
        return;
    }

    uint64_t elementsPerCore = tiling_->elementsPerCore;
    uint32_t largeCoreCount = tiling_->largeCoreCount;

    if (coreId_ < largeCoreCount) {
        myStart_ = coreId_ * (elementsPerCore + 1);
        myCount_ = elementsPerCore + 1;
    } else {
        myStart_ = largeCoreCount * (elementsPerCore + 1) + (coreId_ - largeCoreCount) * elementsPerCore;
        myCount_ = elementsPerCore;
    }
}

__aicore__ inline uint32_t KernelReduceAll::AlignUp(uint32_t value, uint32_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__aicore__ inline uint32_t KernelReduceAll::AlignDown(uint32_t value, uint32_t alignment) {
    return (value / alignment) * alignment;
}

__aicore__ inline void KernelReduceAll::FillOneInt8(LocalTensor<int8_t>& dst, uint32_t count) {
    constexpr int16_t packedValue = static_cast<int16_t>(0x0101);
    LocalTensor<int16_t> dstInt16 = dst.ReinterpretCast<int16_t>();
    uint32_t countInt16 = (count + 1) / 2;
    Duplicate(dstInt16, packedValue, countInt16);
}

__aicore__ inline void KernelReduceAll::FillOneHalf(LocalTensor<half>& dst, uint32_t count) {
    Duplicate(dst, (half)1.0f, count);
}

__aicore__ inline uint32_t KernelReduceAll::GlobalIdxToOutputIdx(uint64_t globalIdx) {
    uint32_t fusedDimCount = tiling_->fusedDimCount;
    uint32_t outputIdx = 0;
    uint64_t remaining = globalIdx;
    
    for (uint32_t i = 0; i < fusedDimCount; ++i) {
        uint32_t stride = tiling_->inputStrides[i];
        uint32_t coord = static_cast<uint32_t>(remaining / stride);
        remaining = remaining % stride;
        
        if (tiling_->fusedAxes[i] == 0) {  // K 轴
            outputIdx += coord * tiling_->outputStrides[i];
        }
    }
    
    return outputIdx;
}

__aicore__ inline void KernelReduceAll::TileCopyIn(uint64_t gmOffset, uint32_t copySize) {
    LocalTensor<int8_t> inputLocal = inputQueue_.AllocTensor<int8_t>();

    DataCopyExtParams readParams;
    readParams.blockCount = 1;
    readParams.blockLen = copySize;
    readParams.srcStride = 0;
    readParams.dstStride = 0;

    DataCopyPadExtParams<int8_t> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;

    DataCopyPad(inputLocal, inputGM_[gmOffset], readParams, padParams);
    inputQueue_.EnQue(inputLocal);
}

__aicore__ inline void KernelReduceAll::CopyWorkGmToOutputV2() {

    DataCacheCleanAndInvalid<int8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(workGm_);

    SyncAll();

    if (totalOutputSize_ == 0) {
        return;
    }

    // 仅 core0 做汇总与写回，避免多核原子写
    if (coreId_ != 0) {
        return;
    }

    // 重新初始化缓冲区
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;    // int8
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;  // int8
    TBuf<QuePosition::VECCALC> workBuf;                 // half
    TBuf<QuePosition::VECCALC> resultBuf;               // half

    uint32_t tileSize = AlignDown(ubSize_ / 8, 32);

    pipe_.Destroy();
    pipe_.InitBuffer(inputQueue,  BUFFER_NUM, tileSize * sizeof(int8_t));  // 1/8
    pipe_.InitBuffer(outputQueue, BUFFER_NUM, tileSize * sizeof(int8_t));  // 1/8
    pipe_.InitBuffer(workBuf,                 tileSize * sizeof(half));    // 1/4
    pipe_.InitBuffer(resultBuf,               tileSize * sizeof(half));    // 1/4

    uint64_t processedCount = 0;
    LocalTensor<half> workLocal = workBuf.Get<half>();
    LocalTensor<half> resultLocal = resultBuf.Get<half>();

    while (processedCount < totalOutputSize_) {
        uint64_t remaining = totalOutputSize_ - processedCount;
        uint32_t currentTileSize = (remaining < tileSize) ? static_cast<uint32_t>(remaining) : tileSize;

        // result 初始化为全 1（half）
        FillOneHalf(resultLocal, currentTileSize);

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = currentTileSize;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        DataCopyPadExtParams<int8_t> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = 1;

        // Min 合并：result = min(result, abs(cast(workGm)))
        for (uint32_t cid = 0; cid < coreNum_; ++cid) {
            GM_ADDR workGmAddr = reinterpret_cast<GM_ADDR>(alignedWorkspace_ + cid * workGmSize_);
            GlobalTensor<int8_t> targetWorkGm;
            targetWorkGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(workGmAddr), workGmSize_);

            // 搬入 inputLocal：Alloc -> DataCopyPad -> EnQue -> DeQue
            LocalTensor<int8_t> inputLocal = inputQueue.AllocTensor<int8_t>();
            DataCopyPad(inputLocal, targetWorkGm[processedCount], copyParams, padParams);
            inputQueue.EnQue(inputLocal);

            LocalTensor<int8_t> inData = inputQueue.DeQue<int8_t>();
            Cast(workLocal, inData, RoundMode::CAST_NONE, currentTileSize);
            Abs(workLocal, workLocal, currentTileSize);
            Min(resultLocal, workLocal, resultLocal, static_cast<int32_t>(currentTileSize));
            inputQueue.FreeTensor(inData);
        }

        // 写回 outputGM：Alloc -> Cast -> EnQue -> DeQue -> DataCopyPad -> Free
        LocalTensor<int8_t> outLocal = outputQueue.AllocTensor<int8_t>();
        Cast(outLocal, resultLocal, RoundMode::CAST_NONE, currentTileSize);
        outputQueue.EnQue(outLocal);

        LocalTensor<int8_t> outData = outputQueue.DeQue<int8_t>();
        DataCopyPad(outputGM_[processedCount], outData, copyParams);
        outputQueue.FreeTensor(outData);

        processedCount += currentTileSize;
    }
}

__aicore__ inline void KernelReduceAll::CopyWorkGmToOutput() {

    DataCacheCleanAndInvalid<int8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(workGm_);
    SyncAll();

    if (totalOutputSize_ == 0) {
        return;
    }

    // 重新初始化缓冲区
    TQue<QuePosition::VECIN, BUFFER_NUM> workQueue;    // int8

    uint32_t tileSize = AlignDown(ubSize_, 32);

    pipe_.Destroy();
    pipe_.InitBuffer(workQueue,  BUFFER_NUM, tileSize * sizeof(int8_t));

    uint64_t processedCount = 0;
    while (processedCount < totalOutputSize_) {
        uint64_t remaining = totalOutputSize_ - processedCount;
        uint32_t currentTileSize = (remaining < tileSize) ? static_cast<uint32_t>(remaining) : tileSize;
        
        LocalTensor<int8_t> inputLocal = workQueue.AllocTensor<int8_t>();
        
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = currentTileSize;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        
        DataCopyPadExtParams<int8_t> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = 1;
        
        DataCopyPad(inputLocal, workGm_[processedCount], copyParams, padParams);
        workQueue.EnQue(inputLocal);
        
        LocalTensor<int8_t> outLocal = workQueue.DeQue<int8_t>();
        SetAtomicMin<int8_t>();
        DataCopyPad(outputGM_[processedCount], outLocal, copyParams);
        SetAtomicNone();
        workQueue.FreeTensor(outLocal);
        
        processedCount += currentTileSize;
    }
    
}

// ======================== Process 主流程 ========================

__aicore__ inline void KernelReduceAll::Process() {
    
    switch (tiling_->reduceMode) {
        case MODE_FULL_REDUCE:
            ProcessAllReduce();
            break;
        case MODE_KR:
            ProcessKR();
            break;
        case MODE_RK:
            ProcessRK();
            break;
        case MODE_RKR:
            ProcessRKR();
            break;
        case MODE_KRK:
            ProcessKRK();
            break;
        case MODE_GENERAL:
        default:
            ProcessGeneral();
            break;
    }

    ProcessGeneral();
    CopyWorkGmToOutput();
    // CopyWorkGmToOutputV2();
}

__aicore__ inline void KernelReduceAll::ProcessAllReduce() {
    if (myCount_ == 0) {
        return;
    }

    int8_t localMin = 1;
    uint64_t processedCount = 0;


    while (processedCount < myCount_) {

        uint32_t remaining = static_cast<uint32_t>(myCount_ - processedCount);
        uint32_t currentTileSize = (remaining < tileSize_) ? remaining : tileSize_;

        uint64_t gmOffset = myStart_ + processedCount;
        TileCopyIn(gmOffset, currentTileSize);

        LocalTensor<int8_t> inputLocal = inputQueue_.DeQue<int8_t>();
        LocalTensor<half> workLocal = workBuf_.Get<half>();

        Cast(workLocal, inputLocal, RoundMode::CAST_NONE, currentTileSize);
        Abs(workLocal, workLocal, currentTileSize);
        ReduceMin(workLocal, workLocal, workLocal, currentTileSize);

        // 更新全局最小值
        half minVal = workLocal.GetValue(0);
        if ((float)minVal < (float)localMin) {
            localMin = 0;
            break;  // 提前退出：发现小于1的值
        }


        inputQueue_.FreeTensor(inputLocal);
        processedCount += currentTileSize;
    }

    // 如果发现0 就写出结果
   if (localMin == 0) {
        outputGM_.SetValue(0, static_cast<int8_t>(0));
        // DataCacheCleanAndInvalid<int8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(outputGM_);
    }
}

// ======================== ProcessKR ========================
/**
 * KR 模式：数据布局 [K][R]
 * - 输入线性索引: globalIdx = k * R + r
 * - 输出索引: outputIdx = k
 * - 对于给定的 k，其所有 R 个元素的全局索引范围是 [k*R, k*R + R - 1]
 * 
 * 坐标公式：
 * - k = globalIdx / R
 * - r = globalIdx % R
 * - 给定 k，第 r 个元素的全局索引 = k * R + r
 */
__aicore__ inline void KernelReduceAll::ProcessKR() {
    if (myCount_ == 0) {
        return;
    }

    uint32_t outerK = tiling_->fusedDims[0];
    uint32_t innerR = tiling_->fusedDims[1];

    uint64_t processedCount = 0;

    while (processedCount < myCount_) {
        uint32_t remaining = static_cast<uint32_t>(myCount_ - processedCount);
        uint32_t currentTileSize = (remaining < tileSize_) ? remaining : tileSize_;
        
        uint64_t gmOffset = myStart_ + processedCount;
        TileCopyIn(gmOffset, currentTileSize);

        LocalTensor<int8_t> inputLocal = inputQueue_.DeQue<int8_t>();
        LocalTensor<half> workLocal = workBuf_.Get<half>();
        
        Cast(workLocal, inputLocal, RoundMode::CAST_NONE, currentTileSize);
        Abs(workLocal, workLocal, currentTileSize);

        // 当前 tile 的全局索引范围
        uint64_t globalStart = myStart_ + processedCount;
        uint64_t globalEnd = globalStart + currentTileSize - 1;
        
        // 计算涉及的 K 范围
        uint32_t startK = static_cast<uint32_t>(globalStart / innerR);
        uint32_t endK = static_cast<uint32_t>(globalEnd / innerR);

        // 遍历每个 K 位置
        for (uint32_t k = startK; k <= endK; ++k) {
            // 检查 workGm_ 中该位置是否已经为 0
            if (workGm_.GetValue(k) == 0) {
                continue;
            }

            // 计算 k 对应的全局索引范围 [k*R, k*R + R - 1]
            uint64_t kGlobalStart = static_cast<uint64_t>(k) * innerR;
            uint64_t kGlobalEnd = kGlobalStart + innerR - 1;
            
            // 与当前 tile 取交集
            uint64_t intersectStart = (kGlobalStart > globalStart) ? kGlobalStart : globalStart;
            uint64_t intersectEnd = (kGlobalEnd < globalEnd) ? kGlobalEnd : globalEnd;
            
            // 转换为 tile 内的局部索引
            uint32_t localStart = static_cast<uint32_t>(intersectStart - globalStart);
            uint32_t localEnd = static_cast<uint32_t>(intersectEnd - globalStart);

            // 直接遍历连续的局部索引范围
            bool foundZero = false;
            for (uint32_t localIdx = localStart; localIdx <= localEnd; ++localIdx) {
                half val = workLocal.GetValue(localIdx);
                if (static_cast<float>(val) == 0.0f) {
                    foundZero = true;
                    break;
                }
            }

            if (foundZero) {
                workGm_.SetValue(k, static_cast<int8_t>(0));
            }
        }

        inputQueue_.FreeTensor(inputLocal);
        processedCount += currentTileSize;
    }
}

// ======================== ProcessRK ========================
/**
 * RK 模式：数据布局 [R][K]
 * - 输入线性索引: globalIdx = r * K + k
 * - 输出索引: outputIdx = k
 * - 对于给定的 k，其元素分布在每个 R 层的相同位置
 * 
 * 坐标公式：
 * - r = globalIdx / K
 * - k = globalIdx % K
 * - 给定 k 和 r，全局索引 = r * K + k
 * 
 * 优化：对于给定 k，在 tile 中的元素是等间距的（间距为 K）
 */
__aicore__ inline void KernelReduceAll::ProcessRK() {
    if (myCount_ == 0) {
        return;
    }

    uint32_t outerR = tiling_->fusedDims[0];
    uint32_t innerK = tiling_->fusedDims[1];

    uint64_t processedCount = 0;

    while (processedCount < myCount_) {
        uint32_t remaining = static_cast<uint32_t>(myCount_ - processedCount);
        uint32_t currentTileSize = (remaining < tileSize_) ? remaining : tileSize_;
        
        uint64_t gmOffset = myStart_ + processedCount;
        TileCopyIn(gmOffset, currentTileSize);

        LocalTensor<int8_t> inputLocal = inputQueue_.DeQue<int8_t>();
        LocalTensor<half> workLocal = workBuf_.Get<half>();
        
        Cast(workLocal, inputLocal, RoundMode::CAST_NONE, currentTileSize);
        Abs(workLocal, workLocal, currentTileSize);

        uint64_t globalStart = myStart_ + processedCount;
        uint64_t globalEnd = globalStart + currentTileSize - 1;
        
        // 计算涉及的 R 和 K 范围
        uint32_t startR = static_cast<uint32_t>(globalStart / innerK);
        uint32_t endR = static_cast<uint32_t>(globalEnd / innerK);
        uint32_t startK = static_cast<uint32_t>(globalStart % innerK);
        uint32_t endK = static_cast<uint32_t>(globalEnd % innerK);
        
        // 确定需要检查的 K 范围
        uint32_t kRangeStart, kRangeEnd;
        if (startR == endR) {
            // tile 在同一个 R 层内
            kRangeStart = startK;
            kRangeEnd = endK;
        } else {
            // tile 跨越多个 R 层，所有 K 位置都可能受影响
            kRangeStart = 0;
            kRangeEnd = innerK - 1;
        }

        // 遍历每个 K 位置
        for (uint32_t k = kRangeStart; k <= kRangeEnd; ++k) {
            if (workGm_.GetValue(k) == 0) {
                continue;
            }

            bool foundZero = false;
            
            // 计算 k 在当前 tile 中第一次出现的位置
            // 给定 globalStart，找到第一个 >= globalStart 且 % K == k 的索引
            uint32_t firstK = static_cast<uint32_t>(globalStart % innerK);
            uint32_t firstLocalIdx;
            if (firstK <= k) {
                firstLocalIdx = k - firstK;
            } else {
                firstLocalIdx = innerK - firstK + k;
            }
            
            // 从 firstLocalIdx 开始，以 innerK 为步长遍历
            for (uint32_t localIdx = firstLocalIdx; localIdx < currentTileSize; localIdx += innerK) {
                half val = workLocal.GetValue(localIdx);
                if (static_cast<float>(val) == 0.0f) {
                    foundZero = true;
                    break;
                }
            }

            if (foundZero) {
                workGm_.SetValue(k, static_cast<int8_t>(0));
            }
        }

        inputQueue_.FreeTensor(inputLocal);
        processedCount += currentTileSize;
    }
}

// ======================== ProcessRKR ========================
/**
 * RKR 模式：数据布局 [R1][K][R2]
 * - 输入线性索引: globalIdx = r1 * (K * R2) + k * R2 + r2
 * - 输出索引: outputIdx = k
 * - 对于给定的 k，其元素是：每个 R1 层中的连续 R2 个元素
 * 
 * 坐标公式：
 * - r1 = globalIdx / (K * R2)
 * - k = (globalIdx / R2) % K
 * - r2 = globalIdx % R2
 * - 给定 r1, k, r2，全局索引 = r1 * (K * R2) + k * R2 + r2
 * 
 * 对于给定 k，在每个 R1 层中有连续 R2 个元素
 */
__aicore__ inline void KernelReduceAll::ProcessRKR() {
    if (myCount_ == 0) {
        return;
    }

    uint32_t outerR1 = tiling_->fusedDims[0];
    uint32_t middleK = tiling_->fusedDims[1];
    uint32_t innerR2 = tiling_->fusedDims[2];
    uint32_t kR2Stride = middleK * innerR2;  // 一个 R1 层的大小

    uint64_t processedCount = 0;

    while (processedCount < myCount_) {
        uint32_t remaining = static_cast<uint32_t>(myCount_ - processedCount);
        uint32_t currentTileSize = (remaining < tileSize_) ? remaining : tileSize_;
        
        uint64_t gmOffset = myStart_ + processedCount;
        TileCopyIn(gmOffset, currentTileSize);

        LocalTensor<int8_t> inputLocal = inputQueue_.DeQue<int8_t>();
        LocalTensor<half> workLocal = workBuf_.Get<half>();
        
        Cast(workLocal, inputLocal, RoundMode::CAST_NONE, currentTileSize);
        Abs(workLocal, workLocal, currentTileSize);

        uint64_t globalStart = myStart_ + processedCount;
        uint64_t globalEnd = globalStart + currentTileSize - 1;
        
        // 计算涉及的 R1 范围
        uint32_t startR1 = static_cast<uint32_t>(globalStart / kR2Stride);
        uint32_t endR1 = static_cast<uint32_t>(globalEnd / kR2Stride);
        
        // 计算涉及的 K 范围
        uint32_t startK = static_cast<uint32_t>((globalStart % kR2Stride) / innerR2);
        uint32_t endK = static_cast<uint32_t>((globalEnd % kR2Stride) / innerR2);
        
        // 如果跨越 R1 层，所有 K 都可能受影响
        uint32_t kRangeStart, kRangeEnd;
        if (startR1 == endR1) {
            kRangeStart = startK;
            kRangeEnd = endK;
        } else {
            kRangeStart = 0;
            kRangeEnd = middleK - 1;
        }

        // 遍历每个 K 位置
        for (uint32_t k = kRangeStart; k <= kRangeEnd; ++k) {
            if (workGm_.GetValue(k) == 0) {
                continue;
            }

            bool foundZero = false;
            
            // 遍历 tile 覆盖的每个 R1 层
            for (uint32_t r1 = startR1; r1 <= endR1; ++r1) {

                if (foundZero) break;

                // k 在该 R1 层中的全局索引范围
                uint64_t kBlockStart = static_cast<uint64_t>(r1) * kR2Stride + 
                                       static_cast<uint64_t>(k) * innerR2;
                uint64_t kBlockEnd = kBlockStart + innerR2 - 1;
                
                // 与 tile 取交集
                uint64_t intersectStart = (kBlockStart > globalStart) ? kBlockStart : globalStart;
                uint64_t intersectEnd = (kBlockEnd < globalEnd) ? kBlockEnd : globalEnd;
                
                if (intersectStart <= intersectEnd) {
                    uint32_t localStart = static_cast<uint32_t>(intersectStart - globalStart);
                    uint32_t localEnd = static_cast<uint32_t>(intersectEnd - globalStart);
                    
                    for (uint32_t localIdx = localStart; localIdx <= localEnd; ++localIdx) {
                        half val = workLocal.GetValue(localIdx);
                        if (static_cast<float>(val) == 0.0f) {
                            foundZero = true;
                            break;
                        }
                    }
                }
            }

            if (foundZero) {
                workGm_.SetValue(k, static_cast<int8_t>(0));
            }
        }

        inputQueue_.FreeTensor(inputLocal);
        processedCount += currentTileSize;
    }
}

// ======================== ProcessKRK ========================
/**
 * KRK 模式：数据布局 [K1][R][K2]
 * - 输入线性索引: globalIdx = k1 * (R * K2) + r * K2 + k2
 * - 输出索引: outputIdx = k1 * K2 + k2
 * - 对于给定的输出索引 outIdx，k1 = outIdx / K2, k2 = outIdx % K2
 * - 该输出位置的元素分布在 R 个不同的位置
 * 
 * 坐标公式：
 * - k1 = globalIdx / (R * K2)
 * - r = (globalIdx / K2) % R
 * - k2 = globalIdx % K2
 * - 给定 k1, r, k2，全局索引 = k1 * (R * K2) + r * K2 + k2
 * 
 * 优化：对于给定 (k1, k2)，其元素以 K2 为间距分布在该 K1 块内
 */
__aicore__ inline void KernelReduceAll::ProcessKRK() {
    if (myCount_ == 0) {
        return;
    }

    uint32_t outerK1 = tiling_->fusedDims[0];
    uint32_t middleR = tiling_->fusedDims[1];
    uint32_t innerK2 = tiling_->fusedDims[2];
    uint32_t rK2Stride = middleR * innerK2;  // 一个 K1 块的大小
    uint32_t totalOutput = outerK1 * innerK2;

    uint64_t processedCount = 0;

    while (processedCount < myCount_) {
        uint32_t remaining = static_cast<uint32_t>(myCount_ - processedCount);
        uint32_t currentTileSize = (remaining < tileSize_) ? remaining : tileSize_;
        
        uint64_t gmOffset = myStart_ + processedCount;
        TileCopyIn(gmOffset, currentTileSize);

        LocalTensor<int8_t> inputLocal = inputQueue_.DeQue<int8_t>();
        LocalTensor<half> workLocal = workBuf_.Get<half>();
        
        Cast(workLocal, inputLocal, RoundMode::CAST_NONE, currentTileSize);
        Abs(workLocal, workLocal, currentTileSize);

        uint64_t globalStart = myStart_ + processedCount;
        uint64_t globalEnd = globalStart + currentTileSize - 1;
        
        // 计算涉及的 K1 范围
        uint32_t startK1 = static_cast<uint32_t>(globalStart / rK2Stride);
        uint32_t endK1 = static_cast<uint32_t>(globalEnd / rK2Stride);
        
        // 计算涉及的 K2 范围（tile 起止位置的 K2）
        uint32_t startK2 = static_cast<uint32_t>(globalStart % innerK2);
        uint32_t endK2 = static_cast<uint32_t>(globalEnd % innerK2);

        // 遍历每个 K1 块
        for (uint32_t k1 = startK1; k1 <= endK1; ++k1) {
            // 该 K1 块的全局索引范围
            uint64_t k1BlockStart = static_cast<uint64_t>(k1) * rK2Stride;
            uint64_t k1BlockEnd = k1BlockStart + rK2Stride - 1;
            
            // 与 tile 取交集
            uint64_t blockIntersectStart = (k1BlockStart > globalStart) ? k1BlockStart : globalStart;
            uint64_t blockIntersectEnd = (k1BlockEnd < globalEnd) ? k1BlockEnd : globalEnd;
            
            if (blockIntersectStart > blockIntersectEnd) {
                continue;
            }
            
            // 确定该 K1 块内需要检查的 K2 范围
            uint32_t k2Start, k2End;
            if (k1 == startK1 && k1 == endK1) {
                // tile 完全在一个 K1 块内
                k2Start = startK2;
                k2End = endK2;
            } else if (k1 == startK1) {
                k2Start = startK2;
                k2End = innerK2 - 1;
            } else if (k1 == endK1) {
                k2Start = 0;
                k2End = endK2;
            } else {
                k2Start = 0;
                k2End = innerK2 - 1;
            }

            // 遍历该 K1 块内的每个 K2 位置
            for (uint32_t k2 = k2Start; k2 <= k2End; ++k2) {
                uint32_t outputIdx = k1 * innerK2 + k2;
                
                if (workGm_.GetValue(outputIdx) == 0) {
                    continue;
                }

                bool foundZero = false;
                
                // (k1, k2) 对应的元素在该 K1 块内以 K2 为间距分布
                // 第 r 个元素的块内偏移 = r * K2 + k2
                // 其全局索引 = k1BlockStart + r * K2 + k2
                
                // 找到第一个在 tile 交集范围内的 r
                // k1BlockStart + r * K2 + k2 >= blockIntersectStart
                // r >= (blockIntersectStart - k1BlockStart - k2) / K2
                
                int64_t firstRCalc = static_cast<int64_t>(blockIntersectStart - k1BlockStart) - 
                                     static_cast<int64_t>(k2);
                uint32_t firstR = 0;
                if (firstRCalc > 0) {
                    firstR = static_cast<uint32_t>((firstRCalc + innerK2 - 1) / innerK2);
                }
                
                for (uint32_t r = firstR; r < middleR; ++r) {
                    uint64_t elemGlobal = k1BlockStart + static_cast<uint64_t>(r) * innerK2 + k2;
                    
                    if (elemGlobal > blockIntersectEnd) {
                        break;
                    }
                    
                    if (elemGlobal >= blockIntersectStart) {
                        uint32_t localIdx = static_cast<uint32_t>(elemGlobal - globalStart);
                        half val = workLocal.GetValue(localIdx);
                        if (static_cast<float>(val) == 0.0f) {
                            foundZero = true;
                            break;
                        }
                    }
                }

                if (foundZero) {
                    workGm_.SetValue(outputIdx, static_cast<int8_t>(0));
                }
            }
        }

        inputQueue_.FreeTensor(inputLocal);
        processedCount += currentTileSize;
    }
}

// ======================== ProcessGeneral ========================
/**
 * General 模式：处理任意 K-R 交错模式
 * 
 * 直接遍历所有元素，检查是否存在 0
 */
__aicore__ inline void KernelReduceAll::ProcessGeneral() {
    if (myCount_ == 0) {
        return;
    }

    const uint32_t fusedDimCount = tiling_->fusedDimCount;
    const uint32_t lastDim = (fusedDimCount == 0) ? 0 : (fusedDimCount - 1);

    // 最后一轴是否是 R 轴
    const bool lastIsR = (fusedDimCount > 0) && (tiling_->fusedAxes[lastDim] != 0);
    const uint32_t innerR = lastIsR ? tiling_->fusedDims[lastDim] : 1;

    uint64_t processedCount = 0;

    while (processedCount < myCount_) {
        uint32_t remaining = static_cast<uint32_t>(myCount_ - processedCount);
        uint32_t currentTileSize = (remaining < tileSize_) ? remaining : tileSize_;

        uint64_t gmOffset = myStart_ + processedCount;
        TileCopyIn(gmOffset, currentTileSize);

        LocalTensor<int8_t> inputLocal = inputQueue_.DeQue<int8_t>();
        LocalTensor<half> workLocal = workBuf_.Get<half>();

        Cast(workLocal, inputLocal, RoundMode::CAST_NONE, currentTileSize);
        Abs(workLocal, workLocal, currentTileSize);

        const uint64_t globalStart = myStart_ + processedCount;

        // 逐元素扫描：只处理 ==0 的情况
        for (uint32_t localIdx = 0; localIdx < currentTileSize; ++localIdx) {
            // 1 直接跳过（Abs 后 1 还是 1，0 还是 0）
            half v = workLocal.GetValue(localIdx);
            if (static_cast<float>(v) != 0.0f) {
                continue;
            }

            const uint64_t globalIdx = globalStart + static_cast<uint64_t>(localIdx);
            const uint32_t outputIdx = GlobalIdxToOutputIdx(globalIdx);

            workGm_.SetValue(outputIdx, static_cast<int8_t>(0));

            // 如果最后一轴是 R：可以跳过本段剩余元素
            if (lastIsR && innerR > 1) {
                // 计算 globalIdx 在该 R 段内的偏移
                uint32_t offsetInR = static_cast<uint32_t>(globalIdx % innerR);
                uint32_t skip = (innerR - 1 - offsetInR);
                localIdx += skip - 1;  // for 循环末尾还会 ++localIdx
            }
        }

        inputQueue_.FreeTensor(inputLocal);
        processedCount += currentTileSize;
    }
}

}  // namespace NsReduceAll

#endif  // REDUCE_ALL_H_