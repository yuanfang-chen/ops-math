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
    __aicore__ inline void ProcessGeneral();

};

__aicore__ inline void KernelReduceAll::Init(GM_ADDR selfGM, GM_ADDR outGM, GM_ADDR workspace,
                                              const ReduceAllTilingData* tilingData) {

    printf("############################################## Init start ##################\n");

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
    // GM_ADDR workGmAddr = reinterpret_cast<GM_ADDR>(workGmAddrU64);
    
    // inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(selfGM), totalInputSize_);
    // outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(outGM), totalOutputSize_);
    // workGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(workGmAddr), workGmSize_);

    // inputGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    // outputGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    // InitOutputAndWorkGm(workGmAddr, outGM);

    // pipe_.InitBuffer(inputQueue_, BUFFER_NUM, tileSize_ * sizeof(int8_t));
    // pipe_.InitBuffer(workBuf_, tileSize_ * sizeof(half));

    // ComputeCoreRange();

}

__aicore__ inline void KernelReduceAll::Process() {
    // ProcessGeneral();
    // CopyWorkGmToOutput();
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