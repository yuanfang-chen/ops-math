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
 * \brief ReduceAll operator kernel implementation
 * 
 * ReduceAll 算子沿指定轴对布尔张量执行逻辑与（AND）归约操作。
 * 当指定轴上所有元素均为 True 时，输出 True；否则输出 False。
 * 
 * 实现方式:
 * 1. 将 int8 (bool) 转换为 float16
 * 2. 取绝对值 (确保 True=1, False=0 都为非负)
 * 3. 沿指定轴求最小值 (reduce_min)
 * 4. 将结果转回 int8
 * 
 * 原理：如果所有值都是 1 (True)，最小值为 1；如果有任何 0 (False)，最小值为 0
 */

#ifndef __REDUCE_ALL_H__
#define __REDUCE_ALL_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_all_tiling_data.h"
#include "reduce_all_tiling_key.h"

namespace NsReduceAll {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t BLOCK_SIZE = 32;

/**
 * @brief ReduceAll 算子 Kernel 类
 */
class KernelReduceAll {
public:
    __aicore__ inline KernelReduceAll() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                 const ReduceAllTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t tileIdx);
    __aicore__ inline void Compute(int32_t tileIdx);
    __aicore__ inline void CopyOut(int32_t tileIdx);

    __aicore__ inline int64_t GetTileSize(int32_t tileIdx);
    __aicore__ inline int64_t GetTileOffset(int32_t tileIdx);

private:
    // ========== CopyIn/CopyOut 按访存模式分派 ==========
    __aicore__ inline void CopyInContiguous(int32_t tileIdx);
    __aicore__ inline void CopyInStrided(int32_t tileIdx);
    __aicore__ inline void CopyInArbitrary(int32_t tileIdx);
    __aicore__ inline void CopyOutContiguous(int32_t tileIdx);
    __aicore__ inline void CopyOutStrided(int32_t tileIdx);
    __aicore__ inline void CopyOutArbitrary(int32_t tileIdx);

    // ========== Compute 按计算模式分派 ==========
    __aicore__ inline void ReduceAllBatch();
    __aicore__ inline void ReduceAllLargeSingle(int32_t tileIdx);

    // ========== 任意模式辅助函数 ==========
    __aicore__ inline int64_t ComputeOutputBaseOffset(int64_t outputIdx);
    __aicore__ inline int64_t ComputeReduceOffset(int64_t r);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<QuePosition::VECCALC> calcBuf_;

    GlobalTensor<int8_t> xGm_;
    GlobalTensor<int8_t> yGm_;

    int64_t outerSize_;
    int64_t reduceSize_;
    int64_t innerSize_;

    int64_t tileSize_;
    int64_t tileNum_;
    int64_t tailTileSize_;
    int64_t curTileSize_;
    int64_t curTileOffset_;

    // ========== 访存模式参数 ==========
    uint32_t memoryMode_;
    uint32_t computeMode_;
    int64_t blockCount_;
    int64_t blockLen_;
    int64_t srcStride_;

    // ========== Batch/LargeSingle 模式参数 ==========
    int64_t tileBatchNum_;
    int64_t tileReduceNum_;
    int64_t numTilesPerReduce_;
    int64_t lastTileReduceNum_;

    // ========== 核心分配参数 ==========
    int64_t coreOutputStart_;
    int64_t coreOutputNum_;

    // ========== LargeSingle 模式状态 ==========
    float partialMin_;          // 跨 tile 的最小值
    int32_t currentReduceIdx_;  // 当前正在处理的归约索引
    int32_t tileInReduceIdx_;   // 当前 tile 在归约中的索引

    // ========== 任意模式参数 ==========
    int32_t reduceAxisNum_;                  // reduce 轴数量
    int64_t reduceShape_[MAX_DIM_NUM];       // reduce 轴对应的维度大小
    int64_t reduceStrides_[MAX_DIM_NUM];     // reduce 轴对应的 stride
    
    int32_t outputAxisNum_;                  // 输出轴数量
    int64_t outputShape_[MAX_DIM_NUM];       // 输出轴对应的维度大小
    int64_t outputStrides_[MAX_DIM_NUM];     // 输出轴对应的 stride
};

__aicore__ inline void KernelReduceAll::Init(
    GM_ADDR x, GM_ADDR y,
    const ReduceAllTilingData* tilingData)
{
    outerSize_ = tilingData->outerSize;
    reduceSize_ = tilingData->reduceSize;
    innerSize_ = tilingData->innerSize;

    tileSize_ = tilingData->tileSize;
    tileNum_ = tilingData->tileNum;
    tailTileSize_ = tilingData->tailTileSize;

    memoryMode_ = tilingData->memoryMode;
    computeMode_ = tilingData->computeMode;
    blockCount_ = tilingData->blockCount;
    blockLen_ = tilingData->blockLen;
    srcStride_ = tilingData->srcStride;

    tileBatchNum_ = tilingData->tileBatchNum;
    tileReduceNum_ = tilingData->tileReduceNum;
    numTilesPerReduce_ = tilingData->numTilesPerReduce;
    lastTileReduceNum_ = tilingData->lastTileReduceNum;

    // 计算当前核心的输出范围
    int64_t blockIdx = GetBlockIdx();
    int64_t coreOutputNum = tilingData->coreOutputNum;
    int64_t tailCoreNum = tilingData->tailCoreNum;

    if (blockIdx < tailCoreNum) {
        coreOutputNum_ = coreOutputNum + 1;
        coreOutputStart_ = blockIdx * coreOutputNum_;
    } else {
        coreOutputNum_ = coreOutputNum;
        coreOutputStart_ = tailCoreNum * (coreOutputNum + 1) +
                          (blockIdx - tailCoreNum) * coreOutputNum;
    }

    // 设置 GM tensor
    if (memoryMode_ == static_cast<uint32_t>(ReduceAllMemoryMode::ARBITRARY)) {
        // 任意模式需要访问完整的输入数据, 所以 xGm_ 指向原始数据开始，在 CopyInArbitrary 中计算全局偏移
        int64_t totalInputNum = outerSize_ * reduceSize_ * innerSize_;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), totalInputNum);
    } else {
        // 连续/跳步模式输入数据可以按核心分配的区域访问
        int64_t inputOffset = coreOutputStart_ * reduceSize_;
        int64_t inputDataNum = coreOutputNum_ * reduceSize_;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x) + inputOffset, inputDataNum);
    }
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y) + coreOutputStart_, coreOutputNum_);

    // input Buffer : tileSize × sizeof(int8)
    int64_t tileDataNumAlign = ((tileSize_ * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));
    pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileDataNumAlign * sizeof(int8_t));

    // output buffer
    int64_t outBufSize = tileBatchNum_;
    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::LARGE_SINGLE)) {
        // LargeSingle 模式 每次只输出一个值
        outBufSize = 1;
    }
    // Batch 模式每次输出tileBatchNum个值
    int64_t outDataNumAlign = ((outBufSize * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));
    pipe_.InitBuffer(outQueueY_, BUFFER_NUM, outDataNumAlign * sizeof(int8_t));

    // work buffer有输入转换reduce 工作区两块，tileSize × sizeof(half) × 2
    int64_t fp16AlignLen = ((tileSize_ + BLOCK_SIZE / sizeof(half) - 1) / (BLOCK_SIZE / sizeof(half))) * (BLOCK_SIZE / sizeof(half));
    int64_t calcBufSize = 2 * fp16AlignLen * sizeof(half);
    pipe_.InitBuffer(calcBuf_, calcBufSize);

    // LargeSingle 计算辅助变量
    partialMin_ = 65504.0f;  // FP16 最大值
    currentReduceIdx_ = 0;
    tileInReduceIdx_ = 0;

    // 任意模式参数
    if (memoryMode_ == static_cast<uint32_t>(ReduceAllMemoryMode::ARBITRARY)) {
        reduceAxisNum_ = tilingData->reduceAxisNum;
        outputAxisNum_ = tilingData->outputAxisNum;

        for (int32_t i = 0; i < reduceAxisNum_ && i < MAX_DIM_NUM; i++) {
            reduceShape_[i] = tilingData->reduceShape[i];
            reduceStrides_[i] = tilingData->reduceStrides[i];
        }
        for (int32_t i = 0; i < outputAxisNum_ && i < MAX_DIM_NUM; i++) {
            outputShape_[i] = tilingData->outputShape[i];
            outputStrides_[i] = tilingData->outputStrides[i];
        }
    }
}

__aicore__ inline int64_t KernelReduceAll::GetTileSize(int32_t tileIdx)
{
    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::BATCH)) {
        if (tileIdx == tileNum_ - 1) {
            return tailTileSize_;
        }
        return tileSize_;
    } else {
        // LargeSingle 模式
        int32_t tileInReduce = tileIdx % numTilesPerReduce_;
        if (tileInReduce == numTilesPerReduce_ - 1) {
            return lastTileReduceNum_;
        }
        return tileReduceNum_;
    }
}

__aicore__ inline int64_t KernelReduceAll::GetTileOffset(int32_t tileIdx)
{
    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::BATCH)) {
        return static_cast<int64_t>(tileIdx) * tileSize_;
    } else {
        // LargeSingle 模式，这里计算tileIdx在当前归约内的偏移
        int32_t reduceIdx = tileIdx / numTilesPerReduce_;
        int32_t tileInReduce = tileIdx % numTilesPerReduce_;
        return reduceIdx * reduceSize_ + tileInReduce * tileReduceNum_;
    }
}

__aicore__ inline void KernelReduceAll::CopyIn(int32_t tileIdx)
{
    curTileSize_ = GetTileSize(tileIdx);
    curTileOffset_ = GetTileOffset(tileIdx);

    // 根据访存模式分派
    if (memoryMode_ == static_cast<uint32_t>(ReduceAllMemoryMode::CONTIGUOUS)) {
        CopyInContiguous(tileIdx);
    } else if (memoryMode_ == static_cast<uint32_t>(ReduceAllMemoryMode::STRIDED)) {
        CopyInStrided(tileIdx);
    } else {
        CopyInArbitrary(tileIdx);
    }
}

__aicore__ inline void KernelReduceAll::CopyInContiguous(int32_t tileIdx)
{
    int64_t copyLen = ((curTileSize_ * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));

    LocalTensor<int8_t> xLocal = inQueueX_.AllocTensor<int8_t>();
    DataCopy(xLocal, xGm_[curTileOffset_], static_cast<uint32_t>(copyLen));
    inQueueX_.EnQue(xLocal);
}

__aicore__ inline void KernelReduceAll::CopyInStrided(int32_t tileIdx)
{
    LocalTensor<int8_t> xLocal = inQueueX_.AllocTensor<int8_t>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(blockCount_);
    copyParams.blockLen = static_cast<uint32_t>(blockLen_);            // 单位：字节，精确访存
    copyParams.srcStride = static_cast<uint32_t>(srcStride_);          // GM 侧单位：字节
    copyParams.dstStride = 0;                                          // UB 侧单位：32字节

    DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[curTileOffset_], copyParams, padParams);
    inQueueX_.EnQue(xLocal);
}


/**
 * @brief 计算输出索引对应的 GM 基础偏移
 */
__aicore__ inline int64_t KernelReduceAll::ComputeOutputBaseOffset(int64_t outputIdx)
{
    int64_t baseOffset = 0;
    int64_t remaining = outputIdx;

    // 从高维到低维依次计算各输出轴的索引
    for (int32_t i = 0; i < outputAxisNum_; i++) {
        // 计算当前轴之后所有输出轴的乘积
        int64_t dimProduct = 1;
        for (int32_t j = i + 1; j < outputAxisNum_; j++) {
            dimProduct *= outputShape_[j];
        }
        
        int64_t axisIdx = remaining / dimProduct;
        remaining = remaining % dimProduct;
        
        baseOffset += axisIdx * outputStrides_[i];
    }

    return baseOffset;
}

/**
 * @brief 计算 reduce 索引对应的 GM 偏移
 */
__aicore__ inline int64_t KernelReduceAll::ComputeReduceOffset(int64_t r)
{
    int64_t reduceOffset = 0;
    int64_t remaining = r;

    for (int32_t i = 0; i < reduceAxisNum_; i++) {
        int64_t dimProduct = 1;
        for (int32_t j = i + 1; j < reduceAxisNum_; j++) {
            dimProduct *= reduceShape_[j];
        }
        
        int64_t axisIdx = remaining / dimProduct;
        remaining = remaining % dimProduct;
        
        reduceOffset += axisIdx * reduceStrides_[i];
    }

    return reduceOffset;
}

__aicore__ inline void KernelReduceAll::CopyInArbitrary(int32_t tileIdx)
{
    LocalTensor<int8_t> xLocal = inQueueX_.AllocTensor<int8_t>();

    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::BATCH)) {
        // Batch 情况
        int64_t numBatches = curTileSize_ / reduceSize_;
        int64_t localIdx = 0;

        for (int64_t b = 0; b < numBatches; b++) {
            int64_t localBatchIdx = static_cast<int64_t>(tileIdx) * tileBatchNum_ + b;
            int64_t globalOutputIdx = coreOutputStart_ + localBatchIdx;
            
            int64_t baseOffset = ComputeOutputBaseOffset(globalOutputIdx);

            for (int64_t r = 0; r < reduceSize_; r++) {
                int64_t reduceOffset = ComputeReduceOffset(r);
                int64_t gmOffset = baseOffset + reduceOffset;
                int8_t val = xGm_.GetValue(gmOffset);
                xLocal.SetValue(localIdx++, val);
            }
        }
    } else {
        // LargeSingle 情况
        int64_t localReduceIdx = tileIdx / numTilesPerReduce_;
        int64_t tileInReduce = tileIdx % numTilesPerReduce_;
        int64_t reduceStartOffset = tileInReduce * tileReduceNum_;

        int64_t globalOutputIdx = coreOutputStart_ + localReduceIdx;
        int64_t baseOffset = ComputeOutputBaseOffset(globalOutputIdx);

        for (int64_t i = 0; i < curTileSize_; i++) {
            int64_t r = reduceStartOffset + i;
            int64_t reduceOffset = ComputeReduceOffset(r);
            int64_t gmOffset = baseOffset + reduceOffset;
            int8_t val = xGm_.GetValue(gmOffset);
            xLocal.SetValue(i, val);
        }
    }

    inQueueX_.EnQue(xLocal);
}

__aicore__ inline void KernelReduceAll::Compute(int32_t tileIdx)
{
    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::BATCH)) {
        ReduceAllBatch();
    } else {
        ReduceAllLargeSingle(tileIdx);
    }
}

__aicore__ inline void KernelReduceAll::ReduceAllBatch()
{
    LocalTensor<int8_t> xLocal = inQueueX_.DeQue<int8_t>();
    LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();

    int64_t fp16AlignLen = ((curTileSize_ + BLOCK_SIZE / sizeof(half) - 1) / (BLOCK_SIZE / sizeof(half))) * (BLOCK_SIZE / sizeof(half));

    LocalTensor<half> xFp16 = calcBuf_.Get<half>();
    LocalTensor<half> workBuf = xFp16[fp16AlignLen];

    Cast(xFp16, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(fp16AlignLen));

    Abs(xFp16, xFp16, static_cast<uint32_t>(fp16AlignLen));

    int64_t numBatches = curTileSize_ / reduceSize_;
    for (int64_t b = 0; b < numBatches; b++) {
        int64_t offset = b * reduceSize_;
        int64_t batchSize = reduceSize_;
        if (offset + batchSize > curTileSize_) {
            batchSize = curTileSize_ - offset;
        }

        float minVal = 65504.0f;  // FP16 最大值
        for (int64_t i = 0; i < batchSize; i++) {
            float val = static_cast<float>(xFp16.GetValue(offset + i));
            if (val < minVal) {
                minVal = val;
            }
        }

        int8_t result = static_cast<int8_t>(minVal);
        yLocal.SetValue(b, result);
    }

    outQueueY_.EnQue(yLocal);
    inQueueX_.FreeTensor(xLocal);
}

__aicore__ inline void KernelReduceAll::ReduceAllLargeSingle(int32_t tileIdx)
{
    LocalTensor<int8_t> xLocal = inQueueX_.DeQue<int8_t>();

    int64_t fp16AlignLen = ((curTileSize_ + BLOCK_SIZE / sizeof(half) - 1) / (BLOCK_SIZE / sizeof(half))) * (BLOCK_SIZE / sizeof(half));

    LocalTensor<half> xFp16 = calcBuf_.Get<half>();

    Cast(xFp16, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(fp16AlignLen));

    Abs(xFp16, xFp16, static_cast<uint32_t>(fp16AlignLen));

    float chunkMin = 65504.0f;
    for (int64_t i = 0; i < curTileSize_; i++) {
        float val = static_cast<float>(xFp16.GetValue(i));
        if (val < chunkMin) {
            chunkMin = val;
        }
    }

    if (chunkMin < partialMin_) {
        partialMin_ = chunkMin;
    }

    inQueueX_.FreeTensor(xLocal);

    // 检查是否完成一个完整的归约
    tileInReduceIdx_++;
    if (tileInReduceIdx_ >= numTilesPerReduce_) {
        LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();
        int8_t result = static_cast<int8_t>(partialMin_);
        yLocal.SetValue(0, result);
        outQueueY_.EnQue(yLocal);

        // 重置状态
        partialMin_ = 65504.0f;
        currentReduceIdx_++;
        tileInReduceIdx_ = 0;
    }
}


__aicore__ inline void KernelReduceAll::CopyOut(int32_t tileIdx)
{
    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::LARGE_SINGLE)) {
        // 只有完成一个归约时才输出
        if (tileInReduceIdx_ != 0) {
            return;
        }
    }

    // 根据访存模式分派
    if (memoryMode_ == static_cast<uint32_t>(ReduceAllMemoryMode::CONTIGUOUS)) {
        CopyOutContiguous(tileIdx);
    } else if (memoryMode_ == static_cast<uint32_t>(ReduceAllMemoryMode::STRIDED)) {
        CopyOutStrided(tileIdx);
    } else {
        CopyOutArbitrary(tileIdx);
    }
}

__aicore__ inline void KernelReduceAll::CopyOutContiguous(int32_t tileIdx)
{
    LocalTensor<int8_t> yLocal = outQueueY_.DeQue<int8_t>();

    int64_t outOffset;
    int64_t actualNum;

    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::BATCH)) {
        int64_t batchNum = curTileSize_ / reduceSize_;
        outOffset = static_cast<int64_t>(tileIdx) * tileBatchNum_;
        actualNum = batchNum;
    } else {
        outOffset = currentReduceIdx_ - 1;
        actualNum = 1;
    }

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(actualNum * sizeof(int8_t));  // 精确字节数
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(yGm_[outOffset], yLocal, copyParams);

    outQueueY_.FreeTensor(yLocal);
}

__aicore__ inline void KernelReduceAll::CopyOutStrided(int32_t tileIdx)
{
    CopyOutContiguous(tileIdx);   //输出总是连续的，直接复用连续模式
}

__aicore__ inline void KernelReduceAll::CopyOutArbitrary(int32_t tileIdx)
{
    CopyOutContiguous(tileIdx);   //输出总是连续的，直接复用连续模式
}

__aicore__ inline void KernelReduceAll::Process()
{
    for (int32_t i = 0; i < tileNum_; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsReduceAll

#endif // __REDUCE_ALL_H__
