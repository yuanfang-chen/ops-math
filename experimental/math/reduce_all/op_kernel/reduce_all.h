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
    int64_t outputSize_;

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
    int64_t dstStride_;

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
};

__aicore__ inline void KernelReduceAll::Init(
    GM_ADDR x, GM_ADDR y,
    const ReduceAllTilingData* tilingData)
{
    outerSize_ = tilingData->outerSize;
    reduceSize_ = tilingData->reduceSize;
    innerSize_ = tilingData->innerSize;
    outputSize_ = tilingData->outputSize;

    tileSize_ = tilingData->tileSize;
    tileNum_ = tilingData->tileNum;
    tailTileSize_ = tilingData->tailTileSize;

    memoryMode_ = tilingData->memoryMode;
    computeMode_ = tilingData->computeMode;
    blockCount_ = tilingData->blockCount;
    blockLen_ = tilingData->blockLen;
    srcStride_ = tilingData->srcStride;
    dstStride_ = tilingData->dstStride;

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
    // 输入起始位置：根据核心分配的输出元素计算
    int64_t inputOffset = coreOutputStart_ * reduceSize_;
    int64_t inputDataNum = coreOutputNum_ * reduceSize_;
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x) + inputOffset, inputDataNum);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y) + coreOutputStart_, coreOutputNum_);

    // 初始化 Buffer
    // 输入 buffer: tileSize × sizeof(int8)
    int64_t tileDataNumAlign = ((tileSize_ * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));
    pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileDataNumAlign * sizeof(int8_t));

    // 输出 buffer: tileBatchNum × sizeof(int8) (Batch 模式) 或 1 (LargeSingle 模式)
    int64_t outBufSize = tileBatchNum_;
    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::LARGE_SINGLE)) {
        outBufSize = 1;
    }
    int64_t outDataNumAlign = ((outBufSize * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));
    pipe_.InitBuffer(outQueueY_, BUFFER_NUM, outDataNumAlign * sizeof(int8_t));

    // 计算 buffer: tileSize × sizeof(half) × 2 (输入转换 + reduce 工作区)
    int64_t fp16AlignLen = ((tileSize_ + BLOCK_SIZE / sizeof(half) - 1) / (BLOCK_SIZE / sizeof(half))) * (BLOCK_SIZE / sizeof(half));
    int64_t calcBufSize = 2 * fp16AlignLen * sizeof(half);
    pipe_.InitBuffer(calcBuf_, calcBufSize);

    // 初始化 LargeSingle 模式状态
    partialMin_ = 65504.0f;  // FP16 最大值
    currentReduceIdx_ = 0;
    tileInReduceIdx_ = 0;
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
        // LargeSingle 模式: 计算在当前归约内的偏移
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

// ========== 连续访存模式 ==========
__aicore__ inline void KernelReduceAll::CopyInContiguous(int32_t tileIdx)
{
    int64_t copyLen = ((curTileSize_ * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));

    LocalTensor<int8_t> xLocal = inQueueX_.AllocTensor<int8_t>();
    DataCopy(xLocal, xGm_[curTileOffset_], static_cast<uint32_t>(copyLen));
    inQueueX_.EnQue(xLocal);
}

// ========== 跳步访存模式 ==========
__aicore__ inline void KernelReduceAll::CopyInStrided(int32_t tileIdx)
{
    LocalTensor<int8_t> xLocal = inQueueX_.AllocTensor<int8_t>();

    DataCopyParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(blockCount_);
    copyParams.blockLen = static_cast<uint16_t>(blockLen_ / BLOCK_SIZE);
    copyParams.srcStride = static_cast<uint16_t>(srcStride_ / BLOCK_SIZE);
    copyParams.dstStride = 0;

    DataCopy(xLocal, xGm_[curTileOffset_], copyParams);
    inQueueX_.EnQue(xLocal);
}

// ========== 任意访存模式 ==========
__aicore__ inline void KernelReduceAll::CopyInArbitrary(int32_t tileIdx)
{
    // 任意模式：逐元素拷贝（效率较低但灵活）
    // 简化处理：假设数据可以按连续方式加载
    CopyInContiguous(tileIdx);
}

__aicore__ inline void KernelReduceAll::Compute(int32_t tileIdx)
{
    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::BATCH)) {
        ReduceAllBatch();
    } else {
        ReduceAllLargeSingle(tileIdx);
    }
}

// ========== Batch 模式计算 ==========
__aicore__ inline void KernelReduceAll::ReduceAllBatch()
{
    LocalTensor<int8_t> xLocal = inQueueX_.DeQue<int8_t>();
    LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();

    // 计算对齐长度
    int64_t fp16AlignLen = ((curTileSize_ + BLOCK_SIZE / sizeof(half) - 1) / (BLOCK_SIZE / sizeof(half))) * (BLOCK_SIZE / sizeof(half));

    // 获取计算 Buffer
    LocalTensor<half> xFp16 = calcBuf_.Get<half>();
    LocalTensor<half> workBuf = xFp16[fp16AlignLen];

    // Step 1: int8 → float16
    Cast(xFp16, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(fp16AlignLen));

    // Step 2: 取绝对值 (确保 True=1, False=0 都为非负)
    Abs(xFp16, xFp16, static_cast<uint32_t>(fp16AlignLen));

    // Step 3: 对每个 batch 计算 reduce_min
    int64_t numBatches = curTileSize_ / reduceSize_;
    for (int64_t b = 0; b < numBatches; b++) {
        int64_t offset = b * reduceSize_;
        int64_t batchSize = reduceSize_;
        if (offset + batchSize > curTileSize_) {
            batchSize = curTileSize_ - offset;
        }

        // 计算最小值 (使用 float 避免 half 比较限制)
        float minVal = 65504.0f;  // FP16 最大值
        for (int64_t i = 0; i < batchSize; i++) {
            float val = static_cast<float>(xFp16.GetValue(offset + i));
            if (val < minVal) {
                minVal = val;
            }
        }

        // Step 4: 将结果转回 int8
        int8_t result = static_cast<int8_t>(minVal);
        yLocal.SetValue(b, result);
    }

    outQueueY_.EnQue(yLocal);
    inQueueX_.FreeTensor(xLocal);
}

// ========== LargeSingle 模式计算 ==========
__aicore__ inline void KernelReduceAll::ReduceAllLargeSingle(int32_t tileIdx)
{
    LocalTensor<int8_t> xLocal = inQueueX_.DeQue<int8_t>();

    // 计算对齐长度
    int64_t fp16AlignLen = ((curTileSize_ + BLOCK_SIZE / sizeof(half) - 1) / (BLOCK_SIZE / sizeof(half))) * (BLOCK_SIZE / sizeof(half));

    // 获取计算 Buffer
    LocalTensor<half> xFp16 = calcBuf_.Get<half>();

    // Step 1: int8 → float16
    Cast(xFp16, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(fp16AlignLen));

    // Step 2: 取绝对值
    Abs(xFp16, xFp16, static_cast<uint32_t>(fp16AlignLen));

    // Step 3: 计算当前 chunk 的最小值 (使用 float 避免 half 比较限制)
    float chunkMin = 65504.0f;
    for (int64_t i = 0; i < curTileSize_; i++) {
        float val = static_cast<float>(xFp16.GetValue(i));
        if (val < chunkMin) {
            chunkMin = val;
        }
    }

    // 更新部分最小值
    if (chunkMin < partialMin_) {
        partialMin_ = chunkMin;
    }

    inQueueX_.FreeTensor(xLocal);

    // 检查是否完成一个完整的归约
    tileInReduceIdx_++;
    if (tileInReduceIdx_ >= numTilesPerReduce_) {
        // 输出结果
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
    // Batch 模式每个 tile 都输出；LargeSingle 模式只在完成归约时输出
    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::LARGE_SINGLE)) {
        // 只有完成一个归约时才输出
        if (tileInReduceIdx_ != 0) {
            return;  // 还没完成当前归约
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

// ========== 连续访存模式输出 ==========
__aicore__ inline void KernelReduceAll::CopyOutContiguous(int32_t tileIdx)
{
    LocalTensor<int8_t> yLocal = outQueueY_.DeQue<int8_t>();

    int64_t outOffset;
    int64_t actualNum;  // 实际需要写入的元素数量

    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::BATCH)) {
        // Batch 模式：输出多个结果
        int64_t batchNum = curTileSize_ / reduceSize_;
        outOffset = tileIdx * tileBatchNum_;
        actualNum = batchNum;
    } else {
        // LargeSingle 模式：输出一个结果
        outOffset = currentReduceIdx_ - 1;  // currentReduceIdx_ 已经加1了
        actualNum = 1;
    }

    // 检查是否可以安全使用 DataCopy（需要满足 32B 对齐且不会越界）
    // 计算剩余输出空间
    int64_t remainingOutput = coreOutputNum_ - outOffset;
    int64_t copyLen = ((actualNum * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));

    if (copyLen <= remainingOutput) {
        // 有足够空间，可以使用 DataCopy
        DataCopy(yGm_[outOffset], yLocal, static_cast<uint32_t>(copyLen));
    } else {
        // 空间不足，逐个写入避免越界
        for (int64_t i = 0; i < actualNum; i++) {
            yGm_.SetValue(outOffset + i, yLocal.GetValue(i));
        }
    }

    outQueueY_.FreeTensor(yLocal);
}

// ========== 跳步访存模式输出 ==========
__aicore__ inline void KernelReduceAll::CopyOutStrided(int32_t tileIdx)
{
    LocalTensor<int8_t> yLocal = outQueueY_.DeQue<int8_t>();

    int64_t outOffset;
    int64_t actualNum;

    if (computeMode_ == static_cast<uint32_t>(ReduceAllComputeMode::BATCH)) {
        int64_t batchNum = curTileSize_ / reduceSize_;
        outOffset = tileIdx * tileBatchNum_;
        actualNum = batchNum;

        // 检查剩余输出空间
        int64_t remainingOutput = coreOutputNum_ - outOffset;
        int64_t copyLen = ((actualNum * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));

        if (copyLen <= remainingOutput && dstStride_ == 0) {
            // 有足够空间且无跳步，可以使用简单 DataCopy
            DataCopy(yGm_[outOffset], yLocal, static_cast<uint32_t>(copyLen));
        } else if (dstStride_ > 0) {
            // 跳步模式，逐个写入
            for (int64_t i = 0; i < actualNum; i++) {
                yGm_.SetValue(outOffset + i * (dstStride_ / sizeof(int8_t)), yLocal.GetValue(i));
            }
        } else {
            // 空间不足，逐个写入
            for (int64_t i = 0; i < actualNum; i++) {
                yGm_.SetValue(outOffset + i, yLocal.GetValue(i));
            }
        }
    } else {
        outOffset = currentReduceIdx_ - 1;
        // LargeSingle 模式：只写一个元素
        yGm_.SetValue(outOffset, yLocal.GetValue(0));
    }

    outQueueY_.FreeTensor(yLocal);
}

// ========== 任意访存模式输出 ==========
__aicore__ inline void KernelReduceAll::CopyOutArbitrary(int32_t tileIdx)
{
    // 简化处理：使用连续输出
    CopyOutContiguous(tileIdx);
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
