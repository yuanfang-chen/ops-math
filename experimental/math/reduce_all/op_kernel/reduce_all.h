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
    
    /**
     * @brief 一维索引转多维坐标
     */
    __aicore__ inline void IndexToCoords(int64_t index, const int64_t* shape, 
                                       int32_t ndim, int64_t* coords);
    
    /**
     * @brief 多维坐标转一维偏移
     */
    __aicore__ inline int64_t CoordsToOffset(const int64_t* coords, 
                                            const int64_t* strides, int32_t ndim);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<QuePosition::VECCALC> calcBuf_;

    GlobalTensor<int8_t> xGm_;
    GlobalTensor<int8_t> yGm_;

    // ========== 基础参数 ==========
    int64_t totalOutputElements_;
    int64_t reduceElements_;

    int64_t tileSize_;
    int64_t tileNum_;
    int64_t tailTileSize_;
    int64_t tileBatchNum_;

    // ========== 核心分配参数 ==========
    int64_t coreOutputStart_;
    int64_t coreOutputNum_;

    // ========== 跨 tile 状态 ==========
    float partialMin_;              // 当前部分最小值
    int64_t processedReduceCount_;  // 当前已处理的 reduce 元素数量

    // ========== 保留轴参数（用于计算 base_offset）==========
    int32_t keptAxisNum_;
    int64_t keptShape_[MAX_DIM_NUM];
    int64_t keptStrides_[MAX_DIM_NUM];

    // ========== 聚合轴参数（用于计算 relative_offset）==========
    int32_t reducedAxisNum_;
    int64_t reducedShape_[MAX_DIM_NUM];
    int64_t reducedStrides_[MAX_DIM_NUM];

    // ========== 当前 tile 状态 ==========
    int64_t curTileSize_;
};

__aicore__ inline void KernelReduceAll::Init(
    GM_ADDR x, GM_ADDR y,
    const ReduceAllTilingData* tilingData)
{
    totalOutputElements_ = tilingData->totalOutputElements;
    reduceElements_ = tilingData->reduceElements;

    tileSize_ = tilingData->tileSize;
    tileNum_ = tilingData->tileNum;
    tailTileSize_ = tilingData->tailTileSize;
    tileBatchNum_ = tilingData->tileBatchNum;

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
    int64_t totalInputNum = totalOutputElements_ * reduceElements_;
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), totalInputNum);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y) + coreOutputStart_, coreOutputNum_);

    // 初始化 buffer
    int64_t tileDataNumAlign = ((tileSize_ * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));
    pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileDataNumAlign * sizeof(int8_t));

    // 输出 buffer：每个 tile 最多输出 tileBatchNum 个结果
    int64_t outDataNumAlign = ((tileBatchNum_ * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE) * (BLOCK_SIZE / sizeof(int8_t));
    pipe_.InitBuffer(outQueueY_, BUFFER_NUM, outDataNumAlign * sizeof(int8_t));

    // 计算 buffer 布局: [xFp16] [reduceDst] [workBuf]
    // - xFp16: tileSize 个 half，用于存储转换后的数据
    // - reduceDst: 32B 对齐的小块，用于存储 ReduceMin 结果
    // - workBuf: ReduceMin 需要的临时空间，大小与 xFp16 相当
    int64_t fp16AlignLen = ((tileSize_ + BLOCK_SIZE / sizeof(half) - 1) / (BLOCK_SIZE / sizeof(half))) * (BLOCK_SIZE / sizeof(half));
    int64_t reduceDstLen = BLOCK_SIZE / sizeof(half);  // 16 个 half = 32B
    int64_t calcBufSize = (fp16AlignLen + reduceDstLen + fp16AlignLen) * sizeof(half);
    pipe_.InitBuffer(calcBuf_, calcBufSize);

    // 初始化跨 tile 状态
    partialMin_ = 65504.0f;  // FP16 最大值
    processedReduceCount_ = 0;

    // 复制轴参数
    keptAxisNum_ = tilingData->keptAxisNum;
    reducedAxisNum_ = tilingData->reducedAxisNum;
    for (int32_t i = 0; i < MAX_DIM_NUM; i++) {
        keptShape_[i] = tilingData->keptShape[i];
        keptStrides_[i] = tilingData->keptStrides[i];
        reducedShape_[i] = tilingData->reducedShape[i];
        reducedStrides_[i] = tilingData->reducedStrides[i];
    }
}

/**
 * @brief 一维索引转多维坐标 
 */
__aicore__ inline void KernelReduceAll::IndexToCoords(
    int64_t index, const int64_t* shape, int32_t ndim, int64_t* coords)
{
    for (int32_t d = ndim - 1; d >= 0; --d) {
        coords[d] = index % shape[d];
        index /= shape[d];
    }
}

/**
 * @brief 多维坐标转一维偏移
 */
__aicore__ inline int64_t KernelReduceAll::CoordsToOffset(
    const int64_t* coords, const int64_t* strides, int32_t ndim)
{
    int64_t offset = 0;
    for (int32_t i = 0; i < ndim; ++i) {
        offset += coords[i] * strides[i];
    }
    return offset;
}

__aicore__ inline void KernelReduceAll::CopyIn(int32_t tileIdx)
{
    LocalTensor<int8_t> xLocal = inQueueX_.AllocTensor<int8_t>();

    if (reduceElements_ <= tileSize_) {
        // ========== 正常情况：一个 tile 处理多个完整聚合 ==========
        // 计算当前 tile 实际大小
        if (tileIdx == tileNum_ - 1) {
            curTileSize_ = tailTileSize_;
        } else {
            curTileSize_ = tileSize_;
        }

        int64_t numBatches = curTileSize_ / reduceElements_;
        int64_t localIdx = 0;

        // 外层循环：遍历每个输出元素（一次聚合）
        for (int64_t i = 0; i < numBatches; i++) {
            // 计算全局输出索引
            int64_t globalOutputIdx = coreOutputStart_ + 
                                      static_cast<int64_t>(tileIdx) * tileBatchNum_ + i;

            // 计算第 i 个输出元素的保留轴坐标 
            int64_t keptCoords[MAX_DIM_NUM] = {0};
            IndexToCoords(globalOutputIdx, keptShape_, keptAxisNum_, keptCoords);

            // 计算 base_offset (unravel_index)
            int64_t baseOffset = CoordsToOffset(keptCoords, keptStrides_, keptAxisNum_);

            // 内层循环：遍历本次聚合的每个元素
            for (int64_t j = 0; j < reduceElements_; j++) {
                // 计算聚合轴坐标 (ravel_index)
                int64_t reducedCoords[MAX_DIM_NUM] = {0};
                IndexToCoords(j, reducedShape_, reducedAxisNum_, reducedCoords);

                // 计算 relative_offset (unravel_index)
                int64_t relativeOffset = CoordsToOffset(reducedCoords, reducedStrides_, reducedAxisNum_);

                // 使用 base_offset + relative_offset 访问 GM
                int64_t gmOffset = baseOffset + relativeOffset;
                int8_t val = xGm_.GetValue(gmOffset);
                xLocal.SetValue(localIdx++, val);
            }
        }
    } else {
        // ========== 大 reduce 情况：多个 tile 处理一个聚合 ==========
        int64_t tilesPerOutput = (reduceElements_ + tileSize_ - 1) / tileSize_;
        int64_t localOutputIdx = tileIdx / tilesPerOutput;
        int64_t tileInOutput = tileIdx % tilesPerOutput;
        int64_t reduceStart = tileInOutput * tileSize_;

        // 计算当前 tile 实际大小
        if (tileInOutput == tilesPerOutput - 1) {
            curTileSize_ = tailTileSize_;
        } else {
            curTileSize_ = tileSize_;
        }

        // 计算全局输出索引
        int64_t globalOutputIdx = coreOutputStart_ + localOutputIdx;

        // 计算保留轴坐标 (ravel_index)
        int64_t keptCoords[MAX_DIM_NUM] = {0};
        IndexToCoords(globalOutputIdx, keptShape_, keptAxisNum_, keptCoords);

        // 计算 base_offset (unravel_index)
        int64_t baseOffset = CoordsToOffset(keptCoords, keptStrides_, keptAxisNum_);

        // 遍历当前 tile 对应的聚合元素
        for (int64_t i = 0; i < curTileSize_; i++) {
            int64_t j = reduceStart + i;

            // 计算聚合轴坐标 (ravel_index)
            int64_t reducedCoords[MAX_DIM_NUM] = {0};
            IndexToCoords(j, reducedShape_, reducedAxisNum_, reducedCoords);

            // 计算 relative_offset (unravel_index)
            int64_t relativeOffset = CoordsToOffset(reducedCoords, reducedStrides_, reducedAxisNum_);

            // 使用 base_offset + relative_offset 访问 GM
            int64_t gmOffset = baseOffset + relativeOffset;
            int8_t val = xGm_.GetValue(gmOffset);
            xLocal.SetValue(i, val);
        }
    }

    inQueueX_.EnQue(xLocal);
}

__aicore__ inline void KernelReduceAll::Compute(int32_t tileIdx)
{
    LocalTensor<int8_t> xLocal = inQueueX_.DeQue<int8_t>();

    // 准备计算 buffer
    // calcBuf_ 布局: [xFp16 (fp16AlignLen)] [reduceDst (BLOCK_SIZE/sizeof(half))] [workBuf (剩余空间)]
    int64_t fp16AlignLen = ((curTileSize_ + BLOCK_SIZE / sizeof(half) - 1) / (BLOCK_SIZE / sizeof(half))) * (BLOCK_SIZE / sizeof(half));
    int64_t reduceDstLen = BLOCK_SIZE / sizeof(half);  // ReduceMin 结果只需要几个元素，对齐到 32B
    
    LocalTensor<half> xFp16 = calcBuf_.Get<half>();
    LocalTensor<half> reduceDst = calcBuf_.Get<half>(fp16AlignLen);
    LocalTensor<half> workBuf = calcBuf_.Get<half>(fp16AlignLen + reduceDstLen);

    // int8 -> float16
    Cast(xFp16, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(fp16AlignLen));

    // 取绝对值
    Abs(xFp16, xFp16, static_cast<uint32_t>(fp16AlignLen));

    if (reduceElements_ <= tileSize_) {
        // ========== 正常情况：一个 tile 处理多个完整聚合 ==========
        LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();

        int64_t actualBatchNum = curTileSize_ / reduceElements_;

        for (int64_t b = 0; b < actualBatchNum; b++) {
            int64_t offset = b * reduceElements_;

            // 创建子 tensor 视图，从 offset 开始
            LocalTensor<half> batchData = xFp16[offset];
            
            // ReduceMin: 对整块数据求全局最小值
            // 参数: dst, src, workBuf, srcLen
            // dst 和 workBuf 必须是不同的空间
            ReduceMin(reduceDst, batchData, workBuf, static_cast<int32_t>(reduceElements_));
            half minVal = reduceDst.GetValue(0);

            int8_t result = static_cast<int8_t>(minVal);
            yLocal.SetValue(b, result);
        }

        outQueueY_.EnQue(yLocal);
    } else {
        // ========== 大 reduce 情况：维护跨 tile 的 partial result ==========
        // 使用 ReduceMin 计算当前 tile 的全局最小值
        ReduceMin(reduceDst, xFp16, workBuf, static_cast<int32_t>(curTileSize_));
        float chunkMin = static_cast<float>(reduceDst.GetValue(0));

        // 更新 partial result
        if (chunkMin < partialMin_) {
            partialMin_ = chunkMin;
        }
        processedReduceCount_ += curTileSize_;

        // 检查是否完成一个完整的聚合
        if (processedReduceCount_ >= reduceElements_) {
            LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();
            int8_t result = static_cast<int8_t>(partialMin_);
            yLocal.SetValue(0, result);
            outQueueY_.EnQue(yLocal);

            // 重置状态
            partialMin_ = 65504.0f;
            processedReduceCount_ = 0;
        }
    }

    inQueueX_.FreeTensor(xLocal);
}

__aicore__ inline void KernelReduceAll::CopyOut(int32_t tileIdx)
{
    if (reduceElements_ > tileSize_) {
        // 大 reduce 情况：只有完成一个聚合时才输出
        if (processedReduceCount_ != 0) {
            // 还没完成当前聚合，不输出
            return;
        }
    }

    LocalTensor<int8_t> yLocal = outQueueY_.DeQue<int8_t>();

    int64_t outOffset;
    int64_t actualNum;

    if (reduceElements_ <= tileSize_) {
        // 正常情况
        int64_t batchNum = curTileSize_ / reduceElements_;
        outOffset = static_cast<int64_t>(tileIdx) * tileBatchNum_;
        actualNum = batchNum;
    } else {
        // 大 reduce 情况：刚完成一个聚合
        int64_t tilesPerOutput = (reduceElements_ + tileSize_ - 1) / tileSize_;
        int64_t localOutputIdx = tileIdx / tilesPerOutput;
        outOffset = localOutputIdx;
        actualNum = 1;
    }

    // 使用 DataCopyPad 处理非对齐情况
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(actualNum * sizeof(int8_t));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(yGm_[outOffset], yLocal, copyParams);

    outQueueY_.FreeTensor(yLocal);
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
