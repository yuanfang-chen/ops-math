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
constexpr int32_t HALF_BLOCK_LEN = BLOCK_SIZE / sizeof(half);
constexpr uint32_t REDUCE_DST_SIZE = 32U;      // 存放聚合结果


/**
 * @brief ReduceAll 算子 Kernel 类
 */
class KernelReduceAll {
public:
    __aicore__ inline KernelReduceAll() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR axes, GM_ADDR y,
                                 const ReduceAllTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t tileIdx);
    __aicore__ inline void CopyInVector(int32_t tileIdx);
    __aicore__ inline void Compute(int32_t tileIdx);
    __aicore__ inline void ComputeVector(int32_t tileIdx);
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
    int64_t reduceElementsAlign_;

    int64_t tileSize_;
    int64_t tileNum_;
    int64_t tailTileSize_;
    int64_t tileBatchNum_;
    bool isLargeReduceMode_;

    // ========== 核心分配参数 ==========
    int64_t coreOutputStart_;
    int64_t coreOutputNum_;

    // ========== 跨 tile 状态 ==========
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

    // ========== 已处理输出元素数量（相对于 coreOutputStart_）==========
    // 用于 CopyIn 计算输入地址：globalOutputIdx = coreOutputStart_ + processedOutputCount_
    // 用于 CopyOut 计算输出偏移：outOffset = processedOutputCount_
    int64_t processedOutputCount_;
};

__aicore__ inline void KernelReduceAll::Init(
    GM_ADDR x, GM_ADDR axes, GM_ADDR y,
    const ReduceAllTilingData* tilingData)
{
    totalOutputElements_ = tilingData->totalOutputElements;
    reduceElements_ = tilingData->reduceElements;
    reduceElementsAlign_ = (reduceElements_ + HALF_BLOCK_LEN - 1) / HALF_BLOCK_LEN * HALF_BLOCK_LEN;

    tileSize_ = tilingData->tileSize;

    tileBatchNum_ = tilingData->tileBatchNum;
    isLargeReduceMode_ = (tileBatchNum_ < 2); // 计算模式

    // 计算当前核心的输出范围，并选取对应的 tile 参数
    int64_t blockIdx = GetBlockIdx();
    int64_t coreOutputNum = tilingData->coreOutputNum;
    int64_t tailCoreNum = tilingData->tailCoreNum;
    

    if (blockIdx < tailCoreNum) {
        // 大核：多处理一个输出元素
        coreOutputNum_ = coreOutputNum + 1;
        coreOutputStart_ = blockIdx * coreOutputNum_;
        tileNum_ = tilingData->bigCoreTileNum;
        tailTileSize_ = tilingData->bigCoreTailTileSize;
    } else {
        // 小核
        coreOutputNum_ = coreOutputNum;
        coreOutputStart_ = tailCoreNum * (coreOutputNum + 1) +
                          (blockIdx - tailCoreNum) * coreOutputNum;
        tileNum_ = tilingData->tileNum;
        tailTileSize_ = tilingData->tailTileSize;
    }

    // 设置 GM tensor
    int64_t totalInputNum = totalOutputElements_ * reduceElements_;
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), totalInputNum);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y) + coreOutputStart_, coreOutputNum_);

    // 初始化 buffer
    pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileSize_ * sizeof(int8_t));

    // 输出 buffer：每个 tile 最多输出 tileBatchNum 个结果
    pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileBatchNum_ * sizeof(int8_t));

    pipe_.InitBuffer(calcBuf_, tileSize_ * sizeof(half) + REDUCE_DST_SIZE);

    // 初始化跨 tile 状态
    processedReduceCount_ = 0;

    // 初始化已处理输出计数
    processedOutputCount_ = 0;

    // 复制轴参数
    keptAxisNum_ = tilingData->keptAxisNum;
    reducedAxisNum_ = tilingData->reducedAxisNum;
    for (int32_t i = 0; i < MAX_DIM_NUM; i++) {
        keptShape_[i] = tilingData->keptShape[i];
        keptStrides_[i] = tilingData->keptStrides[i];
        reducedShape_[i] = tilingData->reducedShape[i];
        reducedStrides_[i] = tilingData->reducedStrides[i];
    }

    // 把这个核心的 分配 情况 都打印出来
    if (blockIdx == 0 || blockIdx == 39) {
        printf("本次规约核心分配情况: \n");
        printf("当前blockIdx: %ld\n", blockIdx);
        printf("当前tileSize: %ld\n", tileSize_);
        printf("当前tileNum: %ld\n", tileNum_);
        printf("当前tailCoreNum: %ld\n", tailCoreNum);
        printf("当前tailTileSize: %ld\n", tailTileSize_);
        printf("当前tileBatchNum: %ld\n", tileBatchNum_);
        printf("当前coreOutputNum: %ld\n", coreOutputNum_);
        printf("当前coreOutputStart: %ld\n", coreOutputStart_);
        printf("当前processedOutputCount: %ld\n", processedOutputCount_);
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

    if (!isLargeReduceMode_) {
        // ========== 正常情况：一个 tile 处理多个完整聚合 ==========
        // 计算当前 tile 实际大小
        if (tileIdx == tileNum_ - 1) {
            curTileSize_ = tailTileSize_;
        } else {
            curTileSize_ = tileSize_;
        }

        int64_t curBatchNum = curTileSize_ / reduceElements_;
        int64_t localIdx = 0;

        // 外层循环：遍历每个输出元素（一次聚合）
        for (int64_t i = 0; i < curBatchNum; i++) {
            // 计算全局输出索引：基于 coreOutputStart_ + 已处理数量 + 当前循环索引
            int64_t globalOutputIdx = coreOutputStart_ + processedOutputCount_ + i;

            // 计算第 i 个输出元素的保留轴坐标 
            int64_t keptCoords[MAX_DIM_NUM] = {0};
            IndexToCoords(globalOutputIdx, keptShape_, keptAxisNum_, keptCoords);
            // printf("本次规约保留轴坐标: %ld, %ld, %ld\n", keptCoords[0], keptCoords[1], keptCoords[2]);

            // 计算 base_offset (unravel_index)
            int64_t baseOffset = CoordsToOffset(keptCoords, keptStrides_, keptAxisNum_);
            // printf("本次规约baseOffset: %ld\n", baseOffset);

            // 内层循环：遍历本次聚合的每个元素
            for (int64_t j = 0; j < reduceElements_; j++) {
                // 计算聚合轴坐标 (ravel_index)
                int64_t reducedCoords[MAX_DIM_NUM] = {0};
                IndexToCoords(j, reducedShape_, reducedAxisNum_, reducedCoords);
                // printf("本次规约聚合轴坐标: %ld, %ld, %ld\n", reducedCoords[0], reducedCoords[1], reducedCoords[2]);
                // 计算 relative_offset (unravel_index)
                int64_t relativeOffset = CoordsToOffset(reducedCoords, reducedStrides_, reducedAxisNum_);
                // printf("本次规约relativeOffset: %ld\n", relativeOffset);
                // 使用 base_offset + relative_offset 访问 GM
                int64_t gmOffset = baseOffset + relativeOffset;
                int8_t val = xGm_.GetValue(gmOffset);
                xLocal.SetValue(localIdx++, val);
            }
        }
    } else {
        // ========== 大 reduce 情况：多个 tile 处理一个聚合 ==========
        int64_t tilesPerOutput = (reduceElements_ + tileSize_ - 1) / tileSize_;
        int64_t tileInOutput = tileIdx % tilesPerOutput;
        int64_t reduceStart = tileInOutput * tileSize_;

        // 计算当前 tile 实际大小
        if (tileInOutput == tilesPerOutput - 1) {
            curTileSize_ = tailTileSize_;
        } else {
            curTileSize_ = tileSize_;
        }

        // 计算全局输出索引：使用统一的 processedOutputCount_
        // 在大 reduce 情况下，processedOutputCount_ 表示当前正在处理的输出元素索引
        int64_t globalOutputIdx = coreOutputStart_ + processedOutputCount_;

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


__aicore__ inline void KernelReduceAll::CopyInVector(int32_t tileIdx)
{
    LocalTensor<int8_t> xLocal = inQueueX_.AllocTensor<int8_t>();

    if (!isLargeReduceMode_) {
        // ========== 正常情况：一个 tile 处理多个完整聚合 ==========
        // 计算当前 tile 实际大小
        if (tileIdx == tileNum_ - 1) {
            curTileSize_ = tailTileSize_;
        } else {
            curTileSize_ = tileSize_;
        }

        int64_t curBatchNum = curTileSize_ / reduceElementsAlign_;
        int64_t localIdx = 0;

        // 外层循环：遍历每个输出元素（一次聚合）
        for (int64_t i = 0; i < curBatchNum; i++) {
            // 计算全局输出索引：基于 coreOutputStart_ + 已处理数量 + 当前循环索引
            int64_t globalOutputIdx = coreOutputStart_ + processedOutputCount_ + i;

            // 计算第 i 个输出元素的保留轴坐标 
            int64_t keptCoords[MAX_DIM_NUM] = {0};
            IndexToCoords(globalOutputIdx, keptShape_, keptAxisNum_, keptCoords);

            // 计算 base_offset (unravel_index)
            int64_t baseOffset = CoordsToOffset(keptCoords, keptStrides_, keptAxisNum_);

            // 内层循环：遍历本次聚合的每个元素
            for (int64_t j = 0; j < reduceElementsAlign_; j++) {
                if (j >= reduceElements_){
                    xLocal.SetValue(localIdx++, 1);  // pad
                    continue;
                }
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
        int64_t tileInOutput = tileIdx % tilesPerOutput;
        int64_t reduceStart = tileInOutput * tileSize_;

        // 计算当前 tile 实际大小
        if (tileInOutput == tilesPerOutput - 1) {
            curTileSize_ = tailTileSize_;
        } else {
            curTileSize_ = tileSize_;
        }

        // 计算全局输出索引：使用统一的 processedOutputCount_
        // 在大 reduce 情况下，processedOutputCount_ 表示当前正在处理的输出元素索引
        int64_t globalOutputIdx = coreOutputStart_ + processedOutputCount_;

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
    LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();
    // printf("本次规约向量tileIdx: %d, curTileSize: %ld, tileSize: %ld\n", tileIdx, curTileSize_, tileSize_);
    // DumpTensor(xLocal, static_cast<uint32_t>(tileIdx), static_cast<uint32_t>(curTileSize_));

    if (tileBatchNum_ > 1) {
        // ========== 正常情况：一个 tile 处理多个完整聚合 ==========

        int64_t actualBatchNum = curTileSize_ / reduceElements_;

        for (int64_t b = 0; b < actualBatchNum; b++) {
            int64_t offset = b * reduceElementsAlign_;

            // 标量计算：遍历检查是否所有元素都非零
            int8_t allTrue = 1;
            for (int64_t j = 0; j < reduceElementsAlign_; j++) {
                int8_t val = xLocal.GetValue(offset + j);
                if (val == 0) {
                    allTrue = 0;
                    break;  // 发现 false，提前退出
                }
            }

            yLocal.SetValue(b, allTrue);
        }

        outQueueY_.EnQue(yLocal);
    } else {
        // ========== 大 reduce 情况：维护跨 tile 的 partial result ==========
        // 标量计算：遍历当前 tile 检查是否有 false
        // 只有当前还是 true 时才需要继续检查
        for (int64_t i = 0; i < curTileSize_; i++) {
            int8_t val = xLocal.GetValue(i);
            if (val == 0) {
                yLocal.SetValue(0, 0);
                outQueueY_.EnQue(yLocal);
                break;  // 已经是 false，无需继续检查
            }
        }
        processedReduceCount_ += curTileSize_;

        // 检查是否完成一个完整的聚合
        if (processedReduceCount_ >= reduceElements_) {
            LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();
            yLocal.SetValue(0, 1);
            outQueueY_.EnQue(yLocal);
            processedReduceCount_ = 0;
        }
    }
    inQueueX_.FreeTensor(xLocal);
}

__aicore__ inline void KernelReduceAll::ComputeVector(int32_t tileIdx)
{
    LocalTensor<int8_t> xLocal = inQueueX_.DeQue<int8_t>();
    LocalTensor<half> workBuf = calcBuf_.Get<half>();
    LocalTensor<half> reduceDst = calcBuf_.Get<half>(tileSize_);

    // int8 -> half -> abs
    Cast(workBuf, xLocal, RoundMode::CAST_NONE, tileSize_);
    Abs(workBuf, workBuf, tileSize_);

    // ===== 正常情况：一个 tile 处理多个完整聚合 =====
    if (!isLargeReduceMode_) {
        LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();

        int64_t curBatchNum = curTileSize_ / reduceElementsAlign_;

        for (int64_t b = 0; b < curBatchNum; b++) {
            int64_t offset = b * reduceElementsAlign_;

            // 这里的切片写法依赖 AscendC Tensor API，保持你原样
            LocalTensor<half> src = workBuf[offset];

            ReduceMin(reduceDst, src, src, reduceElements_, false);

            PipeBarrier<PIPE_V>();
            float minVal = reduceDst.GetValue(0);

            int8_t res = (minVal > 0.5f) ? 1 : 0;
            yLocal.SetValue(b, res);
        }

        outQueueY_.EnQue(yLocal);
        inQueueX_.FreeTensor(xLocal);
        return;
    }

    // ===== 大 reduce 情况：多个 tile 合成一个输出 =====
    ReduceMin(reduceDst, workBuf, workBuf, curTileSize_, false);

    PipeBarrier<PIPE_V>();
    float minVal = reduceDst.GetValue(0);

    processedReduceCount_ += curTileSize_;

    bool done = false;
    int8_t outVal = 1;

    // 只要遇到0就聚合结束
    if (minVal == 0.0f) {
        outVal = 0;
        done = true;
    }

    // 或者循环完就结束
    if (!done && processedReduceCount_ >= reduceElements_) {
        outVal = 1;
        done = true;
    }

    if (done) {
        LocalTensor<int8_t> yLocal = outQueueY_.AllocTensor<int8_t>();
        yLocal.SetValue(0, outVal);
        outQueueY_.EnQue(yLocal);

        // 关键：复位，让 CopyOut 在本 tile 之后可以写回
        processedReduceCount_ = 0;
    }

    // 关键：无论是否 done，都必须释放 xLocal，避免队列耗尽卡死
    inQueueX_.FreeTensor(xLocal);
}

__aicore__ inline void KernelReduceAll::CopyOut(int32_t tileIdx)
{
    if (isLargeReduceMode_) {
        // 大 reduce 情况：只有完成一个聚合时才输出
        if (processedReduceCount_ != 0) {
            // 还没完成当前聚合，不输出
            return;
        }
    }

    LocalTensor<int8_t> yLocal = outQueueY_.DeQue<int8_t>();

    int64_t actualNum;

    if (!isLargeReduceMode_) {
        // 正常情况
        actualNum = curTileSize_ / reduceElementsAlign_;
    } else {
        // 大 reduce 情况：刚完成一个聚合
        actualNum = 1;
    }

    // 使用统一的已处理输出计数作为输出偏移
    int64_t outOffset = processedOutputCount_;
    processedOutputCount_ += actualNum;

    // 使用 DataCopyPad 处理非对齐情况
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(actualNum * sizeof(int8_t));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    // 打印输出结果用于调试
    // printf("本次规约tileIdx: %d, 结果是: \n", tileIdx);
    // DumpTensor(yLocal, static_cast<uint32_t>(tileIdx), static_cast<uint32_t>(actualNum));

    DataCopyPad(yGm_[outOffset], yLocal, copyParams);
    // outQueueY_.EnQue(yLocal);
    // yLocal = outQueueY_.DeQue<int8_t>();

    outQueueY_.FreeTensor(yLocal);
}

__aicore__ inline void KernelReduceAll::Process()
{
    for (int32_t i = 0; i < tileNum_; i++) {
        // CopyIn(i);
        CopyInVector(i);
        // Compute(i);
        ComputeVector(i);
        CopyOut(i);
    }
}

} // namespace NsReduceAll

#endif // __REDUCE_ALL_H__
