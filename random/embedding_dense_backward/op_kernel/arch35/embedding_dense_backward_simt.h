/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_dense_backward_simt.h
 * \brief embedding_dense_backward SIMT kernel implementation
 */

#ifndef EMBEDDING_DENSE_BACKWARD_SIMT_H
#define EMBEDDING_DENSE_BACKWARD_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "embedding_dense_backward_tiling_data.h"
#include "embedding_dense_backward_tiling_key.h"

namespace NsEmbeddingDenseBackward {

using namespace AscendC;

constexpr int32_t FEATURES_PER_THREAD = 1;
constexpr int32_t BLOCK_SIZE_X = 32;  // 特征维度并行
constexpr int32_t BLOCK_SIZE_Y = 32;  // 索引批次并行

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(1024)
inline void EmbeddingDenseBackwardSimtKernel(
    int32_t coreId,
    int32_t needCoreNum,
    int32_t numIndices,
    int32_t embeddingDim,
    int32_t numWeights,
    int32_t paddingIdx,
    int32_t perCoreFeatures,
    __gm__ T* grad_gm,
    __gm__ int32_t* indices_gm,
    __gm__ T* grad_weight_gm)
{
    // 获取线程信息
    int32_t tid = static_cast<int32_t>(Simt::GetThreadIdx());
    int32_t threadX = tid % BLOCK_SIZE_X;  // 特征维度索引
    int32_t threadY = tid / BLOCK_SIZE_X;  // 索引批次索引

    // 计算该核负责的特征维度范围
    int32_t featureStart = coreId * perCoreFeatures;
    int32_t featureEnd = (coreId == needCoreNum - 1) ? 
                          embeddingDim : (featureStart + perCoreFeatures);
    int32_t featureIdx = featureStart + threadX;

    // 检查特征维度是否有效
    if (featureIdx >= featureEnd || featureIdx >= embeddingDim) {
        return;
    }

    // 遍历所有索引，按 BLOCK_SIZE_Y 个一批
    for (int32_t batchIdx = threadY; batchIdx < numIndices; batchIdx += BLOCK_SIZE_Y) {
        int32_t dstRow = indices_gm[batchIdx];

        // 跳过 padding_idx 和越界索引
        if (dstRow == paddingIdx || dstRow < 0 || dstRow >= numWeights) {
            continue;
        }

        // 确定性关键：检查是否为该目标行的第一个索引
        // 串行检查：从 0 开始找到第一个相同目标行的索引
        bool isFirstOccurrence = true;
        for (int32_t prevIdx = 0; prevIdx < batchIdx; prevIdx++) {
            if (indices_gm[prevIdx] == dstRow) {
                isFirstOccurrence = false;
                break;
            }
        }

        if (isFirstOccurrence) {
            // 该线程是领导者，累加所有相同目标行的梯度
            float accumulated = static_cast<float>(grad_gm[batchIdx * embeddingDim + featureIdx]);

            // 串行累加后续相同目标行的梯度
            for (int32_t nextIdx = batchIdx + 1; nextIdx < numIndices; nextIdx++) {
                if (indices_gm[nextIdx] == dstRow) {
                    accumulated += static_cast<float>(grad_gm[nextIdx * embeddingDim + featureIdx]);
                }
            }

            // 写入全局内存（使用 += 操作进行累加）
            // 注意：这里需要先读取现有值再累加
            float existingVal = static_cast<float>(grad_weight_gm[dstRow * embeddingDim + featureIdx]);
            grad_weight_gm[dstRow * embeddingDim + featureIdx] = static_cast<T>(existingVal + accumulated);
        }
    }
}

template <typename T>
__aicore__ inline void Process(
    GM_ADDR grad,
    GM_ADDR indices,
    GM_ADDR grad_weight,
    const EmbeddingDenseBackwardTilingData* tilingData)
{
    int32_t coreId = static_cast<int32_t>(GetBlockIdx());
    
    __gm__ T* grad_gm = (__gm__ T*)grad;
    __gm__ int32_t* indices_gm = (__gm__ int32_t*)indices;
    __gm__ T* grad_weight_gm = (__gm__ T*)grad_weight;

    int32_t needCoreNum = tilingData->needCoreNum;
    int32_t numIndices = tilingData->numIndices;
    int32_t embeddingDim = tilingData->embeddingDim;
    int32_t numWeights = tilingData->numWeights;
    int32_t paddingIdx = tilingData->paddingIdx;
    int32_t perCoreFeatures = tilingData->perCoreFeatures;
    int32_t threadNum = tilingData->threadNum;

    // 启动 SIMT kernel
    AscendC::Simt::VF_CALL<EmbeddingDenseBackwardSimtKernel<T>>(
        AscendC::Simt::Dim3(threadNum),
        coreId, needCoreNum, numIndices, embeddingDim, numWeights,
        paddingIdx, perCoreFeatures, grad_gm, indices_gm, grad_weight_gm);
}

} // namespace NsEmbeddingDenseBackward

#endif // EMBEDDING_DENSE_BACKWARD_SIMT_H
