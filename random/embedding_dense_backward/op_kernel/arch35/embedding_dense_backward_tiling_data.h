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
 * \file embedding_dense_backward_tiling_data.h
 * \brief embedding_dense_backward tiling data struct
 */

#ifndef EMBEDDING_DENSE_BACKWARD_TILING_DATA_H
#define EMBEDDING_DENSE_BACKWARD_TILING_DATA_H

struct EmbeddingDenseBackwardTilingData {
    int32_t needCoreNum = 0;        // 需要的核数
    int32_t numIndices = 0;         // 索引数量 (num_indices)
    int32_t embeddingDim = 0;       // 特征维度 (embedding_dim)
    int32_t numWeights = 0;         // 权重行数 (num_weights)
    int32_t paddingIdx = -1;        // 需要跳过的索引 (-1 表示不跳过)
    int32_t perCoreFeatures = 0;    // 每个核处理的特征维度
    int32_t lastCoreFeatures = 0;   // 尾核处理的特征维度
    int32_t threadNum = 1024;       // 线程数
};

#endif // EMBEDDING_DENSE_BACKWARD_TILING_DATA_H
