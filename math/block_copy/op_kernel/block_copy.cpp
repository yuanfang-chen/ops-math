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
 * \file block_copy.cpp
 * \brief
 */

#include "block_copy.h"

using namespace AscendC;

#define TILING_KEY_KV_8BITS 100000000
#define TILING_KEY_KV_16BITS 200000000


inline __aicore__ void InitTilingData(const __gm__ uint8_t *p_tilingdata,
                                      BlockCopyTilingData *tilingdata)
{
    tilingdata->blockCount = (*(const __gm__ uint32_t *)(p_tilingdata + 0));
    tilingdata->blockSize = (*(const __gm__ uint32_t *)(p_tilingdata + 4));
    tilingdata->numHead = (*(const __gm__ uint32_t *)(p_tilingdata + 8));
    tilingdata->headSizeK = (*(const __gm__ uint32_t *)(p_tilingdata + 12));
    tilingdata->headSizeV = (*(const __gm__ uint32_t *)(p_tilingdata + 16));
    tilingdata->sourceCount = (*(const __gm__ uint32_t *)(p_tilingdata + 20));
    tilingdata->destinationCount = (*(const __gm__ uint32_t *)(p_tilingdata + 24));
    tilingdata->typeByte = (*(const __gm__ uint32_t *)(p_tilingdata + 28));
    tilingdata->blockDim = (*(const __gm__ uint32_t *)(p_tilingdata + 32));
    tilingdata->perCoreCopyCount = (*(const __gm__ uint32_t *)(p_tilingdata + 36));
    tilingdata->tailCoreCopyCount = (*(const __gm__ uint32_t *)(p_tilingdata + 40));
}

__global__ __aicore__ void block_copy(GM_ADDR kCache, GM_ADDR vCache, GM_ADDR srcBlockIndices, GM_ADDR dstBlockIndices, GM_ADDR cumSum, GM_ADDR out_kCache, GM_ADDR out_vCache, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(BlockCopyTilingData);
    // GET_TILING_DATA_WITH_STRUCT(BlockCopyTilingData, tilingData, tiling);
    BlockCopyTilingData tilingData;
    InitTilingData(tiling, &(tilingData));

    TPipe pipe;
    // 场景1
    if (TILING_KEY_IS(TILING_KEY_KV_8BITS)) {
        NsBlockCopy::BlockCopy<int8_t> op; // 算子kernel实例获取
        op.Init(kCache, vCache, srcBlockIndices, dstBlockIndices, cumSum, &tilingData, &pipe);
        op.Process();
    }

    // 场景2
    if (TILING_KEY_IS(TILING_KEY_KV_16BITS)) {
        NsBlockCopy::BlockCopy<half> op; // 算子kernel实例获取
        op.Init(kCache, vCache, srcBlockIndices, dstBlockIndices, cumSum, &tilingData, &pipe);
        op.Process();
    }
}
