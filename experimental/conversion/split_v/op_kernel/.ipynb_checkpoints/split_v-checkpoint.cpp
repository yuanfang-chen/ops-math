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
 * \file split_v.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "arch32/split_v_kernel_common.h"
#include "arch32/split_v_single_split_copy.h"
#include "arch32/split_v_contiguous_partition.h"
#include "arch32/split_v_rowwise_multisubmode.h"
#include "arch32/split_v_fp16_prefix_optimized.h"
#include "arch32/split_v_single_row_multisplit.h"
#include "arch32/split_v_same_length_transpose.h"
#include "arch32/split_v_mode2.h"

#include <type_traits>

using namespace AscendC;

template <typename Op>
__aicore__ inline void LaunchSplitV(GM_ADDR x, GM_ADDR y, SplitVTilingData* tilingData, TPipe* pipe)
{
    Op op;
    op.Init(x, y, tilingData, pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void split_v(GM_ADDR x, GM_ADDR sizeSplits, GM_ADDR splitDim, GM_ADDR y,
    GM_ADDR workSpace, GM_ADDR tiling)
{
    // (void *)workspace;
    REGISTER_TILING_DEFAULT(SplitVTilingData);
    GET_TILING_DATA_WITH_STRUCT(SplitVTilingData, tilingData, tiling);
    TPipe pipe;

   // printf("tiling.totalLength: %lu\n", tilingData.totalLength);
    
    if (TILING_KEY_IS(1)) {
        LaunchSplitV<SplitVSingleSplitCopy<DTYPE_X>>(x, y, &tilingData, &pipe);
    } else if (TILING_KEY_IS(5)) {
        LaunchSplitV<SplitVSingleRowMultiSplit<DTYPE_X>>(x, y, &tilingData, &pipe);
    } else if (TILING_KEY_IS(2)) {
        LaunchSplitV<SplitVContiguousPartition<DTYPE_X>>(x, y, &tilingData, &pipe);
        // SplitVMode2<DTYPE_X> op;
        // op.Init(x, sizeSplits, splitDim, y, &pipe);
        // op.Process();
    } else if (TILING_KEY_IS(6)) {
        if constexpr (std::is_same_v<DTYPE_X, int16_t> || std::is_same_v<DTYPE_X, half>) {
            LaunchSplitV<SplitVSameLengthTranspose<DTYPE_X>>(x, y, &tilingData, &pipe);
        }
    } else if (TILING_KEY_IS(4)) {
        LaunchSplitV<SplitVFp16PrefixOptimized<DTYPE_X>>(x, y, &tilingData, &pipe);
    } else if (TILING_KEY_IS(3)) {
        LaunchSplitV<SplitVRowwiseMultiSubmode<DTYPE_X>>(x, y, &tilingData, &pipe);
    }
}
/*!
 * \file split_v.cpp
 * \brief
 */
