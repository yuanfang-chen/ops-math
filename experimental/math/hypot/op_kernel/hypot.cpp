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
 * \file hypot.cpp
 * \brief
 */
#include "hypot.h"
using namespace AscendC;

template <uint32_t schMode>
extern __global__ __aicore__ void hypot(GM_ADDR input, GM_ADDR other, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(HypotTilingData);
    GET_TILING_DATA_WITH_STRUCT(HypotTilingData, tiling_data, tiling);
    TPipe pipe;
    if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_0)) {
        KernelHypot<DTYPE_INPUT, false> hypotOp;
        hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, &pipe);
        hypotOp.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_1)) { // normal broadcast
        KernelHypot<DTYPE_INPUT, true> hypotOp;
        hypotOp.Init_Broadcast(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize,
                               tiling_data.mmInputDims, tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        hypotOp.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_2)) { // scalr broadcast
        KernelHypot_sca<DTYPE_INPUT> hypotOp;
        hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmInputDims,
                     tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        hypotOp.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_3)) { // broadcast 按行广播
        KernelHypot_broadcast<DTYPE_INPUT> hypotOp;
        if (tiling_data.mmInputDims[0] == 1) {// input是需要广播的张量,调换一下位置
            hypotOp.Init(other, input, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmOtherDims,
                         tiling_data.mmInputDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        } else {
            hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmInputDims,
                         tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        }
        hypotOp.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_4)) { // broadcast 按列广播
        KernelHypot_broadcast_cols<DTYPE_INPUT> hypotOp;
        if (tiling_data.mmInputDims[tiling_data.nOutputDims - 1] == 1) {// input是需要广播的张量,调换一下位置
            hypotOp.Init(other, input, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmOtherDims,
                         tiling_data.mmInputDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        } else {
            hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmInputDims,
                         tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        }
        hypotOp.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_5)) { // broadcast 3维特殊广播
        KernelHypot_broadcast_3<DTYPE_INPUT> hypotOp;
        if (tiling_data.mmInputDims[1] == 1) {// input是需要广播的张量,调换一下位置
            hypotOp.Init(other, input, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmOtherDims,
                         tiling_data.mmInputDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        } else {
            hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmInputDims,
                         tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        }
        hypotOp.Process();
    }
}