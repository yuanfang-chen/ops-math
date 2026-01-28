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
 * \file hypot_tiling.cpp
 * \brief
 */
#include <algorithm>
#include "register/op_impl_registry.h"
#include "../op_kernel/hypot_tiling_data.h"
#include "../op_kernel/hypot_tiling_key.h"

namespace optiling {

const uint64_t BUFFER_NUM = 2;

struct HypotCompileInfo {};

// Helper to align and compress shapes
static void AlignAndCompressShapes(const gert::Shape& shape0, const gert::Shape& shape1, uint32_t (&arr0)[8], uint32_t (&arr1)[8], uint8_t& nOutputDims) {
    nOutputDims = std::max(shape0.GetDimNum(), shape1.GetDimNum());

    // Align shapes to max dimensions
    for (int i = 0; i < nOutputDims; i++) {
        if (shape0.GetDimNum() + i >= nOutputDims) {
            arr0[i] = shape0.GetDim(shape0.GetDimNum() - nOutputDims + i);
        } else {
            arr0[i] = 1;
        }

        if (shape1.GetDimNum() + i >= nOutputDims) {
            arr1[i] = shape1.GetDim(shape1.GetDimNum() - nOutputDims + i);
        } else {
            arr1[i] = 1;
        }
    }

    // Compress shapes by merging consecutive dimensions
    uint32_t tmp0[8], tmp1[8];
    int wp = 0;
    auto flush = [&](uint32_t& p0, uint32_t& p1, int& cnt) {
        if (cnt == 0) return;
        tmp0[wp] = static_cast<uint32_t>(p0);
        tmp1[wp] = static_cast<uint32_t>(p1);
        ++wp;
        cnt = 0;
        p0 = p1 = 1;
    };
    uint32_t prod0 = 1, prod1 = 1;
    int cnt = 0;

    for (int rp = nOutputDims - 1; rp >= 0; --rp) {
        if (arr0[rp] != 1 && arr1[rp] != 1) {
            prod0 *= arr0[rp];
            prod1 *= arr1[rp];
            ++cnt;
        } else {
            flush(prod0, prod1, cnt);
            tmp0[wp] = arr0[rp];
            tmp1[wp] = arr1[rp];
            ++wp;
        }
    }
    flush(prod0, prod1, cnt);

    nOutputDims = wp;
    for (int i = 0; i < nOutputDims; ++i) {
        arr0[i] = tmp0[nOutputDims - 1 - i];
        arr1[i] = tmp1[nOutputDims - 1 - i];
    }
}

// Helper to compute output shape and broadcast info
static void ComputeOutputShape(uint32_t (&arr0)[8], uint32_t (&arr1)[8], uint8_t nOutputDims, uint32_t (&arr)[8], uint32_t& outputSize, bool& isBroadcast,
                               int& need_broadcast_dims, HypotTilingData* tiling) {
    outputSize = 1;
    isBroadcast = false;
    need_broadcast_dims = 0;
    for (int i = 0; i < nOutputDims; i++) {
        if (arr0[i] != arr1[i]) {
            isBroadcast = true;
            need_broadcast_dims++;
        }
        arr[i] = std::max(arr0[i], arr1[i]);
        outputSize *= arr[i];
    }
    std::copy(std::begin(arr0), std::end(arr0), tiling->mmInputDims);
    std::copy(std::begin(arr1), std::end(arr1), tiling->mmOtherDims);
    std::copy(std::begin(arr), std::end(arr), tiling->mmOutputDims);
    tiling->totalSize = outputSize;
    tiling->nOutputDims = nOutputDims;
}

// Helper to calculate tiling key
static uint64_t CalcTilingKey(bool isBroadcast, int need_broadcast_dims, uint8_t nOutputDims, const uint32_t (&arr)[8], const uint32_t (&arr0)[8],
                              const uint32_t (&arr1)[8], int DataTypeSize, uint32_t& size, uint32_t& blockSize) {
    int max_size_per_iter = DataTypeSize == 4 ? 15 * 1024 : 13 * 1024;
    uint64_t tilingKey = 0;
    if (!isBroadcast) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    } else if (need_broadcast_dims == 1) {
        bool use_sca = true;
        if (nOutputDims == 2) {
            int H = arr[0];
            int W = arr[1];
            if (arr0[0] == 1 || arr1[0] == 1) {
                size = W;
                use_sca = false;
                tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_3);
            } else {
                use_sca = false;
                size = H;
                blockSize = DataTypeSize;
                tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_4);
            }
        } else if (nOutputDims == 3) {
            int D = arr[0];
            int H = arr[1];
            int W = arr[2];
            if (W < max_size_per_iter) {
                use_sca = false;
                size = D;
                blockSize = DataTypeSize;
                tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_5);
            }
        }
        if (use_sca) {
            tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_2);
        }
    } else {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
    }
    return tilingKey;
}

// Helper to compute block dim and tiling data
static void ComputeTilingData(gert::TilingContext* context, HypotTilingData* tiling, uint32_t size, int DataTypeSize, uint32_t blockSize, uint32_t aivNum) {
    if (blockSize == 0) {
        blockSize = 512;
    }
    if (DataTypeSize == 0) {
        DataTypeSize = 4;
    }
    if (aivNum == 0) {
        aivNum = 40; // Ascend910B
    }
    uint32_t blockNum = (size * DataTypeSize + blockSize - 1) / blockSize;
    aivNum = std::min(aivNum, blockNum);
    if (aivNum == 0) {
        aivNum = 1;
    }
    uint32_t smallSize = blockNum / aivNum * blockSize / DataTypeSize;
    uint32_t incSize = blockSize / DataTypeSize;
    uint16_t formerNum = blockNum % aivNum;
    tiling->smallSize = smallSize;
    tiling->incSize = incSize;
    tiling->formerNum = formerNum;
    context->SetBlockDim(aivNum);
}

// tiling 分发入口
static ge::graphStatus HypotTilingFunc(gert::TilingContext* context) {
    HypotTilingData* tiling = context->GetTilingData<HypotTilingData>();
    const auto shape0 = context->GetInputTensor(0)->GetOriginShape();
    const auto shape1 = context->GetInputTensor(1)->GetOriginShape();

    uint8_t nOutputDims = 0;
    uint32_t arr0[8] = {0};
    uint32_t arr1[8] = {0};

    // 1. Align and Compress Shapes
    AlignAndCompressShapes(shape0, shape1, arr0, arr1, nOutputDims);

    uint32_t arr[8] = {0};
    uint32_t outputSize = 1;
    bool isBroadcast = false;
    int need_broadcast_dims = 0;

    // 2. Compute Output Shape and Broadcast Info
    ComputeOutputShape(arr0, arr1, nOutputDims, arr, outputSize, isBroadcast, need_broadcast_dims, tiling);

    uint32_t size = outputSize;
    uint32_t aivNum = 40; // Ascend910B
    auto dt = context->GetInputTensor(0)->GetDataType();
    int DataTypeSize = (dt == ge::DT_FLOAT) ? 4 : 2;
    uint32_t blockSize = 512;

    // 3. Tiling Key Selection
    uint64_t tilingKey = CalcTilingKey(isBroadcast, need_broadcast_dims, nOutputDims, arr, arr0, arr1, DataTypeSize, size, blockSize);
    context->SetTilingKey(tilingKey);

    // 4. Block Dim Calculation
    ComputeTilingData(context, tiling, size, DataTypeSize, blockSize, aivNum);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForHypot([[maybe_unused]] gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(Hypot).Tiling(HypotTilingFunc).TilingParse<HypotCompileInfo>(TilingParseForHypot);
} // namespace optiling
