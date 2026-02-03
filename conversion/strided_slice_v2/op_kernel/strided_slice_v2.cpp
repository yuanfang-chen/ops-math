/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file strided_slice_v2.cpp
 * \brief
 */
#include "../strided_slice/arch35/strided_slice.h"

using namespace StridedSlice;

#define STRIDED_SLICE_KEY_MOVE_ALIGN 100
#define STRIDED_SLICE_KEY_MOVE_ALIGN_LAST_DIM 101
#define STRIDED_SLICE_KEY_NDDMA 102
#define STRIDED_SLICE_KEY_NDDMA_LAST_DIM 103
#define STRIDED_SLICE_KEY_MOVE_ALIGN_TWO_DIM 150
#define STRIDED_SLICE_KEY_SIMT 200
#define STRIDED_SLICE_KEY_SIMT_BIG_SHAPE 201
#define STRIDED_SLICE_KEY_MOVE_ALIGN_GATHER 300
#define STRIDED_SLICE_KEY_MOVE_ALIGN_UB2UB 301
#define STRIDED_SLICE_KEY_NDDMA_GATHER 302
#define STRIDED_SLICE_KEY_NDDMA_UB2UB 303

extern "C" __global__ __aicore__ void strided_slice_v2(
    GM_ADDR x, GM_ADDR begin, GM_ADDR end, GM_ADDR axes, GM_ADDR strides, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (TILING_KEY_IS(STRIDED_SLICE_KEY_MOVE_ALIGN)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceMATilingData, tilingData, tiling);
        StridedSliceMoveAlignProcess(x, begin, end, strides, y, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_MOVE_ALIGN_LAST_DIM)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceMALastDimTilingData, tilingData, tiling);
        StridedSliceMoveAlignLastDimProcess(x, begin, end, strides, y, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_NDDMA)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceNDDMATilingData, tilingData, tiling);
        StridedSliceNDDMAProcess(x, begin, end, strides, y, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_NDDMA_LAST_DIM)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceNDDMATilingData, tilingData, tiling);
        StridedSliceNDDMALastDimProcess(x, begin, end, strides, y, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_MOVE_ALIGN_TWO_DIM)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceMALast2DimTilingData, tilingData, tiling);
        StridedSliceMoveAlignTwoDimProcess(x, begin, end, strides, y, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_SIMT)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceSIMTTilingData, tilingData, tiling);
        StridedSliceSIMTProcess(x, begin, end, strides, y, tiling, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_SIMT_BIG_SHAPE)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceSIMTTilingData, tilingData, tiling);
        StridedSliceSIMTBigShapeProcess(x, begin, end, strides, y, tiling, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_MOVE_ALIGN_GATHER)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceMAGatherTilingData, tilingData, tiling);
        StridedSliceMoveAlignGatherProcess(x, begin, end, strides, y, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_MOVE_ALIGN_UB2UB)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceMAUB2UBTilingData, tilingData, tiling);
        StridedSliceMoveAlignUb2UbProcess(x, begin, end, strides, y, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_NDDMA_GATHER)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceNDDMATilingData, tilingData, tiling);
        StridedSliceNDDMAGatherProcess(x, begin, end, strides, y, &tilingData);
    } else if (TILING_KEY_IS(STRIDED_SLICE_KEY_NDDMA_UB2UB)) {
        GET_TILING_DATA_WITH_STRUCT(StridedSliceNDDMATilingData, tilingData, tiling);
        StridedSliceNDDMAUb2UbProcess(x, begin, end, strides, y, &tilingData);
    }
}