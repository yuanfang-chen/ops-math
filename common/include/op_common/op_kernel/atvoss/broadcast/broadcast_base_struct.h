/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

#ifndef ATP_BROADCAST_BASE_STRUCT_H_
#define ATP_BROADCAST_BASE_STRUCT_H_

/*!
 * \file broadcast_base_struct.h
 * \brief
 */
#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

constexpr uint64_t BROADCAST_MAX_DIMS_NUM = 8;
constexpr int64_t BROADCAST_BITS_NUM = 8;
constexpr uint64_t BROADCAST_MAX_COPYIN_NUM = 8;
constexpr uint64_t BROADCAST_MAX_COPYINBRC_NUM = 8;
constexpr uint64_t BROADCAST_MAX_VECBRC_NUM = 8;
constexpr uint64_t BROADCAST_MAX_SCALAR_BYTES = 16;
constexpr uint64_t BROADCAST_MAX_TILINGDATA_BYTES = 4096;

struct BroadcastFakeTilingData {
    char scalarData[BROADCAST_MAX_TILINGDATA_BYTES];
};

struct BroadcastOneDimTilingData {
    int32_t scalarFlag;
    int32_t ubSplitAxis;
    int32_t ubFormer;
    int32_t ubTail;
    int32_t blockNum;
    int64_t blockFormer;
    int64_t blockTail;

    char scalarData[BROADCAST_MAX_SCALAR_BYTES];
};

template <class BrcDag>
struct BroadcastBaseTilingData {
    int32_t scheMode;
    int32_t shapeLen;
    int32_t ubSplitAxis;
    int32_t ubFormer;
    int32_t ubTail;
    int64_t ubOuter;
    int64_t blockFormer;
    int64_t blockTail;
    int64_t dimProductBeforeUbInner;
    int64_t elemNum;
    int64_t blockNum;

    int64_t outputDims[BROADCAST_MAX_DIMS_NUM];
    int64_t outputStrides[BROADCAST_MAX_DIMS_NUM];
    int64_t inputDims[BrcDag::InputSize][2]; // 整块 + 尾块
    int64_t inputBrcDims[BrcDag::CopyBrcSize][BROADCAST_MAX_DIMS_NUM];
    int64_t inputVecBrcDims[BrcDag::VecBrcSize][BROADCAST_MAX_DIMS_NUM];
    int64_t inputStrides[BrcDag::InputSize][BROADCAST_MAX_DIMS_NUM];
    int64_t inputBrcStrides[BrcDag::CopyBrcSize][BROADCAST_MAX_DIMS_NUM];
    int64_t inputVecBrcStrides[BrcDag::VecBrcSize];

    char scalarData[BROADCAST_MAX_SCALAR_BYTES];
};

#define BRC_NDDMA_SCH_MODE_KEY_DECL(schMode) ASCENDC_TPL_UINT_DECL(schMode, 8, ASCENDC_TPL_UI_LIST, 1, 2, 201)
#define BRC_NDDMA_SCH_MODE_KEY_SEL(schMode) ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, 1, 2, 201)
#define BRC_VEC_SCH_MODE_KEY_DECL(schMode) \
    ASCENDC_TPL_UINT_DECL(schMode, 8, ASCENDC_TPL_UI_LIST, 101, 102, 103, 104, 109, 201)
#define BRC_VEC_SCH_MODE_KEY_SEL(schMode) ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, 101, 102, 103, 104, 109, 201)
#define BRC_TEMP_SCH_MODE_KEY_DECL(schMode) \
    ASCENDC_TPL_UINT_DECL(schMode, 16, ASCENDC_TPL_UI_LIST, 1, 2, 101, 102, 103, 104, 109, 201)
#define BRC_TEMP_SCH_MODE_KEY_SEL(schMode) \
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, 1, 2, 101, 102, 103, 104, 109, 201)

#endif // ATP_BROADCAST_BASE_STRUCT_H_
