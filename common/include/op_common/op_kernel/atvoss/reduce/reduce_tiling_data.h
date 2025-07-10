/**
 * Copyright (c) Huawei Technologies Co. Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License Version 2.0 (the "License";
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file reduce_tiling_data.h
 * \brief reduce tiling data
 */

#ifndef _REDUCE_TILING_DATA_H_
#define _REDUCE_TILING_DATA_H_

#include "reduce_util.h"
struct ReduceOpTilingData {
    uint64_t factorACntPerCore;
    uint64_t factorATotalCnt;
    uint64_t ubFactorA;
    uint64_t factorRCntPerCore;
    uint64_t factorRTotalCnt;
    uint64_t ubFactorR;
    uint64_t groupR;
    uint64_t outSize;
    uint64_t basicBlock;
    uint64_t resultBlock;
    int32_t coreNum;
    int32_t useNddma;
    float meanVar;
    uint64_t shape[ReduceOpTmpl::MAX_DIM] = {0};
    uint64_t stride[ReduceOpTmpl::MAX_DIM] = {0};
    uint64_t dstStride[ReduceOpTmpl::MAX_DIM] = {0};
};

#endif