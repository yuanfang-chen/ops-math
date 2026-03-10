/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_to_space_tilingdata.h
 * \brief
 */

#ifndef BATCH_TO_SPACE_TILINGDATA_H_
#define BATCH_TO_SPACE_TILINGDATA_H_

#include <cstdint>

struct BatchToSpaceCompileInfo {};

constexpr uint64_t MAX_DIMS_NUM = 8;

struct BatchToSpaceTilingData {
    uint64_t inShape[MAX_DIMS_NUM];
    uint64_t blockShape[MAX_DIMS_NUM - 1];
    uint64_t crops[MAX_DIMS_NUM - 1][2];
    uint64_t outShape[MAX_DIMS_NUM];
    uint8_t rank;
    uint8_t ubAxis;
    uint32_t ubFactor;
    uint32_t outputBufferSize;
    uint32_t totalCount;
    uint32_t perCoreCount;
};

#endif // BATCH_TO_SPACE_TILINGDATA_H_