/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file real_tiling_data.h
 * \brief Real operator tiling data structure for kernel
 */

#ifndef __REAL_TILING_DATA_H__
#define __REAL_TILING_DATA_H__

struct RealTilingData {
    int64_t totalLength;   // Total length of input data
    int64_t tileLength;    // Length of each tile
    int64_t realCoreNum;   // Number of cores actually used
    int64_t numPerCore;    // Number of elements per core (aligned)
    int64_t formerNum;     // Number of former cores
    int64_t tailNum;       // Number of tail cores
    int64_t formerLength;  // Length for former cores
    int64_t tailLength;    // Length for tail cores
    int64_t tilingKey;     // Tiling key (1=complex32, 2=complex64, 4=float16, 5=float)
};

#endif // __REAL_TILING_DATA_H__
