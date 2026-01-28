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
 * \file block_copy_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __BLOCK_COPY_TILLING_DATA_H__
#define __BLOCK_COPY_TILLING_DATA_H__

constexpr uint32_t TILING_DTYPE_IDX = 100000000;

struct BlockCopyTilingData {
    uint32_t blockCount;
    uint32_t blockSize;
    uint32_t numHead;
    uint32_t headSizeK;
    uint32_t headSizeV;
    uint32_t sourceCount;
    uint32_t destinationCount;
    uint32_t typeByte;
    uint32_t blockDim;
    uint32_t perCoreCopyCount;
    uint32_t tailCoreCopyCount;
};
#endif
