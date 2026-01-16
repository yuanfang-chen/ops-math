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
 * \file im2col_tiling_data_struct.h
 * \brief define tiling data of Im2ColAsc
 */

#ifndef OP_KERNEL_IM2COL_SIMT_TILING_DATA_STRUCT_H_
#define OP_KERNEL_IM2COL_SIMT_TILING_DATA_STRUCT_H_

#include <cstdint>

namespace Im2ColAsc
{
constexpr uint64_t TILING_SIMT_NCHW = 102UL;
constexpr uint64_t TILING_SIMT_NHWC = 103UL;

#define TILING_KEY_SIMT_NCHW 102
#define TILING_KEY_SIMT_NHWC 103

struct Im2ColSimtTilingData {
    uint32_t realCoreNum{0};
    uint32_t blockFactor{0};
    uint32_t blockTailFactor{0};
    uint32_t mainCoreNum{0};
    uint32_t batchSize{0};
    uint32_t channel{0};
    uint32_t height{0};
    uint32_t width{0};
    uint32_t hKSize{0};
    uint32_t wKSize{0};
    uint32_t hDilation{0};
    uint32_t wDilation{0};
    uint32_t hStride{0};
    uint32_t wStride{0};
    uint32_t hPaddingBefore{0};
    uint32_t hPaddingAfter{0};
    uint32_t wPaddingBefore{0};
    uint32_t wPaddingAfter{0};
    uint32_t convHSize{0};
    uint32_t convWSize{0};
    uint32_t threadNum{0};
};

}
#endif // OP_KERNEL_IM2COL_SIMT_TILING_DATA_STRUCT_H_