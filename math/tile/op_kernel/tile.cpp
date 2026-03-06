/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "tile.h"

#define DEFINE_TILE_KERNEL(SUFFIX, TYPE) \
extern "C" __global__ __aicore__ void tile_kernel_##SUFFIX( \
    GM_ADDR tilingGm, GM_ADDR inputGm, GM_ADDR outputGm) \
{ TileOpImpl<TYPE> op; op.Init(tilingGm, inputGm, outputGm); op.Process(); }

DEFINE_TILE_KERNEL(float32, float)
DEFINE_TILE_KERNEL(float16, half)
DEFINE_TILE_KERNEL(bfloat16, bfloat16_t)
DEFINE_TILE_KERNEL(int32, int32_t)
DEFINE_TILE_KERNEL(int16, int16_t)
DEFINE_TILE_KERNEL(uint16, uint16_t)
DEFINE_TILE_KERNEL(int8, int8_t)
DEFINE_TILE_KERNEL(uint8, uint8_t)
DEFINE_TILE_KERNEL(uint32, uint32_t)
DEFINE_TILE_KERNEL(uint64, uint64_t)
DEFINE_TILE_KERNEL(bool_type, int8_t)
DEFINE_TILE_KERNEL(complex64, uint64_t)
