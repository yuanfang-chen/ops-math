/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mirror_pad.cpp
 * \brief
 */
#include "mirror_pad.h"
using namespace NsMirrorPad;

enum class MirrorPadTilingKey : uint32_t
{
    TILING_KEY_TPL_BF16 = 27,     // bfloat16
    TILING_KEY_TPL_UINT8 = 4,     // uint8
    TILING_KEY_TPL_FP16 = 1,      // float16
    TILING_KEY_TPL_FP32 = 0,      // float32
    TILING_KEY_TPL_INT8 = 2,      // int8
    TILING_KEY_TPL_INT16 = 6,     // int16
    TILING_KEY_TPL_INT32 = 3,     // int32
    TILING_KEY_TPL_FP64 = 11,     // float64
    TILING_KEY_TPL_UINT16 = 7,    // uint16
    TILING_KEY_TPL_UINT32 = 8,    // uint32
    TILING_KEY_TPL_UINT64 = 10,   // uint64 
    TILING_KEY_TPL_INT64 = 9,     // int64 
};

using BF16 = bfloat16_t;
using UINT8 = uint8_t;
using FP16 = half;  
using FP32 = float;
using INT8 = int8_t;
using INT16 = int16_t;
using INT32 = int32_t;
using FP64 = double;         
using UINT16 = uint16_t;      
using UINT32 = uint32_t;  
using UINT64 = uint64_t;       
using INT64 = int64_t;     

// kernel function
template <uint32_t TYPE_X>
__global__ __aicore__ void mirror_pad(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    if (workspace == nullptr) {
        return;
    }
    
    REGISTER_TILING_DEFAULT(MirrorPadTilingData);
    GET_TILING_DATA_WITH_STRUCT(MirrorPadTilingData, tilingData, tiling);
    
    if constexpr (TYPE_X == static_cast<uint32_t>(MirrorPadTilingKey::TILING_KEY_TPL_BF16)) {
        MirrorPad<BF16> op;
        op.Init(x, y, &tilingData);  
        op.Process();                   
    }
    else if constexpr (TYPE_X == static_cast<uint32_t>(MirrorPadTilingKey::TILING_KEY_TPL_FP16)) {
        MirrorPad<FP16> op;
        op.Init(x, y, &tilingData);  
        op.Process();                   
    }
    else if constexpr (TYPE_X == static_cast<uint32_t>(MirrorPadTilingKey::TILING_KEY_TPL_FP32)) {
        MirrorPad<FP32> op;
        op.Init(x, y, &tilingData);  
        op.Process();                   
    }
}