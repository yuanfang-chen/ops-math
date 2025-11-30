// op_kernel/floor_div.cpp
/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 */

// #include "tiling/tiling_api.h"
#include "kernel_operator.h"
#include "floor_div.h"
#include "floor_div_tiling_data.h"
#include "floor_div_tiling_key.h"



enum class FloorDivTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FP16 = 0,
    TILING_KEY_EXAMPLE_FP32 = 1,
    TILING_KEY_EXAMPLE_BF16 = 2,
    TILING_KEY_EXAMPLE_INT32 = 3,
};


template <uint32_t schMode>
__global__ __aicore__ void floor_div(GM_ADDR x, GM_ADDR y, GM_ADDR out,
                                     GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FloorDivTilingData);
    GET_TILING_DATA_WITH_STRUCT(FloorDivTilingData, td, tiling);

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_VECTOR_CORE);
    uint32_t totalLength = static_cast<uint32_t>(td.totalLength);

    FloorDivN::Kernel<half> op;
    op.Init(x, y, out, totalLength);
    op.Process();
}


// template <uint32_t schMode>
// __global__ __aicore__ void floor_div(GM_ADDR x, GM_ADDR y, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
// {
//     REGISTER_TILING_DEFAULT(FloorDivTilingData);
//     GET_TILING_DATA_WITH_STRUCT(FloorDivTilingData, td, tiling);
    
//     KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_VECTOR_CORE);
//     int64_t totalLength = td.totalLength;

//     if constexpr (schMode == static_cast<uint32_t>(FloorDivTilingKey::TILING_KEY_EXAMPLE_FP32)) {
//         FloorDivN::Kernel<float> op;
//         op.Init(x, y, out, totalLength);
//         op.Process();   
//     } 
//     if constexpr (schMode == static_cast<uint32_t>(FloorDivTilingKey::TILING_KEY_EXAMPLE_FP16)) {
//         FloorDivN::Kernel<half> op;
//         op.Init(x, y, out, totalLength);
//         op.Process();   
//     }
//     if constexpr (schMode == static_cast<uint32_t>(FloorDivTilingKey::TILING_KEY_EXAMPLE_BF16)){
//         FloorDivN::Kernel<bfloat16_t> op;
//         op.Init(x, y, out, totalLength);
//         op.Process();   
//     } 
//     if constexpr (schMode == static_cast<uint32_t>(FloorDivTilingKey::TILING_KEY_EXAMPLE_INT32)) {
//         FloorDivN::Kernel<int32_t> op;
//         op.Init(x, y, out, totalLength);
//         op.Process();   
//     }
// }

