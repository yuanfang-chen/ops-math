/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file dynamic_partition.cpp
 * \brief DynamicPartition implementation
 */

#include <type_traits>

#include "v35/dynamic_partition_with_h_mc.h"
#include "v35/dynamic_partition_with_w_mc.h"
#include "v35/dynamic_partition_with_x_empty.h"
#include "v35/dynamic_partition_with_xp_empty.h"
#include "v35/dynamic_partition_with_xp_scalar.h"

using namespace AscendC;
using namespace DynPart;

extern "C" __global__ __aicore__ void dynamic_partition(GM_ADDR x, GM_ADDR partitions, GM_ADDR y, GM_ADDR yshape,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr auto b8 = sizeof(uint8_t);
    constexpr auto b16 = sizeof(uint16_t);
    constexpr auto b32 = sizeof(uint32_t);
    constexpr auto b64 = sizeof(uint64_t);
    constexpr auto tSize = sizeof(DTYPE_X);
    using DTYPE_X_ =
        std::conditional_t<tSize != b32,
                           std::conditional_t<tSize == b8, uint8_t,
                                              std::conditional_t<tSize == b16, uint16_t,
                                                                 std::conditional_t<tSize == b64, uint64_t, DTYPE_X>>>,
                           DTYPE_X>;

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(DynPartTilingData);
    GET_TILING_DATA_WITH_STRUCT(DynPartTilingData, tilingData, tiling);

    SetSysWorkspace(workspace);

    TPipe pipe;
    if (TILING_KEY_IS(KEY_H_MC_UB_CAN_HOLD_SPLIT_W)) {
        KERNEL_TASK_TYPE(KEY_H_MC_UB_CAN_HOLD_SPLIT_W, KERNEL_TYPE_MIX_AIV_1_0);
        DynPartWithHMC<DTYPE_X_> op;
        op.Init(x, partitions, y, yshape, workspace, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_H_MC_UB_CANNOT_HOLD_SPLIT_W)) {
        KERNEL_TASK_TYPE(KEY_H_MC_UB_CANNOT_HOLD_SPLIT_W, KERNEL_TYPE_MIX_AIV_1_0);
        DynPartWithHMC<DTYPE_X_, true> op;
        op.Init(x, partitions, y, yshape, workspace, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_W_MC_UB_CAN_HOLD_SPLIT_W)) {
        DynPartWithWMC<DTYPE_X_> op;
        op.Init(x, partitions, y, yshape, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_W_MC_UB_CANNOT_HOLD_SPLIT_W)) {
        DynPartWithWMC<DTYPE_X_, true> op;
        op.Init(x, partitions, y, yshape, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_XP_SCALAR)) {
        DynPartWithXPScalar<DTYPE_X_> op;
        op.Init(x, partitions, y, yshape, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_XP_EMPTY)) {
        DynPartWithXPEmpty<DTYPE_X_> op;
        op.Init(x, partitions, y, yshape, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_X_EMPTY)) {
        KERNEL_TASK_TYPE(KEY_X_EMPTY, KERNEL_TYPE_MIX_AIV_1_0);
        DynPartWithXEmpty<DTYPE_X_> op;
        op.Init(x, partitions, y, yshape, workspace, &tilingData, &pipe);
        op.Process();
    }
}
