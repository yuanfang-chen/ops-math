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

#ifndef ATP_BROADCAST_SCH_H_
#define ATP_BROADCAST_SCH_H_

#include "kernel_operator.h"
#include "broadcast_sch_nddma.h"
#include "broadcast_sch_one_dim.h"
#include "broadcast_sch_ub_broadcast.h"
#include "broadcast_base_struct.h"
using namespace AscendC;

/*
  算子接口模板化
  scheMode 模板内部的tilingkey
*/
// 模板实现
template <uint64_t schMode, class BrcDag> class BroadcastSch {
public:
    __aicore__ inline explicit BroadcastSch(GM_ADDR& tmpTiling)
        : tiling(tmpTiling)
    {}

    template <class... Args>
    __aicore__ inline void Process(Args... args)
    {
        TPipe pipe;
        REGISTER_TILING_DEFAULT(BroadcastFakeTilingData);
        if constexpr (schMode == 1) {
            GET_TILING_DATA_WITH_STRUCT(BroadcastBaseTilingData<BrcDag>, tilingData, tiling);
            BroadcastNddmaSch<BrcDag, false> sch(&tilingData); // 获取Schedule
            sch.Init(&pipe, args...);
            sch.Process();
        } else if constexpr (schMode == 2) {
            GET_TILING_DATA_WITH_STRUCT(BroadcastBaseTilingData<BrcDag>, tilingData, tiling);
            BroadcastNddmaSch<BrcDag, true> sch(&tilingData); // 获取Schedule
            sch.Init(&pipe, args...);
            sch.Process();
        } else if constexpr (schMode == 101) {
            GET_TILING_DATA_WITH_STRUCT(BroadcastBaseTilingData<BrcDag>, tilingData, tiling);
            BroadcastUbSch<BrcDag, 1> sch(&tilingData); // 获取Schedule
            sch.Init(&pipe, args...);
            sch.Process();
        } else if constexpr (schMode == 102) {
            GET_TILING_DATA_WITH_STRUCT(BroadcastBaseTilingData<BrcDag>, tilingData, tiling);
            BroadcastUbSch<BrcDag, 2> sch(&tilingData); // 获取Schedule
            sch.Init(&pipe, args...);
            sch.Process();
        } else if constexpr (schMode == 103) {
            GET_TILING_DATA_WITH_STRUCT(BroadcastBaseTilingData<BrcDag>, tilingData, tiling);
            BroadcastUbSch<BrcDag, 3> sch(&tilingData); // 获取Schedule
            sch.Init(&pipe, args...);
            sch.Process();
        } else if constexpr (schMode == 104) {
            GET_TILING_DATA_WITH_STRUCT(BroadcastBaseTilingData<BrcDag>, tilingData, tiling);
            BroadcastUbSch<BrcDag, 4> sch(&tilingData); // 获取Schedule
            sch.Init(&pipe, args...);
            sch.Process();
        } else if constexpr (schMode == 109) {
            GET_TILING_DATA_WITH_STRUCT(BroadcastBaseTilingData<BrcDag>, tilingData, tiling);
            BroadcastUbSch<BrcDag, -1> sch(&tilingData); // 获取Schedule
            sch.Init(&pipe, args...);
            sch.Process();
        } else if constexpr (schMode == 201) {
            GET_TILING_DATA_WITH_STRUCT(BroadcastOneDimTilingData, tilingData, tiling);
            BroadcastOneDimSch<BrcDag> sch(&tilingData); // 获取Schedule
            sch.Init(&pipe, args...);
            sch.Process();
        }
    }

public:
    GM_ADDR tiling;
};
#endif // ATP_BROADCAST_SCH_H_
