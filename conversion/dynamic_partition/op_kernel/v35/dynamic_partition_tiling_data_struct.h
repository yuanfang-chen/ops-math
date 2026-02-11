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
 * \file dynamic_partition_tiling_data_struct.h
 * \brief define tiling data of DynamicPartition
 */

#ifndef OP_KERNEL_DYNAMIC_PARTITION_TILING_DATA_STRUCT_H_
#define OP_KERNEL_DYNAMIC_PARTITION_TILING_DATA_STRUCT_H_

#include <cstdint>

namespace DynPart
{
constexpr int8_t MAX_DIM_NUM = 7;
constexpr int32_t NUM_PARTITION_UNIT = 4096;
constexpr uint64_t TILING_H_MC_UB_CAN_HOLD_SPLIT_W = 50000UL;
constexpr uint64_t TILING_W_MC_UB_CAN_HOLD_SPLIT_W = 50001UL;
constexpr uint64_t TILING_H_MC_UB_CANNOT_HOLD_SPLIT_W = 50002UL;
constexpr uint64_t TILING_W_MC_UB_CANNOT_HOLD_SPLIT_W = 50003UL;
constexpr uint64_t TILING_XP_EMPTY = 50004UL;
constexpr uint64_t TILING_XP_SCALAR = 50005UL;
constexpr uint64_t TILING_X_EMPTY = 50006UL;

#define KEY_H_MC_UB_CAN_HOLD_SPLIT_W 50000
#define KEY_W_MC_UB_CAN_HOLD_SPLIT_W 50001
#define KEY_H_MC_UB_CANNOT_HOLD_SPLIT_W 50002
#define KEY_W_MC_UB_CANNOT_HOLD_SPLIT_W 50003
#define KEY_XP_EMPTY 50004
#define KEY_XP_SCALAR 50005
#define KEY_X_EMPTY 50006

struct DynPartTilingData {
    uint64_t tilingKey{0};
    int64_t usedCoreCnt{0};
    uint32_t dataUBSize{32};  // hLpUnit * wLpUnit * sizeof(T)
    uint32_t partUBSize{32};  // hLpUnit * sizeof(int32_t), partitionUB
    uint32_t totalUBSize{0};
    int32_t numPartitions{1};
    int64_t hMSize{1};
    int64_t hTSize{1};
    int64_t hLpUnit{1};
    int64_t hOffset{1};
    int64_t wMSize{1};
    int64_t wTSize{1};
    int64_t wLpUnit{1};
    int64_t dimNumExtFirst{0};
    int64_t outDimsExtFirst[MAX_DIM_NUM]{0, 0, 0, 0, 0, 0, 0};  // except dim 0
};
}  // namespace DynPart

#endif  // OP_KERNEL_DYNAMIC_PARTITION_TILING_DATA_STRUCT_H_
