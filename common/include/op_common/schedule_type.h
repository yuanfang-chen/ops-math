/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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
 * \file schedule_type.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_SCHEDULE_TYPE_H
#define OPS_BUILT_IN_OP_TILING_SCHEDULE_TYPE_H

namespace optiling {
enum class SchPattern {
    ELETWISE = 0X10,
    BROADCAST = 0x11,
    COMMONREDUCE = 0x12,
    TUPLEREDUCE = 0x13,
    NORM = 0x14,
    CONCAT = 0x15,
    SPLIT = 0x16,
    GATHER = 0x17,
    TRANSPOSE = 0x18,
    TRANSDATA = 0x19,
    SLICE = 0x1A,
    POOLING = 0x1B,
    SORT = 0x1C,
    SPARSEAPPLY = 0x1D,
    SCATTER = 0x1E,
    RESIZE = 0x1F,
    AVGPOOLUPDATE = 0x20,
    POOLINGWITHARG = 0x21,
    POOLINGGRADWITHARG = 0x22,
    SEGMENT = 0x23,
    POOLINGGRAD = 0x24,
    GENERICVECTOR = 0x25,
    DEFAULT
};
}

#endif // OPS_BUILT_IN_OP_TILING_SCHEDULE_TYPE_H
