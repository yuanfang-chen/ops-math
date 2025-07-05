/* *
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

/* !
 * \file is_finite_dag.h
 * \brief
 */
#ifndef CANN_CUSTOM_OPS_IS_FINITE_DAG_H
#define CANN_CUSTOM_OPS_IS_FINITE_DAG_H

#include "op_kernel/atvoss/atp/dag.h"
#include "op_kernel/atvoss/atp/vec.h"
#include "op_kernel/atvoss/atp/placeholder.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace IsFiniteOp {
using namespace AscendC;
constexpr uint64_t TILING_KEY_FP16 = 101UL;
constexpr uint64_t TILING_KEY_BF16 = 102UL;
constexpr uint64_t TILING_KEY_FP32 = 103UL;
constexpr int64_t ASCEND_API_BUFFER = 122880; // 120K
constexpr int64_t ASCEND_WORKSPACE = 16777216; // 16M
constexpr int32_t CAST_MODE_NONE = 0;
constexpr int32_t CMP_MODE_LT = 0;
constexpr int32_t SEL_MODE_TS = 1;  // tensor scalar mode
constexpr float INF_CONST = INFINITY;

template <typename U, typename T = float>
struct IsFiniteDag {
    using ConstValueOne = MAKE_CONST(uint8_t, 1);
    using ConstValueZero = MAKE_CONST(uint8_t, 0);
    using ConstValueInfinify = MAKE_CONST(T, INF_CONST);
    using Ones = Bind<Vec::Duplicate<uint8_t>, ConstValueOne>;

    using OpCopyIn = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCopyInCast = Bind<Vec::Cast<T, U, CAST_MODE_NONE>, OpCopyIn>;
    using OpCopyInCastAbs = Bind<Vec::Abs<T>, OpCopyInCast>;
    using OpIsFiniteMask = Bind<Vec::Compare<uint8_t, T, CMP_MODE_LT>, OpCopyInCastAbs, ConstValueInfinify>;
    using OpSelect = Bind<Vec::Select<uint8_t, uint8_t, SEL_MODE_TS>, OpIsFiniteMask, Ones, ConstValueZero>;
    // copy out
    using OpCopyOut = Bind<Vec::CopyOut<uint8_t>, Placeholder::Out0<uint8_t>, OpSelect>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};                                                                                                                                                                                                                                                                                                                                                                     
} // namespace IsFiniteOp

#endif  // CANN_CUSTOM_OPS_IS_FINITE_DAG_H