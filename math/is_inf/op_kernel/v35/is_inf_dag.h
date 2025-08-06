/**
 * Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
 * This File is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
 * Please refer to the Licence for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file is_inf_dag.h
 * \brief
 */
#ifndef CANN_CUSTOM_OPS_IS_INF_DAG_H
#define CANN_CUSTOM_OPS_IS_INF_DAG_H

#include "op_kernel/atvoss/atp/dag.h"
#include "op_kernel/atvoss/atp/vec.h"
#include "op_kernel/atvoss/atp/placeholder.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace IsInfOp {
using namespace AscendC;

constexpr int32_t CAST_MODE = 0;
constexpr int32_t CMP_MODE = 2;
constexpr int32_t SELECT_MODE = 1;
constexpr float CONST_INF = INFINITY;

template <typename U, typename T = float>
struct IsInfDAG {
    using ConstOne = MAKE_CONST(uint8_t, 1);
    using ConstZero = MAKE_CONST(uint8_t, 0);
    using ConstInf = MAKE_CONST(T, CONST_INF);

    using DataOne = Bind<Vec::Duplicate<uint8_t>, ConstOne>;

    using OpCopyIn = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCast = Bind<Vec::Cast<T, U, CAST_MODE>, OpCopyIn>;
    using OpAbs = Bind<Vec::Abs<T>, OpCast>;

    using CompareMask = Bind<Vec::Compare<uint8_t, T, CMP_MODE>, OpAbs, ConstInf>;
    using SelectRes = Bind<Vec::Select<uint8_t, uint8_t, SELECT_MODE>, CompareMask, DataOne, ConstZero>;

    using OpCopyOut = Bind<Vec::CopyOut<uint8_t>, Placeholder::Out0<uint8_t>, SelectRes>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
} // namespace IsInfOp
#endif // CANN_CUSTOM_OPS_IS_INF_DAG_H