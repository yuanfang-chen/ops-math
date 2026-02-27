/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file hard_swish_dag.h
 * \brief hard_swish DAG definition
 * Formula: hard_swish(x) = x * clamp(x + 3, 0, 6) / 6
 */

#ifndef CANN_CUSTOM_OPS_HARD_SWISH_DAG_H
#define CANN_CUSTOM_OPS_HARD_SWISH_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

using namespace AscendC;
using namespace Ops::Base;

template <typename U, typename T = float>
struct HardSwishDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCopyIn0Cast = Bind<Vec::Cast<T, U, 0>, OpCopyIn0>;
    
    using OpAdd3 = Bind<Vec::Adds<T, 3.0>, OpCopyIn0Cast>;
    using OpMax0 = Bind<Vec::Maxs<T, 0.0>, OpAdd3>;
    using OpMin6 = Bind<Vec::Mins<T, 6.0>, OpMax0>;
    using OpDiv6 = Bind<Vec::Divs<T, 6.0>, OpMin6>;
    using OpMul = Bind<Vec::Mul<T>, OpCopyIn0Cast, OpDiv6>;
    
    using OpResultCast = Bind<Vec::Cast<U, T, 1>, OpMul>;
    using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpResultCast>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

#endif // CANN_CUSTOM_OPS_HARD_SWISH_DAG_H
