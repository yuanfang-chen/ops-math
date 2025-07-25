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
 * \file abs_dag.h
 * \brief
 */

#ifndef CANN_CUSTOM_OPS_ABS_DAG_H
#define CANN_CUSTOM_OPS_ABS_DAG_H
#include "op_kernel/atvoss/atp/dag.h"
#include "op_kernel/atvoss/atp/vec.h"
#include "op_kernel/atvoss/atp/placeholder.h"


using namespace AscendC;

template <typename U, typename T = float>
struct AbsDag {
    using OpCopyIn0 = AscendC::Bind<AscendC::Vec::CopyIn<U>, AscendC::Placeholder::In0<U>>;
    using OpCopyIn0Cast = AscendC::Bind<AscendC::Vec::Cast<T, U, 0>, OpCopyIn0>;
    using OpResult = AscendC::Bind<AscendC::Vec::Abs<T>, OpCopyIn0Cast>;
    using OpResultCast = AscendC::Bind<AscendC::Vec::Cast<U, T, 1>, OpResult>;
    using OpCopyOut = AscendC::Bind<AscendC::Vec::CopyOut<U>, AscendC::Placeholder::Out0<U>, OpResultCast>;

    using Outputs = AscendC::Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = AscendC::DAGSch<Outputs, void, MemCfg>;
};

#endif  // CANN_CUSTOM_OPS_ABS_DAG_H