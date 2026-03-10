// /**
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// /* !
//  * \file erf_dag.h
//  * \brief
//  */

// #ifndef CANN_CUSTOM_OPS_ERF_DAG_H
// #define CANN_CUSTOM_OPS_ERF_DAG_H
 
// #include "op_kernel/atvoss/atp/dag.h"
// #include "op_kernel/atvoss/atp/vec.h"
// #include "op_kernel/atvoss/atp/placeholder.h"

// namespace ErfOp {
// using namespace AscendC;
// const int CAST_MODE_NONE = 0;
// const int CAST_MODE_RINT = 1;

// template <typename U, typename T = float>
// struct ErfDAG {
//     using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
//     using OpCopyIn0Cast = Bind<Vec::Cast<T, U, CAST_MODE_NONE>, OpCopyIn0>;
//     using OpResult = Bind<Vec::Erf<T>, OpCopyIn0Cast>;
//     using OpResultCast = Bind<Vec::Cast<U, T, CAST_MODE_RINT>, OpResult>;
//     using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpResultCast>;

//     using Outputs = Elems<OpCopyOut>;
//     using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
//     using OpDag = DAGSch<Outputs, void, MemCfg>;
// };
// } // namespace ErfOp

// #endif  // CANN_CUSTOM_OPS_ERF_DAG_H