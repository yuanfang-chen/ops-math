/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * ile hard_swish_grad_custom_dag.h
 * rief hard swish grad custom dag
 */

#ifndef HARD_SWISH_GRAD_CUSTOM_DAG_H
#define HARD_SWISH_GRAD_CUSTOM_DAG_H

#include "atvoss/util/elems.h"
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

namespace HardSwishGradCustom {
using namespace AscendC;

struct HardSwishGradCustomOp {
    template <typename T>
    static __aicore__ void Apply(Vec<T>& dx, const Vec<T>& dy, const Vec<T>& x) {
        Vec<T> x_plus_3 = x + T(3.0f);
        Vec<T> relu6 = Vec<T>::Max(Vec<T>(0.0f), Vec<T>::Min(x_plus_3, Vec<T>(6.0f)));
        Vec<T> grad = dy * (relu6 / T(6.0f) + (x_plus_3 > T(0.0f) && x_plus_3 < T(6.0f)) * x / T(6.0f));
        dx = grad;
    }
};

template <typename T>
struct HardSwishGradCustomDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;  // dy
    using OpCopyIn1 = Bind<Vec::CopyIn<T>, Placeholder::In1<T>>;  // x
    using OpHardSwishGrad = Bind<HardSwishGradCustomOp, Placeholder::Out0<T>, OpCopyIn0, OpCopyIn1>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpHardSwishGrad>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

graphStatus Run(gert::ComputeContext* context) {
    auto input0 = context->GetInputTensor(0);
    auto input1 = context->GetInputTensor(1);
    auto output0 = context->GetOutputTensor(0);
    
    if (input0->GetDataType() == ge::DT_FLOAT16) {
        return RunImpl<half>(context);
    } else if (input0->GetDataType() == ge::DT_FLOAT) {
        return RunImpl<float>(context);
    } else if (input0->GetDataType() == ge::DT_BF16) {
        return RunImpl<bfloat16>(context);
    }
    return ge::GRAPH_FAILED;
}

template <typename T>
graphStatus RunImpl(gert::ComputeContext* context) {
    using Dag = HardSwishGradCustomDag<T>::OpDag;
    Dag dag;
    return dag.Run(context);
}
}  // namespace HardSwishGradCustom

#endif  // HARD_SWISH_GRAD_CUSTOM_DAG_H