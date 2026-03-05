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
 * \file reduce_sum_without_none_infershape.cpp
 * \brief infer shape for reduce sum without none op
 */

#include "op_api/infershape_reduce_util.h"
#include "register/op_impl_registry.h"

using namespace ge;
using namespace Ops::Base;

namespace ops {

static ge::graphStatus InferShape4ReduceSumWithoutNone(gert::InferShapeContext* context)
{
    // 复用 Reduce 类算子的通用 InferShape 实现
    return Ops::Base::InferShape4Reduce(context);
}

IMPL_OP_INFERSHAPE(ReduceSumWithoutNone)
    .InferShape(InferShape4ReduceSumWithoutNone)
    .InputsDataDependency({1});  // axes 输入依赖

}  // namespace ops
