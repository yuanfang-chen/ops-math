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
 * \file reduce_mean_with_count_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "op_common/op_host/infershape_reduce_util.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t INPUT_INDEX_X = 0;
static constexpr int64_t INPUT_INDEX_COUNT = 1;
static constexpr int64_t INPUT_INDEX_COUNT_SUM = 2;

static constexpr int64_t ATTR_INDEX_AXES = 0;
static constexpr int64_t ATTR_INDEX_KEEP_DIMS = 1;

static constexpr int64_t OUTPUT_INDEX_Y = 0;


static ge::graphStatus InferShapeReduceMeanWithCount(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeReduceMeanWithCount");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(INPUT_INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* countShape = context->GetInputShape(INPUT_INDEX_COUNT);
    OP_CHECK_NULL_WITH_CONTEXT(context, countShape);
    const gert::Shape* countSumShape = context->GetInputShape(INPUT_INDEX_COUNT_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, countSumShape);

    // 属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto axesAttr = attrs->GetListInt(ATTR_INDEX_AXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesAttr);
    const bool* keepDimsAttr = attrs->GetBool(ATTR_INDEX_KEEP_DIMS);
    bool keepDims = (keepDimsAttr==nullptr) ? false : (*keepDimsAttr);

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_INDEX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // 填充输出shape大小
    ge::graphStatus inferStat;

    if(keepDims) {
        inferStat = Ops::Base::ReduceDimsWithKeepDims(xShape, axesAttr->GetData(), static_cast<int32_t>(axesAttr->GetSize()), yShape);
    } else {
        inferStat = Ops::Base::ReduceDimsWithoutKeepDims(xShape, axesAttr->GetData(), static_cast<int32_t>(axesAttr->GetSize()), yShape);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeReduceMeanWithCount");
    return inferStat;
}

IMPL_OP_INFERSHAPE(ReduceMeanWithCount).InferShape(InferShapeReduceMeanWithCount);
} // namespace ops