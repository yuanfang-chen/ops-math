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
 * \file matrix_diag_infershape.cpp
 * \brief infershape func of MatrixDiag
 */
#include <cmath>
#include "runtime_util.h"
#include "op_const.h"
#include "op_util.h"
#include <climits>
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static graphStatus InferShape4MatrixDiag(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferShape4MatrixDiag start");
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    int32_t allDim = xShape->GetDimNum();
    int64_t xDimNum = xShape->GetDimNum() - 1;
    int64_t xDimNum1 = xShape->GetDim(xDimNum);
    for (int32_t i = 0; i < allDim; i++) {
        int64_t xDim = xShape->GetDim(i);
        yShape->SetDim(i, xDim);
    }
    yShape->SetDim(allDim, xDimNum1); // 设置输出shape
    OP_LOGD(context->GetNodeName(), "InferShape4MatrixDiag end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MatrixDiag).InferShape(InferShape4MatrixDiag);
} // namespace ops
