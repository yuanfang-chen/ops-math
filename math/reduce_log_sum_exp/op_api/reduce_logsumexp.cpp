/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "reduce_logsumexp.h"

#include <vector>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

namespace l0op {
OP_TYPE_REGISTER(ReduceLogSumExp);

namespace {
static const aclTensor* GenerateDimTensor(const aclTensor* self, const aclIntArray* dim, aclOpExecutor* executor)
{
    if (dim->Size() == 0) {
        std::vector<int64_t> dimVector(self->GetViewShape().GetDimNum());
        for (size_t i = 0; i < dimVector.size(); ++i) {
            dimVector[i] = static_cast<int64_t>(i);
        }
        return executor->ConvertToTensor(dimVector.data(), dimVector.size(), op::DataType::DT_INT64);
    }
    return executor->ConvertToTensor(dim, op::DataType::DT_INT64);
}
}  // namespace

const aclTensor* ReduceLogSumExp(const aclTensor* self, const aclIntArray* dim, bool keepDim, aclOpExecutor* executor)
{
    L0_DFX(ReduceLogSumExp, self, dim, keepDim);

    if (self->GetViewShape().GetDimNum() == 0) {
        return self;
    }

    auto out = executor->AllocTensor(self->GetDataType(), op::Format::FORMAT_ND, op::Format::FORMAT_ND);
    auto dimTensor = GenerateDimTensor(self, dim, executor);
    OP_CHECK_NULL(dimTensor, return nullptr);

    auto ret = INFER_SHAPE(ReduceLogSumExp, OP_INPUT(self, dimTensor), OP_OUTPUT(out), OP_ATTR(keepDim));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ReduceLogSumExp InferShape failed.");
        return nullptr;
    }

    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(
        ReduceLogSumExp, op::AI_CORE, OP_INPUT(self, dimTensor), OP_ATTR(keepDim), OP_OUTPUT(out));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(
        retAicore != ACLNN_SUCCESS, return nullptr, "ReduceLogSumExp ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return out;
}
}  // namespace l0op
