/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "div_no_nan.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(DivNoNan);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_BF16, op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT,
    op::DataType::DT_INT32, op::DataType::DT_UINT8,  op::DataType::DT_INT8};

static bool IsAiCoreSupport(const aclTensor* x1)
{
    return CheckType(x1->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

static const aclTensor* DivNoNanAiCore(const aclTensor* x1, const aclTensor* x2, aclTensor* y,
                                        aclOpExecutor* executor)
{
    L0_DFX(DivNoNanAiCore, x1, x2, y);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(DivNoNan, OP_INPUT(x1), OP_INPUT(x2), OP_OUTPUT(y));
    OP_CHECK(
        ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "DivNoNan ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return y;
}

static const aclTensor* DivNoNanAiCpu(const aclTensor* x1, const aclTensor* x2, aclTensor* y,
                                       aclOpExecutor* executor)
{
    L0_DFX(DivNoNanAiCpu, x1, x2, y);
    static internal::AicpuTaskSpace space("DivNoNan");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(DivNoNan, OP_ATTR_NAMES(), OP_INPUT(x1), OP_INPUT(x2), OP_OUTPUT(y));
    OP_CHECK(
        ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "DivNoNanAiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."),
        return nullptr);
    return y;
}

const aclTensor* DivNoNan(const aclTensor* x1, const aclTensor* x2, aclOpExecutor* executor)
{
    // The broadcast kernel handles shape differences internally;
    // allocate output with x1 shape as fallback (BroadcastSch computes true output shape).
    auto y = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType());
    if (IsAiCoreSupport(x1)) {
        return DivNoNanAiCore(x1, x2, y, executor);
    } else {
        return DivNoNanAiCpu(x1, x2, y, executor);
    }
}
} // namespace l0op
