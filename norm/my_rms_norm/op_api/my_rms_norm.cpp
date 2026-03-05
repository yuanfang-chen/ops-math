/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "my_rms_norm.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(MyRmsNorm);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

inline static bool IsAiCoreSupport(const aclTensor* x)
{
    return CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

inline static const aclTensor* MyRmsNormAiCore(
    const aclTensor* x, const aclTensor* weight, double epsilon, aclTensor* y, aclOpExecutor* executor)
{
    L0_DFX(MyRmsNormAiCore, x, weight, epsilon, y);
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(MyRmsNorm, OP_INPUT(x, weight), OP_ATTR(epsilon), OP_OUTPUT(y));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(
        retAicore != ACLNN_SUCCESS, return nullptr, "MyRmsNorm ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return y;
}

inline static const aclTensor* MyRmsNormAiCpu(
    const aclTensor* x, const aclTensor* weight, double epsilon, aclTensor* y, aclOpExecutor* executor)
{
    L0_DFX(MyRmsNormAiCpu, x, weight, epsilon, y);
    static internal::AicpuTaskSpace space("MyRmsNorm", ge::DEPEND_IN_SHAPE, true);
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(MyRmsNorm, OP_ATTR_NAMES({"epsilon"}), OP_INPUT(x, weight), OP_OUTPUT(y));
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);
    return y;
}

const aclTensor* MyRmsNorm(const aclTensor* x, const aclTensor* weight, double epsilon, aclOpExecutor* executor)
{
    auto y = executor->AllocTensor(x->GetViewShape(), x->GetDataType(), op::Format::FORMAT_ND);
    CHECK_RET(y != nullptr, nullptr);

    if (IsAiCoreSupport(x)) {
        return MyRmsNormAiCore(x, weight, epsilon, y, executor);
    } else {
        return MyRmsNormAiCpu(x, weight, epsilon, y, executor);
    }
}

} // namespace l0op
