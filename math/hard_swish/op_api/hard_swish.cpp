/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hard_swish.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(HardSwish);

static const std::initializer_list<op::DataType> ASCEND910B_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16};

static bool IsAiCoreSupport(const aclTensor* self)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch == NpuArch::DAV_2201 || npuArch == NpuArch::DAV_2002 || 
        npuArch == NpuArch::DAV_2003 || npuArch == NpuArch::DAV_2004 ||
        npuArch == NpuArch::DAV_2006) {
        return CheckType(self->GetDataType(), ASCEND910B_AICORE_DTYPE_SUPPORT_LIST);
    }
    return CheckType(self->GetDataType(), ASCEND910B_AICORE_DTYPE_SUPPORT_LIST);
}

static bool HardSwishInferShape(const op::Shape& selfShape, op::Shape& outShape)
{
    outShape = selfShape;
    return true;
}

static const aclTensor* HardSwishAiCore(const aclTensor* self, const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(HardSwishAiCore, self, out);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(HardSwish, OP_INPUT(self), OP_OUTPUT(out));
    OP_CHECK(
        ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "HardSwishAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return out;
}

const aclTensor* HardSwish(const aclTensor* self, aclOpExecutor* executor)
{
    Shape outShape;
    const aclTensor* out = nullptr;
    if (!HardSwishInferShape(self->GetViewShape(), outShape)) {
        OP_LOGE(ACL_ERROR_INVALID_PARAM, "infer shape failed.");
        return nullptr;
    }
    out = executor->AllocTensor(outShape, self->GetDataType());

    if (IsAiCoreSupport(self)) {
        return HardSwishAiCore(self, out, executor);
    } else {
        OP_LOGE(ACL_ERROR_INVALID_PARAM, "hard_swish only support ascend910b with fp16/fp32.");
        return nullptr;
    }

    return out;
}

} // namespace l0op
