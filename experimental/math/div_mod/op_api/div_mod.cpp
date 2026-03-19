/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * 目的：DivMod 的 L0 API 实现（op_api 层）。
 * 原因：封装同 shape 校验与 AICore 调度，返回 q/r 输出。
 * 时间：2026-01-23。
 */

#include "div_mod.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(DivMod);

using TensorPair = std::tuple<aclTensor*, aclTensor*>;

static inline TensorPair MakeNullPair()
{
    return TensorPair(nullptr, nullptr);
}

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

static inline const std::initializer_list<op::DataType>& GetAiCoreDtypeSupportList()
{
    return AICORE_DTYPE_SUPPORT_LIST;
}

static bool IsAiCoreSupport(const aclTensor* self)
{
    return CheckType(self->GetDataType(), GetAiCoreDtypeSupportList());
}

static std::tuple<aclTensor*, aclTensor*> DivModAiCore(
    const aclTensor* self, const aclTensor* other, aclTensor* qOut, aclTensor* rOut, aclOpExecutor* executor)
{
    L0_DFX(DivModAiCore, self, other, qOut, rOut);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(DivMod, OP_INPUT(self, other), OP_OUTPUT(qOut, rOut));
    OP_CHECK(
        ret == ACL_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "DivModAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return MakeNullPair());
    return TensorPair(qOut, rOut);
}

std::tuple<aclTensor*, aclTensor*> DivMod(const aclTensor* self, const aclTensor* other, aclOpExecutor* executor)
{
    if (self->GetViewShape() != other->GetViewShape()) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "DivMod requires same shape, got %s vs %s.",
            op::ToString(self->GetViewShape()).GetString(), op::ToString(other->GetViewShape()).GetString());
        return MakeNullPair();
    }

    auto qOut = executor->AllocTensor(self->GetViewShape(), self->GetDataType());
    auto rOut = executor->AllocTensor(self->GetViewShape(), self->GetDataType());
    if (!IsAiCoreSupport(self)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "DivMod only supports AiCore for current dtype.");
        return MakeNullPair();
    }
    return DivModAiCore(self, other, qOut, rOut, executor);
}

} // namespace l0op
