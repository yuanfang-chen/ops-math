/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hard_swish_v2.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_check.h"

using namespace op;
namespace l0op {

OP_TYPE_REGISTER(HardSwishV2);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

static const std::initializer_list<op::DataType> AICORE_910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// 根据芯片类型、dtype判断算子是否支持走aicore
static bool IsAiCoreSupport(const aclTensor* self)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    auto dtype = self->GetDataType();
    
    // 910B系列芯片直接支持 BF16
    if (curArch == NpuArch::DAV_2201 || IsRegBase(curArch)) {
        // 对于910B，支持 FLOAT, FLOAT16, BF16
        if (dtype == op::DataType::DT_FLOAT || 
            dtype == op::DataType::DT_FLOAT16 ||
            dtype == op::DataType::DT_BF16) {
            return true;
        }
        return false;
    }
    
    // 其他芯片只支持 FLOAT 和 FLOAT16
    if (dtype == op::DataType::DT_FLOAT || dtype == op::DataType::DT_FLOAT16) {
        return true;
    }
    return false;
}

static const aclTensor* HardSwishV2AiCore(const aclTensor* self, aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(HardSwishV2AiCore, self, out);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(HardSwishV2, OP_INPUT(self), OP_OUTPUT(out));
    OP_CHECK(
        ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "HardSwishV2 ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return out;
}

const aclTensor* HardSwishV2(const aclTensor* self, aclOpExecutor* executor)
{
    auto out = executor->AllocTensor(self->GetViewShape(), self->GetDataType());

    if (IsAiCoreSupport(self)) {
        return HardSwishV2AiCore(self, out, executor);
    } else {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "HardSwishV2 does not support this dtype or arch.");
        return nullptr;
    }
}
} // namespace l0op
