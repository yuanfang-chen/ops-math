/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "nan_sum.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#include "op_api/aclnn_check.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(NanSum);

static const std::initializer_list<op::DataType> AICORE_950_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> AICORE_910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// 根据芯片类型和数据类型判断算子是否支持走aicore
static bool IsAiCoreSupport(const aclTensor* self)
{
    if (IsRegBase()) {
        return CheckType(self->GetDataType(), AICORE_950_DTYPE_SUPPORT_LIST);
    } else if (
        GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
        GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
        return CheckType(self->GetDataType(), AICORE_910B_DTYPE_SUPPORT_LIST);
    }
    return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

// AICPU算子kernel
static const aclTensor* NanSumAICpu(
    const aclTensor* self, const aclIntArray* dims, const bool keepDims, const aclTensor* out,
    aclOpExecutor* executor)
{
    L0_DFX(NanSumAICpu, self, dims, keepDims, out);
    static internal::AicpuTaskSpace space("NanSum", ge::DEPEND_IN_SHAPE, true);
    // 注意：aclIntArray 不支持 GetDataType，需要使用固定类型 INT64
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
        NanSum, OP_ATTR_NAMES({"keep_dims", "Tidx"}), OP_INPUT(self, dims), OP_OUTPUT(out),
        OP_ATTR(keepDims, (int64_t)0));  // Tidx 使用固定值 0 表示 int64 类型
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);
    return out;
}

// AICORE算子kernel
static const aclTensor* NanSumAICore(
    const aclTensor* self, const aclTensor* dimsTensor, const bool keepDims, bool noopWithEmptyAxes,
    const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(NanSumAICore, self, dimsTensor, keepDims, noopWithEmptyAxes, out);
    ADD_TO_LAUNCHER_LIST_AICORE(NanSum, OP_INPUT(self, dimsTensor), OP_OUTPUT(out), OP_ATTR(keepDims, noopWithEmptyAxes));
    return out;
}

const aclTensor* NanSum(const aclTensor* self, const aclIntArray* dims, const aclTensor* dimsTensor, const bool keepDims, aclOpExecutor* executor)
{
    std::cout << "[l0op] NanSum: entered" << std::endl;
    
    if (self->GetViewShape().GetDimNum() == 0) {
        return self;
    }
    
    std::cout << "[l0op] NanSum: allocating output tensor" << std::endl;
    auto out = executor->AllocTensor(self->GetDataType(), op::Format::FORMAT_ND, op::Format::FORMAT_ND);
    
    std::cout << "[l0op] NanSum: calling INFER_SHAPE" << std::endl;
    // dim为空时，默认保留所有轴
    bool noopWithEmptyAxes = true;
    INFER_SHAPE(NanSum, OP_INPUT(self, dimsTensor), OP_OUTPUT(out), OP_ATTR(keepDims, noopWithEmptyAxes));

    std::cout << "[l0op] NanSum: INFER_SHAPE done, checking IsAiCoreSupport" << std::endl;
    if (IsAiCoreSupport(self)) {
        std::cout << "[l0op] NanSum: using AICORE kernel" << std::endl;
        return NanSumAICore(self, dimsTensor, keepDims, noopWithEmptyAxes, out, executor);
    }
    std::cout << "[l0op] NanSum: using AICPU kernel" << std::endl;
    return NanSumAICpu(self, dims, keepDims, out, executor);
}
} // namespace l0op
