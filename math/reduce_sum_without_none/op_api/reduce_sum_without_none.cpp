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
 * \file reduce_sum_without_none.cpp
 * \brief L0 operator implementation for reduce_sum_without_none
 */

#include "reduce_sum_without_none.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/data_type_utils.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ReduceSumWithoutNone);

// 数据类型支持列表（Phase 1: 仅支持 FP32，Phase 2 扩展到 FP16/BF16）
static const std::initializer_list<op::DataType> AICORE910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// 根据芯片类型、dtype 判断算子是否支持走 AiCore
static bool IsAiCoreSupport(const aclTensor* x)
{
    // 获取芯片架构
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    
    // Ascend910B (DAV_2201) 和 Ascend910_93 (DAV_3510, RegBase) 支持
    if (curArch == NpuArch::DAV_2201 || curArch == NpuArch::DAV_3510) {
        return CheckType(x->GetDataType(), AICORE910B_DTYPE_SUPPORT_LIST);
    }
    
    // 其他架构暂不支持
    return false;
}

// AiCore 算子 kernel
static const aclTensor* ReduceSumWithoutNoneAiCore(
    const aclTensor* x,
    const aclIntArray* axes,
    bool keepDims,
    const aclTensor* out,
    aclOpExecutor* executor)
{
    L0_DFX(ReduceSumWithoutNoneAiCore, x, axes, keepDims, out);
    
    // 调用 AiCore kernel
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ReduceSumWithoutNone,
        OP_ATTR(keepDims),
        OP_INPUT(x, axes),
        OP_OUTPUT(out));
    
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(
        ret != ACL_SUCCESS,
        return nullptr,
        "ReduceSumWithoutNone ADD_TO_LAUNCHER_LIST_AICORE failed.");
    
    return out;
}

const aclTensor* ReduceSumWithoutNone(
    const aclTensor* x,
    const aclIntArray* axes,
    bool keepDims,
    aclOpExecutor* executor)
{
    L0_DFX(ReduceSumWithoutNone, x, axes, keepDims);
    
    // [1] 参数校验
    OP_CHECK(x == nullptr, OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Input x is null."), return nullptr);
    OP_CHECK(axes == nullptr, OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Input axes is null."), return nullptr);
    OP_CHECK(executor == nullptr, OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Executor is null."), return nullptr);
    
    // [2] 检查输入维度（Phase 1: 仅支持 1D~3D）
    int64_t xDimNum = x->GetViewShape().GetDimNum();
    OP_CHECK(xDimNum < 1 || xDimNum > 3,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Input rank must be in [1, 3], but got %ld.", xDimNum),
        return nullptr);
    
    // [3] 平台适配：检查是否支持 AiCore
    if (!IsAiCoreSupport(x)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "ReduceSumWithoutNone not supported on this platform or dtype. "
            "Platform: %d, dtype: %d",
            GetCurrentPlatformInfo().GetCurNpuArch(),
            x->GetDataType());
        return nullptr;
    }
    
    // [4] 计算 output shape
    // 如果 axes 为空，则对所有轴归约（对齐 torch.nansum 行为）
    std::vector<int64_t> axesVec;
    if (axes->Size() == 0) {
        for (int64_t i = 0; i < xDimNum; ++i) {
            axesVec.push_back(i);
        }
    } else {
        for (uint64_t i = 0; i < axes->Size(); ++i) {
            int64_t axis = (*axes)[i];
            // 负索引转换
            if (axis < 0) {
                axis += xDimNum;
            }
            axesVec.push_back(axis);
        }
    }
    
    // 计算 output shape
    op::Shape outputShape;
    if (keepDims) {
        // keepDims=true: 保持维度，归约轴为 1
        for (int64_t i = 0; i < xDimNum; ++i) {
            if (std::find(axesVec.begin(), axesVec.end(), i) != axesVec.end()) {
                outputShape.AppendDim(1);
            } else {
                outputShape.AppendDim(x->GetViewShape().GetDim(i));
            }
        }
    } else {
        // keepDims=false: 移除归约轴
        for (int64_t i = 0; i < xDimNum; ++i) {
            if (std::find(axesVec.begin(), axesVec.end(), i) == axesVec.end()) {
                outputShape.AppendDim(x->GetViewShape().GetDim(i));
            }
        }
        // 如果所有轴都被归约，输出为标量（rank=0）
        // 不需要额外处理，outputShape 保持为空即可
    }
    
    // [5] 创建 output tensor
    const aclTensor* y = executor->AllocTensor(outputShape, x->GetDataType());
    OP_CHECK(y == nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocTensor failed."), return nullptr);
    
    // [6] 调用 AiCore kernel
    return ReduceSumWithoutNoneAiCore(x, axes, keepDims, y, executor);
}

}  // namespace l0op
