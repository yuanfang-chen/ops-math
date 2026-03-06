/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_reduce_sum_without_none.h"
#include "reduce_sum_without_none.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/shape_utils.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_check.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// Phase 1: 仅支持 FP32 数据类型
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT
};

// 参数非空检查
static bool CheckNotNull(
    const aclTensor* self,
    const aclIntArray* dims,
    const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(dims, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

// 数据类型检查
static bool CheckDtypeValid(
    const aclTensor* self,
    const aclTensor* out)
{
    // 检查 self 和 out 的数据类型是否在支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return false);
    
    // 检查 self 和 out 数据类型是否一致
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return false);
    
    return true;
}

// 维度检查
static bool CheckMaxDimension(const aclTensor* self)
{
    // Phase 1: 仅支持 1D~3D
    int64_t dimNum = self->GetViewShape().GetDimNum();
    if (dimNum < 1 || dimNum > 3) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "Input rank must be in [1, 3], but got %ld", dimNum);
        return false;
    }
    return true;
}

// axes 值检查
static bool CheckAxesValid(
    const aclTensor* self,
    const aclIntArray* dims)
{
    int64_t dimNum = self->GetViewShape().GetDimNum();
    std::set<int64_t> axesSet;
    
    for (uint64_t i = 0; i < dims->Size(); ++i) {
        int64_t axis = (*dims)[i];
        
        // 负索引转换
        int64_t posAxis = axis;
        if (axis < 0) {
            posAxis = axis + dimNum;
        }
        
        // 检查范围
        if (posAxis < 0 || posAxis >= dimNum) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "axis value %ld out of range [%ld, %ld)", axis, -dimNum, dimNum);
            return false;
        }
        
        // 检查重复
        if (axesSet.count(posAxis) > 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "axes values must be unique, but axis %ld is duplicated", axis);
            return false;
        }
        
        axesSet.insert(posAxis);
    }
    
    return true;
}

// output shape 检查
static bool CheckOutputShape(
    const aclTensor* self,
    const aclIntArray* dims,
    bool keepDims,
    const aclTensor* out)
{
    int64_t xDimNum = self->GetViewShape().GetDimNum();
    int64_t yDimNum = out->GetViewShape().GetDimNum();
    
    // 计算 axes 数量
    int64_t axesNum = (dims->Size() == 0) ? xDimNum : dims->Size();
    
    // 检查 output rank
    int64_t expectedRank = keepDims ? xDimNum : (xDimNum - axesNum);
    if (expectedRank < 0) {
        expectedRank = 0;
    }
    
    if (yDimNum != expectedRank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "output rank mismatch, expected %ld but got %ld", expectedRank, yDimNum);
        return false;
    }
    
    return true;
}

aclnnStatus aclnnReduceSumWithoutNoneGetWorkspaceSize(
    const aclTensor* self,
    const aclIntArray* dims,
    bool keepDims,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    // [1] DFX 日志
    L2_DFX_PHASE_1(aclnnReduceSumWithoutNone, DFX_IN(self, dims, keepDims), DFX_OUT(out));
    
    CHECK_RET(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    
    // [2] 创建 executor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    
    // [3] 参数非空检查
    if (!CheckNotNull(self, dims, out)) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    
    // [4] 数据类型检查
    if (!CheckDtypeValid(self, out)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    // [5] 维度检查
    if (!CheckMaxDimension(self)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    // [6] axes 值检查
    if (!CheckAxesValid(self, dims)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    // [7] output shape 检查
    if (!CheckOutputShape(self, dims, keepDims, out)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    // [8] 空 tensor 快速返回
    if (self->IsEmpty()) {
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    
    // [9] 固定写法，将输入self转换成连续的tensor
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // [10] 调用 L0 算子
    const aclTensor* y = l0op::ReduceSumWithoutNone(
        selfContiguous, dims, keepDims, uniqueExecutor.get());
    CHECK_RET(y != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // [11] 检查输出 tensor 是否匹配
    if (y->GetViewShape() != out->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "output shape mismatch");
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    // [12] 固定写法，将计算结果拷贝到输出out上，out可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(y, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // [13] 计算 workspace 大小并释放 executor
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnReduceSumWithoutNone(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    // DFX 日志
    L2_DFX_PHASE_2(aclnnReduceSumWithoutNone);
    
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    
    // 执行计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
