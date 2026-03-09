/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_my_apply_adamw.h"
#include "my_apply_adamw.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "op_api/aclnn_check.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// 支持的数据类型列表
static const std::initializer_list<DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};

static const std::initializer_list<DataType> ASCEND910_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16};

// 根据芯片类型获取支持的数据类型列表
static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch == NpuArch::DAV_2201 || IsRegBase(npuArch)) {
        return ASCEND910B_DTYPE_SUPPORT_LIST;
    } else {
        return ASCEND910_DTYPE_SUPPORT_LIST;
    }
}

// 检查空张量
static bool HasEmptyTensor(const aclTensor* var, const aclTensor* grad, 
                          const aclTensor* expAvg, const aclTensor* expAvgSq)
{
    return var->IsEmpty() || grad->IsEmpty() || expAvg->IsEmpty() || expAvgSq->IsEmpty();
}

// 检查空指针
static bool CheckNotNull(const aclTensor* var, const aclTensor* grad, 
                        const aclTensor* expAvg, const aclTensor* expAvgSq,
                        const aclTensor* varOut, const aclTensor* expAvgOut, 
                        const aclTensor* expAvgSqOut)
{
    OP_CHECK_NULL(var, return false);
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(expAvg, return false);
    OP_CHECK_NULL(expAvgSq, return false);
    OP_CHECK_NULL(varOut, return false);
    OP_CHECK_NULL(expAvgOut, return false);
    OP_CHECK_NULL(expAvgSqOut, return false);
    return true;
}

// 检查数据类型
static bool CheckDtypeValid(const aclTensor* var, const aclTensor* grad, 
                           const aclTensor* expAvg, const aclTensor* expAvgSq,
                           const aclTensor* varOut, const aclTensor* expAvgOut, 
                           const aclTensor* expAvgSqOut)
{
    auto supportList = GetDtypeSupportList();
    
    // 检查所有输入的数据类型是否在支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(var, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(grad, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(expAvg, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(expAvgSq, supportList, return false);
    
    // 检查所有张量的数据类型是否一致
    auto varDtype = var->GetDataType();
    OP_CHECK_DTYPE_NOT_MATCH(grad, varDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(expAvg, varDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(expAvgSq, varDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(varOut, varDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(expAvgOut, varDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(expAvgSqOut, varDtype, return false);
    
    return true;
}

// 检查格式
static bool CheckFormat(const aclTensor* var, const aclTensor* grad, 
                       const aclTensor* expAvg, const aclTensor* expAvgSq,
                       const aclTensor* varOut, const aclTensor* expAvgOut, 
                       const aclTensor* expAvgSqOut)
{
    // 检查格式是否为私有格式
    if (IsPrivateFormat(var->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format only support ND、NCHW、NHWC、HWCN、NDHWC、NCDHW.");
        return false;
    }
    
    // 检查所有张量的格式是否一致
    auto varFormat = var->GetStorageFormat();
    if (grad->GetStorageFormat() != varFormat ||
        expAvg->GetStorageFormat() != varFormat ||
        expAvgSq->GetStorageFormat() != varFormat ||
        varOut->GetStorageFormat() != varFormat ||
        expAvgOut->GetStorageFormat() != varFormat ||
        expAvgSqOut->GetStorageFormat() != varFormat) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of all tensors should be equal.");
        return false;
    }
    
    return true;
}

// 检查shape
static bool CheckShape(const aclTensor* var, const aclTensor* grad, 
                      const aclTensor* expAvg, const aclTensor* expAvgSq,
                      const aclTensor* varOut, const aclTensor* expAvgOut, 
                      const aclTensor* expAvgSqOut)
{
    // 所有张量的维度都不能超过8
    OP_CHECK_MAX_DIM(var, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(grad, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(expAvg, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(expAvgSq, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(varOut, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(expAvgOut, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(expAvgSqOut, ACLNN_MAX_SHAPE_RANK, return false);
    
    // 所有张量的shape必须一致
    OP_CHECK_SHAPE_NOT_EQUAL(var, grad, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(var, expAvg, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(var, expAvgSq, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(var, varOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(var, expAvgOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(var, expAvgSqOut, return false);
    
    return true;
}

// 检查标量参数
static bool CheckScalarParams(double learningRate, double beta1, double beta2, 
                             double epsilon, double weightDecay, int64_t step)
{
    if (learningRate <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "learning_rate must > 0, got %f", learningRate);
        return false;
    }
    if (beta1 < 0 || beta1 >= 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta1 must in [0, 1), got %f", beta1);
        return false;
    }
    if (beta2 < 0 || beta2 >= 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta2 must in [0, 1), got %f", beta2);
        return false;
    }
    if (epsilon <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "epsilon must > 0, got %f", epsilon);
        return false;
    }
    if (weightDecay < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight_decay must >= 0, got %f", weightDecay);
        return false;
    }
    if (step < 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "step must >= 1, got %ld", step);
        return false;
    }
    return true;
}

// 参数检查
static aclnnStatus CheckParams(const aclTensor* var, const aclTensor* grad, 
                              const aclTensor* expAvg, const aclTensor* expAvgSq,
                              double learningRate, double beta1, double beta2, 
                              double epsilon, double weightDecay, int64_t step,
                              const aclTensor* varOut, const aclTensor* expAvgOut, 
                              const aclTensor* expAvgSqOut)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(var, grad, expAvg, expAvgSq, varOut, expAvgOut, expAvgSqOut), 
              ACLNN_ERR_PARAM_NULLPTR);
    
    // 2. 检查输入的数据类型是否在API支持的数据类型范围内
    CHECK_RET(CheckDtypeValid(var, grad, expAvg, expAvgSq, varOut, expAvgOut, expAvgSqOut), 
              ACLNN_ERR_PARAM_INVALID);
    
    // 3. 检查数据格式是否支持
    CHECK_RET(CheckFormat(var, grad, expAvg, expAvgSq, varOut, expAvgOut, expAvgSqOut), 
              ACLNN_ERR_PARAM_INVALID);
    
    // 4. 检查shape是否满足约束
    CHECK_RET(CheckShape(var, grad, expAvg, expAvgSq, varOut, expAvgOut, expAvgSqOut), 
              ACLNN_ERR_PARAM_INVALID);
    
    // 5. 检查标量参数
    CHECK_RET(CheckScalarParams(learningRate, beta1, beta2, epsilon, weightDecay, step), 
              ACLNN_ERR_PARAM_INVALID);
    
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMyApplyAdamwGetWorkspaceSize(
    const aclTensor* var,
    const aclTensor* grad,
    const aclTensor* expAvg,
    const aclTensor* expAvgSq,
    double learningRate,
    double beta1,
    double beta2,
    double epsilon,
    double weightDecay,
    int64_t step,
    aclTensor* varOut,
    aclTensor* expAvgOut,
    aclTensor* expAvgSqOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMyApplyAdamw, 
                   DFX_IN(var, grad, expAvg, expAvgSq), 
                   DFX_OUT(varOut, expAvgOut, expAvgSqOut));
    
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    
    // 参数检查
    auto ret = CheckParams(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, 
                          epsilon, weightDecay, step, varOut, expAvgOut, expAvgSqOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    
    // 空Tensor处理
    if (HasEmptyTensor(var, grad, expAvg, expAvgSq)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    
    // 输入张量如果非连续，需要转换
    auto varContiguous = l0op::Contiguous(var, uniqueExecutor.get());
    CHECK_RET(varContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto gradContiguous = l0op::Contiguous(grad, uniqueExecutor.get());
    CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto expAvgContiguous = l0op::Contiguous(expAvg, uniqueExecutor.get());
    CHECK_RET(expAvgContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto expAvgSqContiguous = l0op::Contiguous(expAvgSq, uniqueExecutor.get());
    CHECK_RET(expAvgSqContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // 调用l0算子MyApplyAdamw进行计算
    auto [varResult, expAvgResult, expAvgSqResult] = l0op::MyApplyAdamw(
        varContiguous, gradContiguous, expAvgContiguous, expAvgSqContiguous,
        learningRate, beta1, beta2, epsilon, weightDecay, step,
        varOut, expAvgOut, expAvgSqOut, uniqueExecutor.get());
    
    CHECK_RET(varResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(expAvgResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(expAvgSqResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // 如果输出是非连续Tensor，需要把计算完的连续Tensor转非连续
    // 注意：对于原地更新算子，输出张量已经通过l0op::MyApplyAdamw直接写入
    
    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMyApplyAdamw(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMyApplyAdamw);
    
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif