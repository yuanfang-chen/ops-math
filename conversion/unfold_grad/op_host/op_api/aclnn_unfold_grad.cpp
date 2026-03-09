/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_unfold_grad.h"
#include "unfold_grad.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/shape_utils.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "op_api/op_api_def.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

constexpr size_t MIN_SUPPORT_DIMS_NUMS_FOR_UNFOLD_GRAD = 1;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT,     op::DataType::DT_FLOAT16,  op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> INPUT_SIZES_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT64};

static bool CheckNotNull(const aclTensor *gradIn, const aclTensor *inputSizes, const aclTensor *out) {
  OP_CHECK_NULL(gradIn, return false);
  OP_CHECK_NULL(inputSizes, return false);
  OP_CHECK_NULL(out, return false);
  return true;
}

static bool CheckShapeValid(const aclTensor *gradIn, const aclTensor *inputSizes, const aclTensor *out)
{
    // 检查维度是否小于等于8
    OP_CHECK_MAX_DIM(gradIn, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(inputSizes, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(out, MAX_SUPPORT_DIMS_NUMS, return false);

    // 检查维度是否大于等于1
    OP_CHECK_MIN_DIM(gradIn, MIN_SUPPORT_DIMS_NUMS_FOR_UNFOLD_GRAD, return false);
    OP_CHECK_MIN_DIM(inputSizes, MIN_SUPPORT_DIMS_NUMS_FOR_UNFOLD_GRAD, return false);
    OP_CHECK_MIN_DIM(out, MIN_SUPPORT_DIMS_NUMS_FOR_UNFOLD_GRAD, return false);

    // 检查gradIn的维度是否等于inputSizes的维度 + 1
    int64_t gradInDimNum = gradIn->GetViewShape().GetDimNum();
    int64_t inputSizesDimNum = inputSizes->GetViewShape().GetDimNum();
    if (gradInDimNum != inputSizesDimNum + 1) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dim of gradIn [%ld] must be equal to (dim of inputSizes + 1) [%ld].",
            gradInDimNum, inputSizesDimNum);
        return false;
    }

    return true;
}

static bool CheckDtypeValid(const aclTensor *gradIn, const aclTensor *inputSizes, const aclTensor *out) {
  OP_CHECK_DTYPE_NOT_SUPPORT(gradIn, DTYPE_SUPPORT_LIST, return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(inputSizes, INPUT_SIZES_DTYPE_SUPPORT_LIST, return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return false);
  return true;
}

static aclnnStatus CheckParams(
    const aclTensor* gradIn, const aclTensor* inputSizes, int64_t dim, int64_t size, int64_t step, 
    const aclTensor* out) {
  CHECK_RET(CheckNotNull(gradIn, inputSizes, out), ACLNN_ERR_INNER_NULLPTR);

  CHECK_RET(CheckDtypeValid(gradIn, inputSizes, out), ACLNN_ERR_PARAM_INVALID);

  CHECK_RET(CheckShapeValid(gradIn, inputSizes, out), ACLNN_ERR_PARAM_INVALID);
 
  int64_t dimNum = inputSizes->GetViewShape().GetDimNum();
  CHECK_RET(dim >= 0 && dim < dimNum, ACLNN_ERR_PARAM_INVALID);

  CHECK_RET(size > 0, ACLNN_ERR_PARAM_INVALID);

  CHECK_RET(step > 0, ACLNN_ERR_PARAM_INVALID);

  return ACLNN_SUCCESS;
}

aclnnStatus aclnnUnfoldGradGetWorkspaceSize(
    const aclTensor* gradIn, const aclTensor* inputSizes, int64_t dim, int64_t size, int64_t step, 
    const aclTensor* out, uint64_t *workspaceSize, aclOpExecutor **executor) {
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
  
    L2_DFX_PHASE_1(aclnnUnfold, DFX_IN(gradIn, inputSizes, dim, size, step), DFX_OUT(out));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(gradIn, inputSizes, dim, size, step, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (gradIn->IsEmpty() || inputSizes->IsEmpty()) {
        // 根据实际支持情况补充
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入转换成连续的tensor
    auto gradInContiguous = l0op::Contiguous(gradIn, uniqueExecutor.get());
    CHECK_RET(gradInContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto inputSizesContiguous = l0op::Contiguous(inputSizes, uniqueExecutor.get());
    CHECK_RET(inputSizesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto unfoldGradOut = l0op::UnfoldGrad(gradInContiguous, inputSizesContiguous, dim, size, step, uniqueExecutor.get());
    CHECK_RET(unfoldGradOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto outCast = l0op::Cast(unfoldGradOut, gradInContiguous->GetDataType(), uniqueExecutor.get());
    CHECK_RET(outCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出out上，out可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(outCast, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnUnfoldGrad(void *workspace, uint64_t workspaceSize,
                          aclOpExecutor *executor, aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnUnfoldGrad);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}


#ifdef __cplusplus
}
#endif

