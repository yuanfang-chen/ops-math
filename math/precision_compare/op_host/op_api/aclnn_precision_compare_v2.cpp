/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_precision_compare_v2.h"
#include "precision_compare.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "precision_compare_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif
static const uint32_t OFFLINE_DETECT_TYPE = 2;

static aclnnStatus CheckParams(const aclTensor *golden, const aclTensor *realdata, const uint32_t detect_type,
                               const aclTensor *out) {
  auto check_ret = PrecisionCompareCheckParams(golden, realdata, out);
  CHECK_RET(check_ret == ACLNN_SUCCESS, check_ret);
  if (detect_type > OFFLINE_DETECT_TYPE) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The detect_type is only supported 0/1/2, but is %u", detect_type);
    return ACLNN_ERR_PARAM_INVALID;
  }
  return ACLNN_SUCCESS;
}

ACLNN_API aclnnStatus aclnnPrecisionCompareV2GetWorkspaceSize(const aclTensor* golden, const aclTensor* realdata,
                                                              uint32_t detect_type, aclTensor* out,
                                                              uint64_t* workspaceSize, aclOpExecutor** executor) {
  L2_DFX_PHASE_1(aclnnPrecisionCompareV2, DFX_IN(golden, realdata, detect_type), DFX_OUT(out));
  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

  auto ret = CheckParams(golden, realdata, detect_type, out);
  CHECK_RET(ret == ACLNN_SUCCESS, ret);
  if (golden->IsEmpty() || realdata->IsEmpty() || out->IsEmpty()) {
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
  }

  // 固定写法，将输入golden转换成连续的tensor
  auto benchMarkContiguous = l0op::Contiguous(golden, uniqueExecutor.get());
  CHECK_RET(benchMarkContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  // 固定写法，将输入realdata转换成连续的tensor
  auto realDataContiguous = l0op::Contiguous(realdata, uniqueExecutor.get());
  CHECK_RET(realDataContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto compOut =
      l0op::PrecisionCompare(benchMarkContiguous, realDataContiguous, out, detect_type, uniqueExecutor.get());
  CHECK_RET(compOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

ACLNN_API aclnnStatus aclnnPrecisionCompareV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnPrecisionCompareV2);
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif