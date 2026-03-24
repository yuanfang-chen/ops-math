/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "real.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(Real);

static const std::initializer_list<DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_COMPLEX32, DataType::DT_COMPLEX64, DataType::DT_FLOAT16, DataType::DT_FLOAT};

static const std::initializer_list<DataType> AICORE_910B_DTYPE_SUPPORT_LIST = {
    DataType::DT_COMPLEX32, DataType::DT_COMPLEX64, DataType::DT_COMPLEX128, DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_BF16};

// 根据芯片类型、dtype判断算子是否支持走aicore
static inline bool IsAiCoreSupport(DataType inputDtype) {
  if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
      GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
    return CheckType(inputDtype, AICORE_910B_DTYPE_SUPPORT_LIST);
  }
  return CheckType(inputDtype, AICORE_DTYPE_SUPPORT_LIST);
}

// AICORE算子kernel
static inline const aclTensor* RealAiCore(const aclTensor* input, aclTensor* output, aclOpExecutor* executor) {
  L0_DFX(RealAiCore, input, output);
  // 使用框架宏ADD_TO_LAUNCHER_LIST_AICORE，将AiCore Real算子加入任务队列
  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Real, OP_INPUT(input), OP_OUTPUT(output));
  OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "RealAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."), return nullptr);
  return output;
}

// AICPU算子kernel
static inline const aclTensor* RealAiCpu(const aclTensor* input, aclTensor* output, aclOpExecutor* executor) {
  L0_DFX(RealAiCpu, input, output);
  // 使用框架宏ADD_TO_LAUNCHER_LIST_AICPU，将AiCpu Real算子加入任务队列
  static internal::AicpuTaskSpace space("Real");
  auto ret = ADD_TO_LAUNCHER_LIST_AICPU(Real, OP_ATTR_NAMES(), OP_INPUT(input), OP_OUTPUT(output));
  OP_CHECK(ret ==  ACL_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "RealAiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."), return nullptr);
  return output;
}

const aclTensor* Real(const aclTensor* input, aclOpExecutor* executor) {
  // Real算子的输出类型取决于输入类型
  // complex32 -> float16, complex64 -> float, complex128 -> double, float16 -> float16, float -> float
  DataType outputDtype;
  DataType inputDtype = input->GetDataType();

  if (inputDtype == DataType::DT_COMPLEX32) {
    outputDtype = DataType::DT_FLOAT16;
  } else if (inputDtype == DataType::DT_COMPLEX64) {
    outputDtype = DataType::DT_FLOAT;
  } else if (inputDtype == DataType::DT_COMPLEX128) {
    outputDtype = DataType::DT_DOUBLE;
  } else if (inputDtype == DataType::DT_FLOAT16) {
    outputDtype = DataType::DT_FLOAT16;
  } else if (inputDtype == DataType::DT_FLOAT) {
    outputDtype = DataType::DT_FLOAT;
  } else {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Real: unsupported input dtype %d", static_cast<int>(inputDtype));
    return nullptr;
  }

  auto output = executor->AllocTensor(input->GetViewShape(), outputDtype);

  if (IsAiCoreSupport(inputDtype)) {
    return RealAiCore(input, output, executor);
  } else {
    return RealAiCpu(input, output, executor);
  }
}
}  // namespace l0op
