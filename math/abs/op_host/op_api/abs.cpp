/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/license/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "level0/abs.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Abs);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_INT32};

static const std::initializer_list<op::DataType> ASCEND610LITE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT32};

static const std::initializer_list<op::DataType> ASCEND910B_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_INT32, DataType::DT_INT64};

static const std::initializer_list<op::DataType> ASCEND910_95_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16,
    DataType::DT_INT8, DataType::DT_INT16, DataType::DT_INT32, DataType::DT_INT64};

// 根据芯片类型、dtype判断算子是否支持aicore
static bool IsAiCoreSupport(const aclTensor* self) {
  if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_95) {
    return CheckType(self->GetDataType(), ASCEND910_95_AICORE_DTYPE_SUPPORT_LIST);
  }

  if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
      GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
    return CheckType(self->GetDataType(), ASCEND910B_AICORE_DTYPE_SUPPORT_LIST);
  }
  if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND610LITE) {
    return CheckType(self->GetDataType(), ASCEND610LITE_DTYPE_SUPPORT_LIST);
  }
  return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

static bool AbsInferShape(const op::Shape& selfShape, op::Shape& outShape) {
  outShape = selfShape;
  return true;
}

// AICORE算子kernel
static const aclTensor* AbsAiCore(const aclTensor* self, const aclTensor* out, aclOpExecutor* executor) {
  L0_DFX(AbsAiCore, self, out);

  // 使用框架宏ADD_TO_LAUNCHER_LIST_AICORE，将AiCore Abs算子加入任务队列
  // Abs是算子的OpType，self是算子的输入，out是算子的输出
  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Abs, OP_INPUT(self), OP_OUTPUT(out));
  OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AbsAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
    return nullptr);
  return out;
}

// AICPU算子kernel
static const aclTensor* AbsAiCpu(const aclTensor* self, const aclTensor* out, aclOpExecutor* executor) {
  L0_DFX(AbsAiCpu, self, out);

  // 使用框架宏ADD_TO_LAUNCHER_LIST_AICPU，将AiCpu Abs算子加入任务队列
  // Abs是算子的OpType，self是算子的输入，out是算子的输出
  static internal::AicpuTaskSpace space("Abs", ge::DEPEND_IN_SHAPE, true);
  auto ret = ADD_TO_LAUNCHER_LIST_AICPU(Abs, OP_ATTR_NAMES(), OP_INPUT(self), OP_OUTPUT(out));
  OP_CHECK(ret ==  ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AbsAiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."),
    return nullptr);
  return out;
}

const aclTensor* Abs(const aclTensor* self, aclOpExecutor* executor) {
  Shape outShape;
  if (!AbsInferShape(self->GetViewShape(), outShape)) {
    OP_LOGE(ACL_ERROR_INVALID_PARAM, "infer shape failed.");
    return nullptr;
  }

  auto out = executor->AllocTensor(outShape, self->GetDataType());

  if (IsAiCoreSupport(self)) {
    return AbsAiCore(self, out, executor);
  } else {
    return AbsAiCpu(self, out, executor);
  }

  return out;
}

}  // namespace l0op