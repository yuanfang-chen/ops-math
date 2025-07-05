/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "is_finite.h"
#include "opdev/make_op_executor.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(IsFinite);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
  op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> AICORE_310P_DTYPE_SUPPORT_LIST = {
  op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

const aclTensor *IsFiniteAiCore(const aclTensor *self, aclTensor *out, aclOpExecutor *executor) {
  L0_DFX(IsFiniteAiCore, self, out);

  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(IsFinite, OP_INPUT(self), OP_OUTPUT(out));
  OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "IsFiniteAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."), return nullptr);
  return out;
}

const aclTensor *IsFiniteAiCpu(const aclTensor *self, aclTensor *out, aclOpExecutor *executor) {
  L0_DFX(IsFiniteAiCpu, self, out);

  static internal::AicpuTaskSpace space("IsFinite", ge::DEPEND_IN_SHAPE, true);
  auto ret = ADD_TO_LAUNCHER_LIST_AICPU(IsFinite, OP_ATTR_NAMES({"T"}), OP_INPUT(self),
                                        OP_OUTPUT(out), OP_ATTR(self->GetDataType()));
  OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "IsFiniteAiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."), return nullptr);
  return out;
}

const aclTensor *IsFinite(const aclTensor *self, aclOpExecutor *executor) {
  auto out = executor->AllocTensor(self->GetViewShape(), op::DataType::DT_BOOL, op::Format::FORMAT_ND);
  auto socVer = GetCurrentPlatformInfo().GetSocVersion();
  bool socSupported = (socVer == SocVersion::ASCEND910B || 
                       socVer == SocVersion::ASCEND910_93 ||
                       socVer == SocVersion::ASCEND910_95);
  if (socSupported && CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST)) {
    return IsFiniteAiCore(self, out, executor);
  } else if ((socVer == SocVersion::ASCEND310P) &&
       CheckType(self->GetDataType(), AICORE_310P_DTYPE_SUPPORT_LIST)) {
    return IsFiniteAiCore(self, out, executor);
  } else {
    return IsFiniteAiCpu(self, out, executor);
  }
}
} // namespace l0op
