/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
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

#include "floordiv.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(FloorDiv);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, op::DataType::DT_INT32, op::DataType::DT_INT8,
    op::DataType::DT_UINT8, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND910_95_AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, op::DataType::DT_INT32, op::DataType::DT_INT8,
    op::DataType::DT_UINT8, op::DataType::DT_BF16, op::DataType::DT_INT64};


static inline const std::initializer_list<op::DataType>& GetAiCoreDtypeSupportListBySocVersion() {
    auto socVersion = GetCurrentPlatformInfo().GetSocVersion();
    switch (socVersion) {
        case SocVersion::ASCEND910_95: {
            return ASCEND910_95_AICORE_DTYPE_SUPPORT_LIST;
        }
        default: {
            return AICORE_DTYPE_SUPPORT_LIST;
        }
    }
}

// 根据芯片类型、dtype判断算子是否支持走aicore
static bool IsAiCoreSupport(const aclTensor *self) {
    return op::CheckType(self->GetDataType(), GetAiCoreDtypeSupportListBySocVersion());
}

// AICORE算子kernel
static const aclTensor *FloorDivAiCore(const aclTensor *self, const aclTensor *other, aclTensor *floorDivOut,
                                       aclOpExecutor *executor) {
    L0_DFX(FloorDivAiCore);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(FloorDiv, OP_INPUT(self, other), OP_OUTPUT(floorDivOut));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "FloorDivAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."), return nullptr);
    return floorDivOut;
}

// AICPU-tf算子kernel
static const aclTensor *FloorDivAiCpu(const aclTensor *self, const aclTensor *other, aclTensor *floorDivOut,
                                      aclOpExecutor *executor) {
    L0_DFX(FloorDivAiCpu);
    static internal::AicpuTaskSpace space("FloorDiv", ge::DEPEND_IN_SHAPE, true);
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(FloorDiv, OP_ATTR_NAMES(), OP_INPUT(self, other), OP_OUTPUT(floorDivOut));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "FloorDivAiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."), return nullptr);
    return floorDivOut;
}

const aclTensor *FloorDiv(const aclTensor *self, const aclTensor *other, aclOpExecutor *executor) {
    op::Shape broadcastShape;
    if (!BroadcastInferShape(self->GetViewShape(), other->GetViewShape(), broadcastShape)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Broadcast %s and %s failed.", op::ToString(self->GetViewShape()).GetString(),
                op::ToString(other->GetViewShape()).GetString());
        return nullptr;
    }
    auto out = executor->AllocTensor(broadcastShape, self->GetDataType());
    if (IsAiCoreSupport(self)) {
        return FloorDivAiCore(self, other, out, executor);
    } else {
        return FloorDivAiCpu(self, other, out, executor);
    }
}

}  // namespace l0op
