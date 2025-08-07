/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#include "right_shift.h"
#include "opdev/make_op_executor.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(RightShift);

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT8, op::DataType::DT_INT16,
    op::DataType::DT_INT32, op::DataType::DT_INT64,
    op::DataType::DT_UINT8, op::DataType::DT_UINT16,
    op::DataType::DT_UINT32, op::DataType::DT_UINT64};
 
bool IsSupported(const aclTensor* x, const aclTensor* y) {
    if (!op::CheckType(x->GetDataType(), DTYPE_SUPPORT_LIST)) {
        return false;
    }
    if (!op::CheckType(y->GetDataType(), DTYPE_SUPPORT_LIST)) {
        return false;
    }
    return true;
}


const aclTensor* RightShift(const aclTensor* x, const aclTensor* y, aclOpExecutor* executor) {
    auto z = executor->AllocTensor(x->GetViewShape(), x->GetDataType());
    CHECK_RET(z != nullptr, nullptr);
    if (!IsSupported(x, y)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The input dtype for rightshift is not supported。");
        return nullptr;
    }

    L0_DFX(RightShift, x, y, z);

    static internal::AicpuTaskSpace space("RightShift");
    ADD_TO_LAUNCHER_LIST_AICPU(RightShift, OP_ATTR_NAMES(),
                                        OP_INPUT(x, y),
                                        OP_OUTPUT(z));
    return z;
}
 
}  // namespace l0op