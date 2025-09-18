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

#include "gcd.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(Gcd);

// AiCore支持的Gcd类型
static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT32, op::DataType::DT_INT16, op::DataType::DT_INT64};

// 判断走AiCore还是AiCPU
static bool IsAiCoreSupport(const aclTensor* self, const aclTensor* other)
{
    if (!CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST)) {
        return false;
    }
    if (other->GetDataType() != self->GetDataType()) {
        return false;
    }
    return true;
}

// AiCore的执行逻辑
static void GcdAiCore(const aclTensor* self, const aclTensor* other, aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(GcdAiCore, self, other, out);

    ADD_TO_LAUNCHER_LIST_AICORE(Gcd, OP_INPUT(self, other), OP_OUTPUT(out));
}

const aclTensor* Gcd(const aclTensor* self, const aclTensor* other, aclOpExecutor* executor)
{
    L0_DFX(Gcd, self, other);

    // 目前Gcd无AiCPU,仅支持AiCore
    if (!IsAiCoreSupport(self, other)) {
        return nullptr;
    }

    // 对self和other的shape进行broadcast
    op::Shape broadcastShape;
    if (!BroadcastInferShape(self->GetViewShape(), other->GetViewShape(), broadcastShape)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Self tensor shape:%s and other tensor shape:%s can't broadcast.",
            ToString(self->GetViewShape()).GetString(), ToString(other->GetViewShape()).GetString());
        return nullptr;
    }

    aclTensor* gcdOut = executor->AllocTensor(broadcastShape, self->GetDataType());
    if (gcdOut == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "[Gcd] alloc out tensor failed.");
        return gcdOut;
    }
    GcdAiCore(self, other, gcdOut, executor);
    return gcdOut;
}
} // namespace l0op
