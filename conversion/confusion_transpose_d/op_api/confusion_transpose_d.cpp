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

#include "level0/confusion_transpose.h"

#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "runtime/context.h"
#include "runtime/rt.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(ConfusionTransposeD);

const aclTensor* ConfusionTransposeD(
    const aclTensor* x, const aclIntArray* perm, const aclIntArray* shape, bool transpose_first, aclTensor* out,
    aclOpExecutor* executor)
{
    L0_DFX(ConfusionTransposeD);
    static internal::AicpuTaskSpace space("CacheVerification");
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ConfusionTransposeD, OP_INPUT(x), OP_OUTPUT(out), OP_ATTR(perm, shape, transpose_first));
    OP_CHECK(
        (ret == ACLNN_SUCCESS), OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ConfusionTransposeD launch failed."), return nullptr);
    return out;
}
} // namespace l0op