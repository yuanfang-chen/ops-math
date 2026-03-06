/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "my_tensor_equal.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MyTensorEqual);

static const std::initializer_list<op::DataType> ARCH32_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
    op::DataType::DT_INT8, op::DataType::DT_INT16, op::DataType::DT_INT32};

static bool IsAiCoreSupport(const aclTensor* self) {
    return CheckType(self->GetDataType(), ARCH32_DTYPE_SUPPORT_LIST);
}

static const aclTensor* MyTensorEqualAiCore(const aclTensor* self, const aclTensor* other,
                                            aclTensor* eqOut, aclOpExecutor* executor) {
    L0_DFX(MyTensorEqualAiCore, self, other, eqOut);

    ADD_TO_LAUNCHER_LIST_AICORE(MyTensorEqual,
                                OP_INPUT(self, other),
                                OP_OUTPUT(eqOut));
    return eqOut;
}

const aclTensor* MyTensorEqual(const aclTensor* self, const aclTensor* other, aclOpExecutor* executor) {
    op::Shape outShape;
    outShape.SetDimNum(1);
    outShape.SetDim(0, 1);

    auto eqOut = executor->AllocTensor(outShape, op::DataType::DT_BOOL);
    if (IsAiCoreSupport(self) && IsAiCoreSupport(other)) {
        return MyTensorEqualAiCore(self, other, eqOut, executor);
    }
    return nullptr;
}

}  // namespace l0op
