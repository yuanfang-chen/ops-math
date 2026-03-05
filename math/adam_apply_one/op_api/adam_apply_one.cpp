/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "adam_apply_one.h"
#include "op_api/aclnn_check.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(AdamApplyOne);

static const std::initializer_list<DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

static inline const std::initializer_list<DataType>& GetDtypeSupportList()
{
    return ASCEND910B_DTYPE_SUPPORT_LIST;
}

static bool IsAiCoreSupport(const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
                           const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
                           const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
                           const aclTensor* add2_y)
{
    const std::initializer_list<DataType>& dtypeSupportList = GetDtypeSupportList();
    bool isSupport = CheckType(input0->GetDataType(), dtypeSupportList) &&
                     CheckType(input1->GetDataType(), dtypeSupportList) &&
                     CheckType(input2->GetDataType(), dtypeSupportList) &&
                     CheckType(input3->GetDataType(), dtypeSupportList) &&
                     CheckType(input4->GetDataType(), dtypeSupportList) &&
                     CheckType(mul0_x->GetDataType(), dtypeSupportList) &&
                     CheckType(mul1_x->GetDataType(), dtypeSupportList) &&
                     CheckType(mul2_x->GetDataType(), dtypeSupportList) &&
                     CheckType(mul3_x->GetDataType(), dtypeSupportList) &&
                     CheckType(add2_y->GetDataType(), dtypeSupportList);
    return isSupport;
}

static const aclTensor* AdamApplyARE(
    const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
    const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
    const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
    const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
    aclTensor* output2, aclOpExecutor* executor)
{
    L0_DFX(AdamApplyARE, input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y, output0, output1, output2);

    static internal::AicpuTaskSpace space("AdamApplyOne");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(AdamApplyOne, OP_ATTR_NAMES(),
        OP_INPUT(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y),
        OP_OUTPUT(output0, output1, output2));
    (void)ret;
    return output0;
}

static const aclTensor* AdamApplyAiCore(
    const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
    const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
    const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
    const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
    aclTensor* output2, aclOpExecutor* executor)
{
    L0_DFX(AdamApplyAiCore, input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y, output0, output1, output2);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(AdamApplyOne, OP_ATTR_NAMES(),
        OP_INPUT(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y),
        OP_OUTPUT(output0, output1, output2));
    OP_CHECK(
        ret == ACL_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AdamApplyAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return output0;
}

std::tuple<const aclTensor*, const aclTensor*, const aclTensor*> AdamApplyOne(
    const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
    const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
    const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
    const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
    aclTensor* output2, aclOpExecutor* executor)
{
    if (IsAiCoreSupport(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y)) {
        auto out0 = AdamApplyAiCore(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y, output0, output1, output2, executor);
        return std::make_tuple(out0, output1, output2);
    }

    auto out0 = AdamApplyARE(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y, output0, output1, output2, executor);
    return std::make_tuple(out0, output1, output2);
}

} // namespace l0op
