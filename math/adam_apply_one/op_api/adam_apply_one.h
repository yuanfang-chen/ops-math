/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_OP_ADAM_APPLY_ONE_OP_H_
#define OP_API_INC_LEVEL0_OP_ADAM_APPLY_ONE_OP_H_

#include "opdev/op_executor.h"

namespace l0op {
std::tuple<const aclTensor*, const aclTensor*, const aclTensor*> AdamApplyOne(
    const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
    const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
    const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
    const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
    aclTensor* output2, aclOpExecutor* executor);
}

#endif // OP_API_INC_LEVEL0_OP_ADAM_APPLY_ONE_OP_H_
