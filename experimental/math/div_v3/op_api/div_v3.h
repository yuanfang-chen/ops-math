/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 */

#ifndef OP_API_INC_LEVEL0_DIV_V3_H_
#define OP_API_INC_LEVEL0_DIV_V3_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor* DivV3(const aclTensor* self, const aclTensor* other,
                       int64_t mode, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_DIV_V3_H_
