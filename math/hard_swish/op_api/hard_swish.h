/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * This software is provided on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, either express or implied,
 * including but not limited to non-infringement, merchantability or fitness for a particular purpose.
 * See the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_HARDSWISH_H_
#define OP_API_INC_LEVEL0_HARDSWISH_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor* HardSwish(const aclTensor* self, aclOpExecutor* executor);
} // namespace l0op

#endif // OP_API_INC_LEVEL0_HARDSWISH_H_
