/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * 目的：DivMod 的 L0 API 头文件（op_api 层）。
 * 原因：提供 Host 侧调用入口与声明，便于上层复用。
 * 时间：2026-01-23。
 */

#ifndef PTA_NPU_OP_API_INC_LEVEL0_OP_DIV_MOD_OP_H_
#define PTA_NPU_OP_API_INC_LEVEL0_OP_DIV_MOD_OP_H_

#include <tuple>
#include "opdev/op_executor.h"

namespace l0op {
std::tuple<aclTensor*, aclTensor*> DivMod(const aclTensor* self, const aclTensor* other, aclOpExecutor* executor);
}

#endif // PTA_NPU_OP_API_INC_LEVEL0_OP_DIV_MOD_OP_H_
