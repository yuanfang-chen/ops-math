/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_STATELESS_RANDOM_UNIFORM_V3_H
#define OP_API_STATELESS_RANDOM_UNIFORM_V3_H

#include "acl/acl_base.h"

#ifdef __cplusplus
extern "C" {
#endif

const aclTensor* StatelessRandomUniformV3(
    const aclTensor* self, uint64_t seed, uint64_t offset, int32_t alg, float from, float to, aclOpExecutor* executor);

#ifdef __cplusplus
}
#endif

#endif // OP_API_STATELESS_RANDOM_UNIFORM_V3_H
