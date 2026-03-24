/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * ile aclnn_hard_swish_grad_custom.h
 * rief
 */

#ifndef ACLNN_HARD_SWISH_GRAD_CUSTOM_H
#define ACLNN_HARD_SWISH_GRAD_CUSTOM_H

#include "acl/acl.h"
#include "acl/acl_op_compiler.h"

#ifdef __cplusplus
extern "C" {
#endif

ACL_FUNC_VISIBILITY aclError ACL_CALL aclnnHardSwishGradCustom(const aclTensor *dy, const aclTensor *x, aclTensor *dx);

#ifdef __cplusplus
}
#endif

#endif  // ACLNN_HARD