/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 
 
/*!
 * \file aclnn_acosh.h
 * \brief aclnnAcosh 接口声明
 */

#ifndef ACLNN_ACOSH_H
#define ACLNN_ACOSH_H

#include "acl/acl.h"
#include "acl/acl_op.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 获取 Acosh 算子的 workspace 大小
 * @param x 输入 tensor
 * @param out 输出 tensor
 * @param workspaceSize 返回的 workspace 大小
 * @param executor 返回的 executor
 * @return aclError 错误码
 */
aclError aclnnAcoshGetWorkspaceSize(
    const aclTensor* x,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief 执行 Acosh 算子
 * @param workspace workspace 地址
 * @param workspaceSize workspace 大小
 * @param executor executor
 * @param stream ACL stream
 * @return aclError 错误码
 */
aclError aclnnAcosh(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_ACOSH_H
