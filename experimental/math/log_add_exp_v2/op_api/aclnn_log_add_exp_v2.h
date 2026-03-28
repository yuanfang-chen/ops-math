/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

/*
 * 手写 aclnn 接口头文件 - LogAddExpV2 算子（L2 接口）
 *
 * 计算：out = log(exp(x) + exp(y))（数值稳定版本）
 *
 * 支持数据类型：float32, float16, bfloat16
 * 支持广播语义：NumPy 广播规则（x 与 y 形状兼容即可）
 */

#ifndef ACLNN_LOG_ADD_EXP_V2_H_
#define ACLNN_LOG_ADD_EXP_V2_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 查询 LogAddExpV2 算子所需 workspace 大小，并创建算子执行器。
 *
 * @param x             输入张量，支持 float32/float16/bfloat16，ND 格式
 * @param y             输入张量，与 x 同类型，支持广播，ND 格式
 * @param out           输出张量，shape = broadcast(x.shape, y.shape)，与 x/y 同类型
 * @param workspaceSize [out] 所需 workspace 字节数
 * @param executor      [out] 算子执行器句柄
 * @return aclnnStatus  成功返回 0，失败返回错误码
 */
__attribute__((visibility("default")))
aclnnStatus aclnnLogAddExpV2GetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *y,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief 执行 LogAddExpV2 算子。
 *
 * @param workspace     workspace 内存地址（workspaceSize==0 时可为 nullptr）
 * @param workspaceSize workspace 字节数（由 GetWorkspaceSize 返回）
 * @param executor      算子执行器（由 GetWorkspaceSize 创建）
 * @param stream        ACL 流
 * @return aclnnStatus  成功返回 0，失败返回错误码
 */
__attribute__((visibility("default")))
aclnnStatus aclnnLogAddExpV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_LOG_ADD_EXP_V2_H_
