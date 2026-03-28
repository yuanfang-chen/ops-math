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
 * L0 算子实现 - LogAddExpV2
 * namespace l0op
 *
 * 负责：
 *   1. 通过 OP_TYPE_REGISTER 注册算子 OpTypeId（供宏展开使用）
 *   2. 调用 INFER_SHAPE 推导输出 shape（触发 InferShape 注册函数）
 *   3. 调用 ADD_TO_LAUNCHER_LIST_AICORE 挂载 Kernel 启动器（触发 Tiling）
 *
 * 不包含参数检查逻辑（由 L2 层负责）。
 */

#include "log_add_exp_v2.h"
#include "aclnn/opdev/make_op_executor.h"
#include "aclnn/opdev/op_dfx.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn/opdev/op_log.h"
#include "aclnn/opdev/shape_utils.h"
#include "aclnn/opdev/common_types.h"

using namespace op;

namespace l0op {

// 注册 LogAddExpV2 算子的 OpTypeId（生成 LogAddExpV2OpTypeId() 函数）
// 该宏展开后生成 inline uint32_t LogAddExpV2OpTypeId() { ... }
OP_TYPE_REGISTER(LogAddExpV2);

const aclTensor* LogAddExpV2(const aclTensor* x, const aclTensor* y, aclOpExecutor* executor)
{
    L0_DFX(LogAddExpV2, x, y);

    // 分配输出 tensor
    // shape 由 INFER_SHAPE 填充，先以空 shape 占位
    auto out = executor->AllocTensor(x->GetDataType(), Format::FORMAT_ND, Format::FORMAT_ND);
    if (out == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocTensor for LogAddExpV2 output failed.");
        return nullptr;
    }

    // InferShape：根据 x、y 推导 out 的 shape（广播规则）
    auto ret = INFER_SHAPE(LogAddExpV2, OP_INPUT(x, y), OP_OUTPUT(out));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_INFERSHAPE_ERROR, "LogAddExpV2 InferShape failed.");
        return nullptr;
    }

    // 注册 AI Core Kernel 启动器（内部触发 Tiling 计算）
    ret = ADD_TO_LAUNCHER_LIST_AICORE(LogAddExpV2, OP_INPUT(x, y), OP_OUTPUT(out));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_STATIC_WORKSPACE_INVALID,
                "LogAddExpV2 ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }

    return out;
}

} // namespace l0op
