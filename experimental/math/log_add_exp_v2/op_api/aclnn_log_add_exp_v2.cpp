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
 * 手写 aclnn L2 接口实现 - LogAddExpV2 算子
 *
 * 遵循 aclnn 编程范式 v2.0（参见 .opencode/agents/shared/references/aclnn-programming-paradigm.template）：
 *
 *   GetWorkspaceSize：
 *     [1] DFX 日志
 *     [2] CREATE_EXECUTOR() 创建执行器
 *     [3] 参数检查（空指针、类型、shape）
 *     [4] 空 tensor 快速返回
 *     [5] l0op::Contiguous 转连续
 *     [6] l0op::LogAddExpV2 调用 L0 算子（触发 InferShape + Tiling）
 *     [7] l0op::ViewCopy 写回输出
 *     [8] 返回 workspaceSize
 *
 *   Execute：
 *     CommonOpExecutorRun 驱动执行
 */

#include "aclnn_log_add_exp_v2.h"
#include "log_add_exp_v2.h"

#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/opdev/common_types.h"
#include "aclnn/opdev/data_type_utils.h"
#include "aclnn/opdev/op_dfx.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn/opdev/op_log.h"
#include "aclnn/opdev/shape_utils.h"
#include "aclnn/opdev/make_op_executor.h"

using namespace op;

// ============================================================
// 内部：参数检查
// ============================================================

static aclnnStatus CheckParams(
    const aclTensor* x,
    const aclTensor* y,
    const aclTensor* out)
{
    // 1. 空指针检查
    if (IsNullptr(x,   "x"))   { return ACLNN_ERR_PARAM_NULLPTR; }
    if (IsNullptr(y,   "y"))   { return ACLNN_ERR_PARAM_NULLPTR; }
    if (IsNullptr(out, "out")) { return ACLNN_ERR_PARAM_NULLPTR; }

    // 2. 数据类型检查：仅支持 float32/float16/bfloat16
    static const std::initializer_list<DataType> kSupportedDtypes = {
        DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
    };
    OP_CHECK_DTYPE_NOT_SUPPORT(x,   kSupportedDtypes, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(y,   kSupportedDtypes, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, kSupportedDtypes, return ACLNN_ERR_PARAM_INVALID);

    // 3. x 与 y 必须同类型（LogAddExpV2 不做隐式类型提升）
    if (x->GetDataType() != y->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "LogAddExpV2: x and y must have the same dtype, got x=%d y=%d.",
                static_cast<int>(x->GetDataType()),
                static_cast<int>(y->GetDataType()));
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 4. 维度限制（最大 8 维）
    OP_CHECK_MAX_DIM(x, 8, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_MAX_DIM(y, 8, return ACLNN_ERR_PARAM_INVALID);

    // 5. 广播合法性 + 推导 out shape
    op::Shape broadcastShape;
    OP_CHECK_BROADCAST_AND_INFER_SHAPE(x, y, broadcastShape, return ACLNN_ERR_PARAM_INVALID);
    if (broadcastShape != out->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "LogAddExpV2: out shape mismatch. Expected broadcast shape, got out=%s.",
                op::ToString(out->GetViewShape()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

// ============================================================
// aclnnLogAddExpV2GetWorkspaceSize（L2 接口，第一段）
// ============================================================

extern "C" __attribute__((visibility("default")))
aclnnStatus aclnnLogAddExpV2GetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *y,
    const aclTensor *out,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
{
    // [1] DFX 日志
    L2_DFX_PHASE_1(aclnnLogAddExpV2, DFX_IN(x, y), DFX_OUT(out));

    // [2] 创建 Executor（RAII，失败时自动打印错误）
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // [3] 参数检查
    auto ret = CheckParams(x, y, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // [4] 空 tensor 快速返回
    if (x->IsEmpty() || y->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // [5] 输入预处理：转连续（处理非连续 stride、广播 view 等情况）
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto yContiguous = l0op::Contiguous(y, uniqueExecutor.get());
    CHECK_RET(yContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // [6] 调用 L0 算子（内部触发 InferShape + Tiling，分配中间输出 tensor）
    auto result = l0op::LogAddExpV2(xContiguous, yContiguous, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // [7] 输出后处理：将 L0 结果写回用户提供的 out（处理 view、非连续等）
    auto viewCopyResult = l0op::ViewCopy(result, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // [8] 返回 workspace 大小，转交执行器所有权
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

// ============================================================
// aclnnLogAddExpV2（L2 接口，第二段）
// ============================================================

extern "C" __attribute__((visibility("default")))
aclnnStatus aclnnLogAddExpV2(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
{
    L2_DFX_PHASE_2(aclnnLogAddExpV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
