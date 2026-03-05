/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#include "aclnn_apply_adam_w_v2.h"
#include "apply_adam_w_v2.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"

using namespace op;

// 支持的数据类型列表
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16
};

// 参数非空检查
static bool CheckNotNull(const aclTensor* var, const aclTensor* m, const aclTensor* v,
                        const aclTensor* grad, const aclTensor* lr, const aclTensor* beta1,
                        const aclTensor* beta2, const aclTensor* eps, const aclTensor* weight_decay,
                        const aclTensor* beta1_power, const aclTensor* beta2_power,
                        uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_NULL(var, return false);
    OP_CHECK_NULL(m, return false);
    OP_CHECK_NULL(v, return false);
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(lr, return false);
    OP_CHECK_NULL(beta1, return false);
    OP_CHECK_NULL(beta2, return false);
    OP_CHECK_NULL(eps, return false);
    OP_CHECK_NULL(weight_decay, return false);
    OP_CHECK_NULL(beta1_power, return false);
    OP_CHECK_NULL(beta2_power, return false);
    OP_CHECK_NULL(workspaceSize, return false);
    OP_CHECK_NULL(executor, return false);
    return true;
}

// 数据类型检查
static bool CheckDataType(const aclTensor* var, const aclTensor* m, const aclTensor* v,
                         const aclTensor* grad, const aclTensor* lr, const aclTensor* beta1,
                         const aclTensor* beta2, const aclTensor* eps, const aclTensor* weight_decay,
                         const aclTensor* beta1_power, const aclTensor* beta2_power)
{
    auto varDesc = op::GetTensorDesc(var);
    auto varDtype = varDesc->GetDataType();

    // 检查 var 的数据类型是否支持
    bool isDtypeSupported = false;
    for (auto dtype : DTYPE_SUPPORT_LIST) {
        if (varDtype == dtype) {
            isDtypeSupported = true;
            break;
        }
    }
    if (!isDtypeSupported) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported data type for var: %s",
                ToString(varDtype).GetString());
        return false;
    }

    // 检查 m, v, grad 的数据类型与 var 相同
    auto mDesc = op::GetTensorDesc(m);
    auto vDesc = op::GetTensorDesc(v);
    auto gradDesc = op::GetTensorDesc(grad);

    if (mDesc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of m (%s) must match var (%s)",
                ToString(mDesc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }
    if (vDesc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of v (%s) must match var (%s)",
                ToString(vDesc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }
    if (gradDesc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of grad (%s) must match var (%s)",
                ToString(gradDesc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }

    // 检查标量参数的数据类型与 var 相同
    auto lrDesc = op::GetTensorDesc(lr);
    auto beta1Desc = op::GetTensorDesc(beta1);
    auto beta2Desc = op::GetTensorDesc(beta2);
    auto epsDesc = op::GetTensorDesc(eps);
    auto weightDecayDesc = op::GetTensorDesc(weight_decay);
    auto beta1PowerDesc = op::GetTensorDesc(beta1_power);
    auto beta2PowerDesc = op::GetTensorDesc(beta2_power);

    if (lrDesc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of lr (%s) must match var (%s)",
                ToString(lrDesc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }
    if (beta1Desc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of beta1 (%s) must match var (%s)",
                ToString(beta1Desc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }
    if (beta2Desc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of beta2 (%s) must match var (%s)",
                ToString(beta2Desc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }
    if (epsDesc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of eps (%s) must match var (%s)",
                ToString(epsDesc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }
    if (weightDecayDesc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of weight_decay (%s) must match var (%s)",
                ToString(weightDecayDesc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }
    if (beta1PowerDesc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of beta1_power (%s) must match var (%s)",
                ToString(beta1PowerDesc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }
    if (beta2PowerDesc->GetDataType() != varDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type of beta2_power (%s) must match var (%s)",
                ToString(beta2PowerDesc->GetDataType()).GetString(), ToString(varDtype).GetString());
        return false;
    }

    return true;
}

// 形状检查
static bool CheckShape(const aclTensor* var, const aclTensor* m, const aclTensor* v,
                      const aclTensor* grad, const aclTensor* lr, const aclTensor* beta1,
                      const aclTensor* beta2, const aclTensor* eps, const aclTensor* weight_decay,
                      const aclTensor* beta1_power, const aclTensor* beta2_power)
{
    auto varDesc = op::GetTensorDesc(var);
    auto varShape = varDesc->GetShape();

    // 检查 m, v, grad 的形状与 var 相同
    auto mDesc = op::GetTensorDesc(m);
    auto vDesc = op::GetTensorDesc(v);
    auto gradDesc = op::GetTensorDesc(grad);

    if (mDesc->GetShape() != varShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of m must match var");
        return false;
    }
    if (vDesc->GetShape() != varShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of v must match var");
        return false;
    }
    if (gradDesc->GetShape() != varShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of grad must match var");
        return false;
    }

    // 检查标量参数的形状为 [1]
    auto lrDesc = op::GetTensorDesc(lr);
    auto beta1Desc = op::GetTensorDesc(beta1);
    auto beta2Desc = op::GetTensorDesc(beta2);
    auto epsDesc = op::GetTensorDesc(eps);
    auto weightDecayDesc = op::GetTensorDesc(weight_decay);
    auto beta1PowerDesc = op::GetTensorDesc(beta1_power);
    auto beta2PowerDesc = op::GetTensorDesc(beta2_power);

    const std::vector<int64_t> scalarShape = {1};

    if (lrDesc->GetShape() != scalarShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of lr must be [1]");
        return false;
    }
    if (beta1Desc->GetShape() != scalarShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of beta1 must be [1]");
        return false;
    }
    if (beta2Desc->GetShape() != scalarShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of beta2 must be [1]");
        return false;
    }
    if (epsDesc->GetShape() != scalarShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of eps must be [1]");
        return false;
    }
    if (weightDecayDesc->GetShape() != scalarShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of the weight_decay must be [1]");
        return false;
    }
    if (beta1PowerDesc->GetShape() != scalarShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of beta1_power must be [1]");
        return false;
    }
    if (beta2PowerDesc->GetShape() != scalarShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of beta2_power must be [1]");
        return false;
    }

    return true;
}

// 数值参数检查
static bool CheckNumericParams(const aclTensor* eps, const aclTensor* beta1_power, const aclTensor* beta2_power)
{
    auto epsDesc = op::GetTensorDesc(eps);
    auto epsData = epsDesc->GetData();
    float epsValue = *reinterpret_cast<const float*>(epsData);

    if (epsValue <= 0.0f) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "eps must be positive, got %f", epsValue);
        return false;
    }

    auto beta1PowerDesc = op::GetTensorDesc(beta1_power);
    auto beta1PowerData = beta1PowerDesc->GetData();
    float beta1PowerValue = *reinterpret_cast<const float*>(beta1PowerData);

    if (beta1PowerValue >= 1.0f) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta1_power must be less than 1, got %f", beta1PowerValue);
        return false;
    }

    auto beta2PowerDesc = op::GetTensorDesc(beta2_power);
    auto beta2PowerData = beta2PowerDesc->GetData();
    float beta2PowerValue = *reinterpret_cast<const float*>(beta2PowerData);

    if (beta2PowerValue >= 1.0f) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta2_power must be less than 1, gott %f", beta2PowerValue);
        return false;
    }

    return true;
}

aclnnStatus aclnnApplyAdamWV2GetWorkspaceSize(const aclTensor* var,
                                               const aclTensor* m,
                                               const aclTensor* v,
                                               const aclTensor* grad,
                                               const aclTensor* lr,
                                               const aclTensor* beta1,
                                               const aclTensor* beta2,
                                               const aclTensor* eps,
                                               const aclTensor* weight_decay,
                                               const aclTensor* beta1_power,
                                               const aclTensor* beta2_power,
                                               uint64_t* workspaceSize,
                                               aclOpExecutor** executor)
{
    // 1. 参数非空检查
    if (!CheckNotNull(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
                     beta1_power, beta2_power, workspaceSize, executor)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Input parameters cannot be null");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 2. 数据类型检查
    if (!CheckDataType(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 3. 形状检查
    if (!CheckShape(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 4. 数值参数检查
    if (!CheckNumericParams(eps, beta1_power, beta2_power)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 5. 构造算子输入
    std::vector<aclTensor*> inputs = {
        const_cast<aclTensor*>(var),
        const_cast<aclTensor*>(m),
        const_cast<aclTensor*>(v),
        const_cast<aclTensor*>(grad),
        const_cast<aclTensor*>(lr),
        const_cast<aclTensor*>(beta1),
        const_cast<aclTensor*>(beta2),
        const_cast<aclTensor*>(eps),
        const_cast<aclTensor*>(weight_decay),
        const_cast<aclTensor*>(beta1_power),
        const_cast<aclTensor*>(beta2_power)
    };

    // 6. 构造算子输出（原地更新，使用输入张量）
    std::vector<aclTensor*> outputs = {
        const_cast<aclTensor*>(var),
        const_cast<aclTensor*>(m),
        const_cast<aclTensor*>(v)
    };

    // 7. 创建算子执行器
    auto opExecutor = op::CreateOpExecutor("apply_adam_w_v2", inputs, outputs);
    OP_CHECK_NULL(opExecutor, return ACLNN_ERR_INNER_PARAM);

    *executor = opExecutor.release();
    *workspaceSize = 0;  // 不需要额外的 workspace

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnApplyAdamWV2(void* workspace, aclOpExecutor* executor)
{
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_INVALID);

    auto opExecutor = static_cast<op::OpExecutor*>(executor);
    auto ret = opExecutor->Run(workspace);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(ACLNN_ERR_EXEC, "Failed to execute apply_adam_w_v2, ret=%d", ret);
        return ACLNN_ERR_EXEC;
    }

    return ACLNN_SUCCESS;
}
