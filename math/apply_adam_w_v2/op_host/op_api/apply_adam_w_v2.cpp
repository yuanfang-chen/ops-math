/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#include "apply_adam_w_v2.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ApplyAdamWV2);

// 支持的数据类型列表
static const std::initializer_list<DataType> ASCEND910B_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

static const std::initializer_list<DataType> ASCEND910_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16
};

static const std::initializer_list<DataType> ASCEND610LITE_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16
};

static inline const std::initializer_list<DataType>& GetAiCoreDtypeSupportListBySocVersion()
{
    auto socVersion = GetCurrentPlatformInfo().GetSocVersion();
    switch (socVersion) {
        case SocVersion::ASCEND910B:
        case SocVersion::ASCEND910_95:
        case SocVersion::ASCEND910_93: {
            return ASCEND910B_AICORE_DTYPE_SUPPORT_LIST;
        }
        case SocVersion::ASCEND910: {
            return ASCEND910_AICORE_DTYPE_SUPPORT_LIST;
        }
        case SocVersion::ASCEND610LITE: {
            return ASCEND610LITE_AICORE_DTYPE_SUPPORT_LIST;
        }
        default: {
            return ASCEND910_AICORE_DTYPE_SUPPORT_LIST;
        }
    }
}

// 检查数据类型是否支持
static inline bool IsAiCoreSupport(const aclTensor* var)
{
    return CheckType(var->GetDataType(), GetAiCoreDtypeSupportListBySocVersion());
}

// AICORE 算子 kernel
static const aclTensor* ApplyAdamWV2AiCore(
    const aclTensor* var, const aclTensor* m, const aclTensor* v,
    const aclTensor* grad, const aclTensor* lr, const aclTensor* beta1,
    const aclTensor* beta2, const aclTensor* eps, const aclTensor* weight_decay,
    const aclTensor* beta1_power, const aclTensor* beta2_power,
    aclOpExecutor* executor)
{
    L0_DFX(ApplyAdamWV2AiCore, var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
            beta1_power, beta2_power);

    // 使用框架宏 ADD_TO_LAUNCHER_LIST_AICORE，将 AiCore ApplyAdamWV2 算子加入任务队列
    // ApplyAdamWV2 是算子的 OpType
    // 输入：var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power
    // 输出：var, m, v（原地更新）
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ApplyAdamWV2,
        OP_INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power),
        OP_OUTPUT(var, m, v)
    );
    OP_CHECK(
        ret == ACL_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ApplyAdamWV2AiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr
    );
    return var;
}

// AICPU 算子 kernel
static const aclTensor* ApplyAdamWV2AiCpu(
    const aclTensor* var, const aclTensor* m, const aclTensor* v,
    const aclTensor* grad, const aclTensor* lr, const aclTensor* beta1,
    const aclTensor* beta2, const aclTensor* eps, const aclTensor* weight_decay,
    const aclTensor* beta1_power, const aclTensor* beta2_power,
    aclOpExecutor* executor)
{
    L0_DFX(ApplyAdamWV2AiCpu, var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
            beta1_power, beta2_power);

    // 使用框架宏 ADD_TO_LAUNCHER_LIST_AICPU，将 AiCpu ApplyAdamWV2 算子加入任务队列
    static internal::AicpuTaskSpace space("ApplyAdamWV2");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
        ApplyAdamWV2,
        OP_ATTR_NAMES(),
        OP_INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power),
        OP_OUTPUT(var, m, v)
    );
    OP_CHECK(
        ret == ACL_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ApplyAdamWV2AiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."),
        return nullptr
    );
    return var;
}

const aclTensor* ApplyAdamWV2(const aclTensor* var, const aclTensor* m, const aclTensor* v,
                               const aclTensor* grad, const aclTensor* lr, const aclTensor* beta1,
                               const aclTensor* beta2, const aclTensor* eps, const aclTensor* weight_decay,
                               const aclTensor* beta1_power, const aclTensor* beta2_power,
                               aclOpExecutor* executor)
{
    // 检查是否支持 AiCore
    if (IsAiCoreSupport(var)) {
        return ApplyAdamWV2AiCore(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
                                  beta1_power, beta2_power, executor);
    }

    // 否则使用 AiCpu
    return ApplyAdamWV2AiCpu(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
                             beta1_power, beta2_power, executor);
}

} // namespace l0op
