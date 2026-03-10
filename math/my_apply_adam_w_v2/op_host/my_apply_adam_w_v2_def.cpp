/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_v2_def.cpp
 * \brief MyApplyAdamWV2算子定义
 */

#include "register/op_def_registry.h"

namespace ops {

// 默认参数值
static constexpr float LR_DEFAULT = 0.1;
static constexpr float BETA1_DEFAULT = 0.9;
static constexpr float BETA2_DEFAULT = 0.999;
static constexpr float WEIGHT_DECAY_DEFAULT = 0.01;
static constexpr float EPSILON_DEFAULT = 1e-8;
static constexpr bool AMSGRAD_DEFAULT = false;
static constexpr bool MAXIMIZE_DEFAULT = false;

class MyApplyAdamWV2 : public OpDef
{
public:
    explicit MyApplyAdamWV2(const char* name) : OpDef(name)
    {
        // 输入/输出：var（权重参数）
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // 输入/输出：m（一阶动量）
        this->Input("m")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // 输入/输出：v（二阶动量）
        this->Input("v")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // 输入：grad（梯度）
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // 输入：step（当前步数）
        this->Input("step")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // 输入（可选）：max_grad_norm（AMSGrad使用）
        this->Input("max_grad_norm")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // AdamW is an in-place operation, outputs are written to input buffers
        // No separate output definitions needed

        // AdamW is an in-place operation, outputs are written to input buffers
        // No separate output definitions needed

        // 属性：lr（学习率）
        this->Attr("lr").AttrType(OPTIONAL).Float(LR_DEFAULT);
        
        // 属性：beta1（一阶动量衰减系数）
        this->Attr("beta1").AttrType(OPTIONAL).Float(BETA1_DEFAULT);
        
        // 属性：beta2（二阶动量衰减系数）
        this->Attr("beta2").AttrType(OPTIONAL).Float(BETA2_DEFAULT);
        
        // 属性：weight_decay（权重衰减系数）
        this->Attr("weight_decay").AttrType(OPTIONAL).Float(WEIGHT_DECAY_DEFAULT);
        
        // 属性：epsilon（数值稳定性常数）
        this->Attr("epsilon").AttrType(OPTIONAL).Float(EPSILON_DEFAULT);
        
        // 属性：amsgrad（是否使用 AMSGrad）
        this->Attr("amsgrad").AttrType(OPTIONAL).Bool(AMSGRAD_DEFAULT);
        
        // 属性：maximize（是否最大化目标函数）
        this->Attr("maximize").AttrType(OPTIONAL).Bool(MAXIMIZE_DEFAULT);
        
        // AICore 配置（参考官方 apply_adam_w_v2 实现）
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "my_apply_adam_w_v2")
            .ExtendCfgInfo("opInterface.value", "my_apply_adam_w_v2")
            .ExtendCfgInfo("opMode.value", "static");
        this->AICore().AddConfig("ascend910b", aicore_config);
    }
};

OP_ADD(MyApplyAdamWV2);

}  // namespace ops
