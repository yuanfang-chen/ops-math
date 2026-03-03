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
 * \file deepnorm_def.cpp
 * \brief DeepNorm算子信息库
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> VALUE_DATA_TYPE_LIST{
    ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16
};
static const auto DATA_FORMAT_LIST = std::vector<ge::Format>(VALUE_DATA_TYPE_LIST.size(), ge::FORMAT_ND);

static const std::vector<ge::DataType> FLOAT_DATA_TYPE_LIST{
    ge::DT_FLOAT
};
static const auto FLOAT_FORMAT_LIST = std::vector<ge::Format>(FLOAT_DATA_TYPE_LIST.size(), ge::FORMAT_ND);

class Deepnorm : public OpDef {
public:
    explicit Deepnorm(const char* name) : OpDef(name)
    {
        // 输入x定义
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(VALUE_DATA_TYPE_LIST)
            .Format(DATA_FORMAT_LIST);

        // 输入gx定义（残差张量）
        this->Input("gx")
            .ParamType(REQUIRED)
            .DataType(VALUE_DATA_TYPE_LIST)
            .Format(DATA_FORMAT_LIST);

        // 输入gamma定义（缩放参数）
        this->Input("gamma")
            .ParamType(REQUIRED)
            .DataType(VALUE_DATA_TYPE_LIST)
            .Format(DATA_FORMAT_LIST);

        // 输入beta定义（平移参数）
        this->Input("beta")
            .ParamType(REQUIRED)
            .DataType(VALUE_DATA_TYPE_LIST)
            .Format(DATA_FORMAT_LIST);

        // 输出mean定义（均值，数据类型固定为FLOAT）
        this->Output("mean")
            .ParamType(REQUIRED)
            .DataType(FLOAT_DATA_TYPE_LIST)
            .Format(FLOAT_FORMAT_LIST);

        // 输出rstd定义（逆标准差，数据类型固定为FLOAT）
        this->Output("rstd")
            .ParamType(REQUIRED)
            .DataType(FLOAT_DATA_TYPE_LIST)
            .Format(FLOAT_FORMAT_LIST);

        // 输出y定义（归一化结果）
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(VALUE_DATA_TYPE_LIST)
            .Format(DATA_FORMAT_LIST);

        // 属性定义
        this->Attr("alpha")
            .AttrType(OPTIONAL)
            .Float(0.3f);

        this->Attr("epsilon")
            .AttrType(OPTIONAL)
            .Float(1e-6f);

        // AI Core配置
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "deepnorm");
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};
OP_ADD(Deepnorm);
} // namespace ops
