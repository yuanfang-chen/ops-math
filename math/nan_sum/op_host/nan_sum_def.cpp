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
 * \file nan_sum_def.cpp
 * \brief NanSum 算子定义，声明输入输出和算子配置
 */
#include "register/op_def_registry.h"

namespace ops {
class NanSum : public OpDef {
public:
    explicit NanSum(const char* name) : OpDef(name)
    {
        this->Input("self")                                       // 输入
            .ParamType(REQUIRED)                                // 必选输入
            .DataType({ge::DT_FLOAT})                            // 迭代一只支持 FP32
            .Format({ge::FORMAT_ND})                            // ND 格式
            .UnknownShapeFormat({ge::FORMAT_ND})                 // 未确定大小shape对应format格式
            .AutoContiguous();                                  // 内存自动连续化
        this->Input("dims")                                      // 归约轴
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)                              // 值依赖的可选参数
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")                                        // 输出
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        OpAICoreConfig aicoreConfig910B;
        aicoreConfig910B.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "nan_sum");           // kernel 入口文件名
        this->AICore().AddConfig("ascend910b", aicoreConfig910B);
    }
};
OP_ADD(NanSum); // 添加算子信息库
} // namespace ops
