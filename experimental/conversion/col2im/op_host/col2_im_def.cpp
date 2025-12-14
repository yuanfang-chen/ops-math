/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file col2_im.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class Col2Im : public OpDef {
public:
    explicit Col2Im(const char* name) : OpDef(name)
    {
        this->Input("col")                                       // 输入x1定义
            .ParamType(REQUIRED)                                // 必选输入
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})             // 支持数据类型
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})             // 支持format格式
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}) // 未确定大小shape对应format格式
            .AutoContiguous();                                  // 内存自动连续化
        this->Output("x") // 输出y定义
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // 定义属性：输出尺寸 + 卷积参数
        this->Attr("output_h")
            .AttrType(OPTIONAL)
            .Int(4);
        this->Attr("output_w")
            .AttrType(OPTIONAL)
            .Int(4);
        this->Attr("kernel_h")
            .AttrType(OPTIONAL)
            .Int(2);
        this->Attr("kernel_w")
            .AttrType(OPTIONAL)
            .Int(2);
        this->Attr("stride_val")
            .AttrType(OPTIONAL)
            .Int(1);
        this->Attr("padding_val")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("dilation_val")
            .AttrType(OPTIONAL)
            .Int(1);
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "col2_im");    // 这里制定的值会对应到kernel入口文件名.cpp
        this->AICore().AddConfig("ascend910b", aicoreConfig); // 其他的soc版本补充部分配置项
    }
};
OP_ADD(Col2Im); // 添加算子信息库
} // namespace ops