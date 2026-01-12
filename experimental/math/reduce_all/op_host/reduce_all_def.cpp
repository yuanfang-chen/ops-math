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
 * \file reduce_all_def.cpp
 * \brief ReduceAll operator definition
 * 
 * 算子原型定义：
 * - 输入: self (布尔张量，用 int8 表示)
 * - 输出: out (布尔结果)
 * - 属性: dim (归约轴), keepdim (是否保留归约后的维度)
 * 
 * 计算公式: out = ∧_dim self (逻辑与归约)
 * 实现方式: int8 → float16 → abs → reduce_min → int8
 */

#include "register/op_def_registry.h"

namespace ops {

class ReduceAll : public OpDef {
public:
    explicit ReduceAll(const char* name) : OpDef(name)
    {
        // ========== 输入定义 ==========
        
        // 输入: self - 布尔张量 (用 int8 表示)
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // ========== 输出定义 ==========
        
        // 输出: out - 归约结果 (布尔值，用 int8 表示)
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // ========== 属性定义 ==========
        
        // 属性: dim - 指定归约的轴 (对应 aclIntArray)
        this->Attr("dim")
            .AttrType(OPTIONAL)
            .ListInt({});  // 默认为空，表示全归约

        // 属性: keepdim - 是否保留归约后的维度
        this->Attr("keepdim")
            .AttrType(OPTIONAL)
            .Bool(false);  // 默认值为 false

        // ========== AI Core 配置 ==========
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(ReduceAll);

} // namespace ops
