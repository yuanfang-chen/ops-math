/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_dense_backward_def.cpp
 * \brief embedding_dense_backward operator definition
 */

#include "register/op_def_registry.h"

namespace ops {

class EmbeddingDenseBackward : public OpDef {
public:
    explicit EmbeddingDenseBackward(const char* name) : OpDef(name)
    {
        // 输入 grad: 梯度张量，shape=[num_indices, embedding_dim]
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // 输入 indices: 索引张量，shape=[num_indices]
        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // 输出 grad_weight: 权重梯度，shape=[num_weights, embedding_dim]
        this->Output("grad_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // 属性 num_weights: 权重矩阵的行数
        this->Attr("num_weights").AttrType(REQUIRED).Int();
        
        // 属性 padding_idx: 需要跳过的索引，默认 -1
        this->Attr("padding_idx").AttrType(OPTIONAL).Int(-1);
        
        // 属性 scale_grad_by_freq: 是否按频率缩放，暂不支持
        this->Attr("scale_grad_by_freq").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "embedding_dense_backward");
        
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(EmbeddingDenseBackward);

} // namespace ops
