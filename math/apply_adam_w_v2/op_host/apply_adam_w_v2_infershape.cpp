/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in root of software repository for full text of the License.
 * ---------------------------------------------------------------------------- */

#include "apply_adam_w_v2_proto.h"
#include "opdev/infer_shape.h"

namespace ge {
IMPL_INFER_SHAPE_AND_TYPE(ApplyAdamWV2)
{
    // var, m, v, grad 形状和数据类型相同
    auto varShape = op.GetInputShape(0);
    auto varDtype = op.GetInputDesc(0).GetDataType();
    
    // 输出形状与输入相同（原地更新）
    op.SetOutputShape(0, varShape);
    op.SetOutputShape(1, varShape);
    op.SetOutputShape(2, varShape);
    
    op.SetOutputType(0, varDtype);
    op.SetOutputType(1, varDtype);
    op.SetOutputType(2, varDtype);
    
    return GRAPH_SUCCESS;
}
} // namespace ge
