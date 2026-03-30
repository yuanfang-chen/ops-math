/**
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> cd13c8133 ([add][normal]1.更新copyright；2.解决codecheck问题)
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
=======
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
>>>>>>> d15b6c495 (feat(math/rsqrt): 新增Rsqrt算子API实现及文档)
=======
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
>>>>>>> 38b00fb0e4f7f9a4ee2d2728a59f6857de7af2bc
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
<<<<<<< HEAD
<<<<<<< HEAD
=======
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
>>>>>>> 43bc66545 ([add][normal]1.提交Ascend C实现的Rsqrt算子)
=======
>>>>>>> cd13c8133 ([add][normal]1.更新copyright；2.解决codecheck问题)

/*!
 * \file rsqrt_infershape.cpp
=======

/*!
 * \file rsqrt_infer.cpp
>>>>>>> 38b00fb0e4f7f9a4ee2d2728a59f6857de7af2bc
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeRsqrt(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Rsqrt).InferShape(InferShapeRsqrt);
<<<<<<< HEAD
} // namespace ops
=======
} // namespace ops
>>>>>>> 38b00fb0e4f7f9a4ee2d2728a59f6857de7af2bc
