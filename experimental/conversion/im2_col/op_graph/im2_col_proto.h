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
 * \file im2_col_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_IM_2_COL_H_
#define OPS_OP_PROTO_INC_IM_2_COL_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

REG_OP(Im2Col)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(z, TensorType({DT_FLOAT, DT_FLOAT16}))
    .ATTR(kernel_h, Int, 2)
    .ATTR(kernel_w, Int, 2)
    .ATTR(stride_val, Int, 1)
    .ATTR(padding_val, Int, 0)
    .OP_END_FACTORY_REG(Im2Col)

} // namespace ge

#endif // OPS_OP_PROTO_INC_IM_2_COL_H_
