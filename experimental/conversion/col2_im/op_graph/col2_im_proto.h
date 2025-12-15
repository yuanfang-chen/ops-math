/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Qiu Zhuang <@qiu-zhuang>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file col2_im_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_COL_2_IM_H_
#define OPS_OP_PROTO_INC_COL_2_IM_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Col2Im operator registration
 * 
 * Functionality: Combines an array of sliding local blocks into a large containing tensor.
 * 
 * Input:
 *   x: Input tensor in column format with shape [N, C*kH*kW, L]
 *      where L = out_H * out_W
 * 
 * Output:
 *   y: Output tensor in image format with shape [N, C, H, W]
 * 
 * Attributes:
 *   output_size: Required. Target output spatial size [H, W]
 *   kernel_size: Required. Sliding window size [kH, kW]
 *   dilation: Optional. Spacing between kernel elements [dH, dW]. Default: [1, 1]
 *   padding: Optional. Implicit zero padding [pH, pW]. Default: [0, 0]
 *   stride: Optional. Stride of the sliding blocks [sH, sW]. Default: [1, 1]
 */

REG_OP(Col2Im)
    // Input: column format data [N, C*kH*kW, L]
    .INPUT(col, TensorType({DT_FLOAT, DT_FLOAT16}))
    
    // Output: image format data [N, C, H, W]
    .OUTPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    
    // Required attribute: output spatial size [H, W]
    .ATTR(output_h, Int, 4)
    .ATTR(output_w, Int, 4)
    
    // Required attribute: kernel size [kH, kW]
    .ATTR(kernel_h, Int, 2)
    .ATTR(kernel_w, Int, 2)

    // Optional attribute: stride [sH, sW], default [1, 1]
    .ATTR(stride_val, Int, 1)

    // Optional attribute: padding [pH, pW], default [0, 0]
    .ATTR(padding_val, Int, 0)

    // Optional attribute: dilation [dH, dW], default [1, 1]
    .ATTR(dilation_val, Int, 1)
    
    
    
    
    
    .OP_END_FACTORY_REG(Col2Im)

} // namespace ge

#endif // OPS_OP_PROTO_INC_COSH_H_
