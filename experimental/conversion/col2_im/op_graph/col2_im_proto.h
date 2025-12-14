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
// REG_OP(Col2Im)
//     // Input: column format data [N, C*kH*kW, L]
//     .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    
//     // Output: image format data [N, C, H, W]
//     .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16}))
    
//     // Required attribute: output spatial size [H, W]
//     .REQUIRED_ATTR(output_h, Int)
//     .REQUIRED_ATTR(output_w, Int)

//     // Required attribute: kernel size [kH, kW]
//     .ATTR(kernel_h, Int, 2)
//     .ATTR(kernel_w, Int, 2)
    
//    // Optional attribute: stride [sH, sW], default [1, 1]
//     .ATTR(stride_val, Int, 1)
    
//     // Optional attribute: padding [pH, pW], default [0, 0]
//     .ATTR(padding_val, Int, 0)
    
//     // Optional attribute: dilation [dH, dW], default [1, 1]
//     .ATTR(dilation_val, Int, 1)
    
//     .OP_END_FACTORY_REG(Col2Im)

// } // namespace ge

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
