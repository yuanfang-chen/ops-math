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
 * \file math_log.cpp
 * \brief Error message format registration for math operators
 */

#include "op_host/math_log.h"
#include "graph/utils/type_utils.h"

namespace Ops {
namespace Math {

std::string ToString(ge::DataType type)
{
    return ge::TypeUtils::DataTypeToSerialString(type);
}

std::string ToString(ge::Format format)
{
    return ge::TypeUtils::FormatToSerialString(format);
}

static const std::string g_mathErrorMsgJson = R"(
{
    "error_info_list": [
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Argument_Tensor_Input_Shape",
            "ErrCode": "EZ0008",
            "ErrMessage": "OP %s input %s has incorrect shape [%s], it should be [%s].",
            "Arglist": "op_name, input_name, incorrect_shape, correct_shape",
            "suggestion": {
                "Possible Cause": "Input tensor shape does not match expected shape.",
                "Solution": "1. Check input tensor shape.\n2. Refer to operator documentation for correct shape requirements."
            }
        },
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Argument_Tensor_Input_Shape",
            "ErrCode": "EZ0009",
            "ErrMessage": "OP %s input %s has incorrect shape dim [%s], it should be [%s].",
            "Arglist": "op_name, input_name, incorrect_dim, correct_dim",
            "suggestion": {
                "Possible Cause": "Input tensor dimension (rank) does not match expected dimension.",
                "Solution": "1. Check input tensor dimension.\n2. Ensure input has correct number of axes."
            }
        },
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Argument_Tensor_Input_Shape",
            "ErrCode": "EZ0010",
            "ErrMessage": "OP %s input %s has incorrect shape [%s], reason: %s.",
            "Arglist": "op_name, input_name, incorrect_shape, reason",
            "suggestion": {
                "Possible Cause": "Input tensor shape validation failed.",
                "Solution": "1. Review the reason provided.\n2. Check input tensor shape against operator requirements."
            }
        },
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Argument_Tensor_Input_Shape",
            "ErrCode": "EZ0011",
            "ErrMessage": "OP %s input %s has incorrect shape size %s, it should be %s.",
            "Arglist": "op_name, input_name, incorrect_size, correct_size",
            "suggestion": {
                "Possible Cause": "Input tensor total element count does not match expected size.",
                "Solution": "1. Check input tensor size.\n2. Ensure total elements match expected count."
            }
        },
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Argument_Tensor_Output_Shape",
            "ErrCode": "EZ0012",
            "ErrMessage": "OP %s output %s has incorrect shape [%s], it should be [%s].",
            "Arglist": "op_name, output_name, incorrect_shape, correct_shape",
            "suggestion": {
                "Possible Cause": "Output tensor shape does not match expected shape.",
                "Solution": "1. Check output tensor shape.\n2. Verify operator configuration produces correct output shape."
            }
        },
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Argument_Tensor_Output_Shape",
            "ErrCode": "EZ0013",
            "ErrMessage": "OP %s output %s has incorrect shape dim [%s], it should be [%s].",
            "Arglist": "op_name, output_name, incorrect_dim, correct_dim",
            "suggestion": {
                "Possible Cause": "Output tensor dimension (rank) does not match expected dimension.",
                "Solution": "1. Check output tensor dimension.\n2. Verify operator produces correct output rank."
            }
        },
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Argument_Tensor_Output_Shape",
            "ErrCode": "EZ0014",
            "ErrMessage": "OP %s output %s has incorrect shape [%s], reason: %s.",
            "Arglist": "op_name, output_name, incorrect_shape, reason",
            "suggestion": {
                "Possible Cause": "Output tensor shape validation failed.",
                "Solution": "1. Review the reason provided.\n2. Check operator implementation and configuration."
            }
        },
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Argument_Tensor_Output_Shape",
            "ErrCode": "EZ0015",
            "ErrMessage": "OP %s output %s has incorrect shape size %s, it should be %s.",
            "Arglist": "op_name, output_name, incorrect_size, correct_size",
            "suggestion": {
                "Possible Cause": "Output tensor total element count does not match expected size.",
                "Solution": "1. Check output tensor size.\n2. Verify operator produces correct output element count."
            }
        },
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Output_Format",
            "ErrCode": "EZ0016",
            "ErrMessage": "OP %s output %s has incorrect format %s, it should be %s.",
            "Arglist": "op_name, output_name, incorrect_format, correct_format",
            "suggestion": {
                "Possible Cause": "Output tensor format does not match expected format (e.g., NC, NHWC, NCHW).",
                "Solution": "1. Check output tensor format.\n2. Verify operator configuration produces correct data format."
            }
        },
        {
            "errClass": "Operator Errors",
            "errTitle": "Invalid_Output_Dtype",
            "ErrCode": "EZ0017",
            "ErrMessage": "OP %s output %s has incorrect dtype %s, it should be %s.",
            "Arglist": "op_name, output_name, incorrect_dtype, correct_dtype",
            "suggestion": {
                "Possible Cause": "Output tensor data type does not match expected dtype.",
                "Solution": "1. Check output tensor data type.\n2. Verify operator configuration produces correct data type."
            }
        }
    ]
}
)";

REG_FORMAT_ERROR_MSG(g_mathErrorMsgJson.c_str(), g_mathErrorMsgJson.length());

} // namespace Math
} // namespace Ops
