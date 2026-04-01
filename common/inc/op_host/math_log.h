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
 * \file math_log.h
 * \brief Math operator log interfaces for input/output validation
 */
#ifndef MATH_LOG_H
#define MATH_LOG_H

#include <string>
#include <vector>
#include "base/err_msg.h"

namespace Ops {
namespace Math {

#ifndef MATH_SUBMOD_NAME
#define MATH_SUBMOD_NAME "MATH_OPS"
#endif

/**
 * @brief Math operator error logging macros for input/output validation
 *
 * These macros provide standardized error reporting for math operators
 * with detailed shape, format, and dtype validation messages.
 */

// ============================================================================
// Input Validation Macros (EZ0008-EZ0011)
// ============================================================================

/**
 * EZ0008: 算子x的输入y shape异常，应该是
 * opName:string - 算子名称
 * inputName:string - 输入名称
 * incorrectShape:string - 错误的形状
 * correctShape:string - 正确的形状
 * errMessage: OP[opName] input[inputName] has incorrect shape[: incorrectShape], it should be[: correctShape].
 */
#define OP_LOGE_MATH_INVALID_INPUT_SHAPE(opName, inputName, incorrectShape, correctShape) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] input[%s] has incorrect shape[: %s], it should be[: %s].", \
            opName, inputName, incorrectShape, correctShape); \
        const std::vector<const char*> msgKey = {"op_name", "input_name", "incorrect_shape", "correct_shape"}; \
        const std::vector<const char*> msgvalue = {opName, inputName, incorrectShape, correctShape}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0008", msgKey, msgvalue); \
    } while (0)

/**
 * EZ0009: 算子x的输入y shape dim异常，应该是
 * opName:string - 算子名称
 * inputName:string - 输入名称
 * incorrectDim:string - 错误的维度
 * correctDim:string - 正确的维度
 * errMessage: OP[opName] input[inputName] has incorrect shape dim[: incorrectDim], it should be[: correctDim].
 */
#define OP_LOGE_MATH_INVALID_INPUT_SHAPE_DIM(opName, inputName, incorrectDim, correctDim) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] input[%s] has incorrect shape dim[: %s], it should be[: %s].", \
            opName, inputName, incorrectDim, correctDim); \
        const std::vector<const char*> msgKey = {"op_name", "input_name", "incorrect_dim", "correct_dim"}; \
        const std::vector<const char*> msgvalue = {opName, inputName, incorrectDim, correctDim}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0009", msgKey, msgvalue); \
    } while (0)

/**
 * EZ0010: 算子x的输入y shape异常，原因是
 * opName:string - 算子名称
 * inputName:string - 输入名称
 * reason:string - 异常原因
 * errMessage: OP[opName] input[inputName] has incorrect shape, reason: reason.
 */
#define OP_LOGE_MATH_INVALID_INPUT_SHAPE_REASON(opName, inputName, reason) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] input[%s] has incorrect shape, reason: %s.", \
            opName, inputName, reason); \
        const std::vector<const char*> msgKey = {"op_name", "input_name", "reason"}; \
        const std::vector<const char*> msgvalue = {opName, inputName, reason}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0010", msgKey, msgvalue); \
    } while (0)

/**
 * EZ0011: 算子x的输入y shape size异常，应该是
 * opName:string - 算子名称
 * inputName:string - 输入名称
 * incorrectSize:string - 错误的大小
 * correctSize:string - 正确的大小
 * errMessage: OP[opName] input[inputName] has incorrect shape size[: incorrectSize], it should be[: correctSize].
 */
#define OP_LOGE_MATH_INVALID_INPUT_SHAPESIZE(opName, inputName, incorrectSize, correctSize) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] input[%s] has incorrect shape size[: %s], it should be[: %s].", \
            opName, inputName, incorrectSize, correctSize); \
        const std::vector<const char*> msgKey = {"op_name", "input_name", "incorrect_size", "correct_size"}; \
        const std::vector<const char*> msgvalue = {opName, inputName, incorrectSize, correctSize}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0011", msgKey, msgvalue); \
    } while (0)

// ============================================================================
// Output Validation Macros (EZ0012-EZ0017)
// ============================================================================

/**
 * EZ0012: 算子x的输出y shape异常，应该是
 * opName:string - 算子名称
 * outputName:string - 输出名称
 * incorrectShape:string - 错误的形状
 * correctShape:string - 正确的形状
 * errMessage: OP[opName] output[outputName] has incorrect shape[: incorrectShape], it should be[: correctShape].
 */
#define OP_LOGE_MATH_INVALID_OUTPUT_SHAPE(opName, outputName, incorrectShape, correctShape) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] output[%s] has incorrect shape[: %s], it should be[: %s].", \
            opName, outputName, incorrectShape, correctShape); \
        const std::vector<const char*> msgKey = {"op_name", "output_name", "incorrect_shape", "correct_shape"}; \
        const std::vector<const char*> msgvalue = {opName, outputName, incorrectShape, correctShape}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0012", msgKey, msgvalue); \
    } while (0)

/**
 * EZ0013: 算子x的输出y shape dim异常，应该是
 * opName:string - 算子名称
 * outputName:string - 输出名称
 * incorrectDim:string - 错误的维度
 * correctDim:string - 正确的维度
 * errMessage: OP[opName] output[outputName] has incorrect shape dim[: incorrectDim], it should be[: correctDim].
 */
#define OP_LOGE_MATH_INVALID_OUTPUT_SHAPE_DIM(opName, outputName, incorrectDim, correctDim) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] output[%s] has incorrect shape dim[: %s], it should be[: %s].", \
            opName, outputName, incorrectDim, correctDim); \
        const std::vector<const char*> msgKey = {"op_name", "output_name", "incorrect_dim", "correct_dim"}; \
        const std::vector<const char*> msgvalue = {opName, outputName, incorrectDim, correctDim}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0013", msgKey, msgvalue); \
    } while (0)

/**
 * EZ0014: 算子x的输出y shape异常，原因是
 * opName:string - 算子名称
 * outputName:string - 输出名称
 * reason:string - 异常原因
 * errMessage: OP[opName] output[outputName] has incorrect shape, reason: reason.
 */
#define OP_LOGE_MATH_INVALID_OUTPUT_SHAPE_REASON(opName, outputName, reason) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] output[%s] has incorrect shape, reason: %s.", \
            opName, outputName, reason); \
        const std::vector<const char*> msgKey = {"op_name", "output_name", "reason"}; \
        const std::vector<const char*> msgvalue = {opName, outputName, reason}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0014", msgKey, msgvalue); \
    } while (0)

/**
 * EZ0015: 算子x的输出y shape size异常，应该是
 * opName:string - 算子名称
 * outputName:string - 输出名称
 * incorrectSize:string - 错误的大小
 * correctSize:string - 正确的大小
 * errMessage: OP[opName] output[outputName] has incorrect shape size[: incorrectSize], it should be[: correctSize].
 */
#define OP_LOGE_MATH_INVALID_OUTPUT_SHAPESIZE(opName, outputName, incorrectSize, correctSize) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] output[%s] has incorrect shape size[: %s], it should be[: %s].", \
            opName, outputName, incorrectSize, correctSize); \
        const std::vector<const char*> msgKey = {"op_name", "output_name", "incorrect_size", "correct_size"}; \
        const std::vector<const char*> msgvalue = {opName, outputName, incorrectSize, correctSize}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0015", msgKey, msgvalue); \
    } while (0)

/**
 * EZ0016: 算子x的输出y format异常，应该是
 * opName:string - 算子名称
 * outputName:string - 输出名称
 * incorrectFormat:string - 错误的格式
 * correctFormat:string - 正确的格式
 * errMessage: OP[opName] output[outputName] has incorrect format[: incorrectFormat], it should be[: correctFormat].
 */
#define OP_LOGE_MATH_INVALID_OUTPUT_FORMAT(opName, outputName, incorrectFormat, correctFormat) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] output[%s] has incorrect format[: %s], it should be[: %s].", \
            opName, outputName, incorrectFormat, correctFormat); \
        const std::vector<const char*> msgKey = {"op_name", "output_name", "incorrect_format", "correct_format"}; \
        const std::vector<const char*> msgvalue = {opName, outputName, incorrectFormat, correctFormat}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0016", msgKey, msgvalue); \
    } while (0)

/**
 * EZ0017: 算子x的输出y dtype异常，应该是
 * opName:string - 算子名称
 * outputName:string - 输出名称
 * incorrectDtype:string - 错误的数据类型
 * correctDtype:string - 正确的数据类型
 * errMessage: OP[opName] output[outputName] has incorrect dtype[: incorrectDtype], it should be[: correctDtype].
 */
#define OP_LOGE_MATH_INVALID_OUTPUT_DTYPE(opName, outputName, incorrectDtype, correctDtype) \
    do { \
        OP_LOGE_WITHOUT_REPORT( \
            opName, "OP[%s] output[%s] has incorrect dtype[: %s], it should be[: %s].", \
            opName, outputName, incorrectDtype, correctDtype); \
        const std::vector<const char*> msgKey = {"op_name", "output_name", "incorrect_dtype", "correct_dtype"}; \
        const std::vector<const char*> msgvalue = {opName, outputName, incorrectDtype, correctDtype}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0017", msgKey, msgvalue); \
    } while (0)

} // namespace Math
} // namespace Ops

#endif // MATH_LOG_H
