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
 * \file log_aicpu_def.cpp
 * \brief log_aicpu def
 */

#include "register/op_def_registry.h"

namespace ops {
const char* DEFAULT_WORKSPACE_SIZE = "100"; // 记录AICPU算子日志信息内存大小，单位 KB
const char* MATH_AICPU_KERNEL_SO = "libmath_aicpu_kernels.so";

class Log : public OpDef {
public:
    explicit Log(const char* name) : OpDef(name)
    {
        this->Input("x").DataType(
            {ge::DT_UINT8, ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, ge::DT_DOUBLE,
             ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BOOL, ge::DT_COMPLEX64, ge::DT_COMPLEX128});
        this->Output("y").DataType(
            {ge::DT_FLOAT, ge::DT_DOUBLE, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_COMPLEX64, ge::DT_COMPLEX128});
        this->Attr("base").AttrType(OPTIONAL).Float(-1.0);
        this->Attr("scale").AttrType(OPTIONAL).Float(1.0);
        this->Attr("shift").AttrType(OPTIONAL).Float(0.0);

        this->AICPU().OpKernelLib("CUSTAICPUKernel");
        this->AICPU().KernelSo(MATH_AICPU_KERNEL_SO);
        this->AICPU().UserDefined(true);
        this->AICPU().ExtendCfgInfo("opInfo.subTypeOfInferShape", "1");
        this->AICPU().ExtendCfgInfo("opInfo.opsFlag", "OPS_FLAG_OPEN");
        this->AICPU().ExtendCfgInfo("opInfo.workspaceSize", DEFAULT_WORKSPACE_SIZE);
    }
};

OP_ADD(Log);
} // namespace ops