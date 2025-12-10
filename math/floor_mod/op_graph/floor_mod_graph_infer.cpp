/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file floor_mod_graph_infer.cpp
 * \brief floor_mod operater graph infer resource
 */

#include "infershape_elewise_util.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {

static ge::graphStatus InferDataType4FloorMod(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4FloorMod");
    context->SetOutputDataType(0, context->GetInputDataType(0));
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4FloorMod");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(FloorMod).InferDataType(InferDataType4FloorMod);
}; // namespace ops