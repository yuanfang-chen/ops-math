/**
 * Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
 * This File is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
 * Please refer to the Licence for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file is_finite.cc
 * \brief
 */
#include "infershape_elewise_util.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShape4IsFinite(gert::InferShapeContext* context)
{
    return Ops::Base::InferShape4Elewise(context);
}

static ge::graphStatus InferDataType4SingleOutBool(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, DT_BOOL);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(IsFinite).InferShape(InferShape4IsFinite).InferDataType(InferDataType4SingleOutBool);
} // namespace ops