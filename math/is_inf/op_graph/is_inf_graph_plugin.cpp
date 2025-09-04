/**
 * Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
 * This File is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
 * Please refer to the Licence for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file is_inf_graph_plugin.cpp
 * \brief is_inf operater graph plugin resource
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {

static ge::graphStatus InferDataType4SingleOutBool2(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, DT_BOOL);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP(IsInf).InferDataType(InferDataType4SingleOutBool2);

}; // namespace ops