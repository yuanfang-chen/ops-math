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
 * \file op_proto_util.h
 * \brief
 */

#ifndef OP_PROTO_INFERSHAPE_H_
#define OP_PROTO_INFERSHAPE_H_

#include <string>
#include "exe_graph/runtime/shape.h"
#include "runtime/infer_shape_context.h"

namespace opproto {
bool BroadcastShape(const gert::Shape* in1Shape, const gert::Shape* in2Shape, gert::Shape* outShape);
bool BroadcastShape(const std::vector<const gert::Shape*>& inShapes, gert::Shape* outShape);
bool BroadcastShape(const gert::Shape** inShapes, size_t size, gert::Shape* outShape);
std::string ShapeCannotBroadcastMsg(const gert::Shape& shape1, const gert::Shape& shape2);
} // namespace opproto

#endif  // OP_PROTO_INFERSHAPE_H_