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
#include "log/log.h"
#include "op_util.h"
#include "exe_graph/runtime/shape.h"
#include "runtime/infer_shape_context.h"

using namespace std;
using namespace Ops::Base;

namespace opproto {
static bool BroadcastDim(int64_t& dim1, const int64_t dim2)
{
    if (dim1 == dim2) {
        return true;
    }
    /* column is dim1, row is dim2, matrix value is broadcast(dim1, dim2)
    dim   0     1    d2
    0     0     0    E
    1     0     1    d2
    d1    E     d1   E
    */
    if ((dim1 != 1) && (dim2 != 1)) {
        string msg = ops::ConcatString(dim1, " and ", dim2, " cannot broadcast!");
        OP_LOGE("BroadcastDim", "%s", msg.c_str());
        return false;
    }
    dim1 = (dim1 == 1) ? dim2 : dim1;

    return true;
}

std::string ShapeCannotBroadcastMsg(const gert::Shape& shape1, const gert::Shape& shape2)
{
    std::string res = "shape ";
    res += ToString(shape1);
    res += " and ";
    res += ToString(shape2);
    res += " cannot broadcast!";
    return res;
}

static bool BroadcastShapeToOutShape(const gert::Shape* shape, gert::Shape* shapeOutput)
{
    OP_LOGD("BroadcastShapeToOutShape", "start broadcast %s to %s!", ToString(*shape).c_str(),
        ToString(*shapeOutput).c_str());
    const int64_t shapeLen = shape->GetDimNum();
    const int64_t shapeYLen = shapeOutput->GetDimNum();
    if (shapeLen > shapeYLen) {
        shapeOutput->SetDimNum(shapeLen);
        const int64_t lenSub = shapeLen - shapeYLen;
        for (int64_t i = shapeYLen; i > 0; i--) {
            int64_t dim1 = shape->GetDim(lenSub + i - 1);
            const int64_t dim2 = shapeOutput->GetDim(i - 1);
            if (!BroadcastDim(dim1, dim2)) {
                string msg = ops::ConcatString(dim1, " and ", dim2, " cannot broadcast!");
                OP_LOGE("BroadcastShapeToOutShape", "%s", msg.c_str());
                return false;
            }
            shapeOutput->SetDim(lenSub + i - 1, dim1);
        }
        for (int64_t i = 0; i < lenSub; i++) {
            shapeOutput->SetDim(i, shape->GetDim(i));
        }
    } else {
        const int64_t lenSub = shapeYLen - shapeLen;
        for (int64_t i = 0; i < shapeLen; i++) {
            int64_t dim1 = shapeOutput->GetDim(lenSub + i);
            const int64_t dim2 = shape->GetDim(i);
            if (!BroadcastDim(dim1, dim2)) {
                string msg = ops::ConcatString(dim1, " and ", dim2, " cannot broadcast!");
                OP_LOGE("BroadcastShapeToOutShape", "%s", msg.c_str());
                return false;
            }
            shapeOutput->SetDim(lenSub + i, dim1);
        }
    }
    return true;
}

bool BroadcastShape(const gert::Shape* in1Shape, const gert::Shape* in2Shape, gert::Shape* outShape)
{
    *outShape = *in1Shape;

    OP_CHECK_IF(!BroadcastShapeToOutShape(in2Shape, outShape),
        OP_LOGE("BroadcastShape", "%s", ShapeCannotBroadcastMsg(*in2Shape, *in1Shape).c_str()), return false);
    return true;
}

bool BroadcastShape(const std::vector<const gert::Shape*>& inShapes, gert::Shape* outShape)
{
    size_t size = inShapes.size();
    OP_CHECK_IF(size == 0, OP_LOGE("BroadcastShape", "inShapes is empty!"), return false);
    *outShape = *inShapes[0];

    for (size_t i = 1; i < size; i++) {
        OP_CHECK_IF(!BroadcastShapeToOutShape(inShapes[i], outShape),
            OP_LOGE("BroadcastShape", "%s", ShapeCannotBroadcastMsg(*inShapes[i], *outShape).c_str()), return false);
    }

    return true;
}

bool BroadcastShape(const gert::Shape** inShapes, size_t size, gert::Shape* outShape)
{
    OP_CHECK_IF(size == 0, OP_LOGE("BroadcastShape", "inShapes is empty!"), return false);
    *outShape = *inShapes[0];

    for (size_t i = 1; i < size; i++) {
        OP_CHECK_IF(!BroadcastShapeToOutShape(inShapes[i], outShape),
            OP_LOGE("BroadcastShape", "%s", ShapeCannotBroadcastMsg(*inShapes[i], *outShape).c_str()), return false);
    }

    return true;
}

} // namespace opproto

#endif  // OP_PROTO_INFERSHAPE_H_