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
 * \file split_v_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus CheckInputs(const gert::Shape* xShape, const int64_t* sizeSplits, int64_t &splitDim, int64_t splitNum)
{
    //check splitDim
    const int64_t xRank = xShape->GetDimNum();
    if (splitDim < 0) {
        splitDim += xRank;
    }
    if (splitDim < 0 || splitDim >= xRank) {
       // OP_LOGE("SPLIT_V", "The value of split_dim must be in the range of [-rank, rank-1], but got split_dim = %d and rank = %d.", splitDim, xRank);    
        return GRAPH_FAILED;
    }

    bool xRankKnown = xShape->GetDim(splitDim) > 0;
    int32_t unKnownSizeIndex = -1;
    int64_t totalSizeSplits = 0;
    
    for(int i = 0; i < splitNum; i++) {
        if(sizeSplits[i] == -1) {
            if(unKnownSizeIndex != -1) {
          //      OP_LOGE("SPLIT_V", "Only one element of size_splits can be -1, but got size_splits[%d] and size_splits[%d] are both -1.", unKnownSizeIndex, i);
                return GRAPH_FAILED;
            }
            unKnownSizeIndex = i;
            continue;
        }
        totalSizeSplits += sizeSplits[i];
    }

    if(!xRankKnown && unKnownSizeIndex != -1){
      //  OP_LOGE("SPLIT_V", "The size of the split dimension must be known when size_splits contains -1, but got size_splits[%d] = -1 and the size of the split dimension is unknown.", unKnownSizeIndex);
        return GRAPH_FAILED;
    }

    if(unKnownSizeIndex != -1){
        if(totalSizeSplits >= xShape->GetDim(splitDim)){
       //     OP_LOGE("SPLIT_V", "The value of the unknown element in size_splits must be less than the size of the split dimension minus the sum of the known elements, but got size_splits[%d] = -1, the sum of the known elements is %d, and the size of the split dimension is %d.", unKnownSizeIndex, totalSizeSplits, xShape->GetDim(splitDim));
            return GRAPH_FAILED;
        }
        //sizeSplits[unKnownSizeIndex] = xShape->GetDim(splitDim) - totalSizeSplits;
    }else{
        if(xRankKnown && totalSizeSplits != xShape->GetDim(splitDim)){
        //    OP_LOGE("SPLIT_V", "The sum of size_splits must be equal to the size of the split dimension (%d), but got %d.", xShape->GetDim(splitDim), totalSizeSplits);
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}

// static ge::graphStatus upgradeXShape(const gert::Shape* xShape, const int64_t* sizeSplits, int64_t splitDim, int64_t splitNum)
// {
//     //upgrade xShape when xShape's rank is less than splitDim + 1
//     int64_t totalSizeSplits = 0;
//     for(int i = 0; i < splitNum; i++){
//         totalSizeSplits += sizeSplits[i];
//     }
//     xShape->SetDim(splitDim, totalSizeSplits);
//     return GRAPH_SUCCESS;
// }

// static ge::graphStatus upgradeSplitDim(const int64_t* splitDimAttr, int64_t splitDim)
// {
//     *splitDimAttr = splitDim;
//     return GRAPH_SUCCESS;
// }

static ge::graphStatus InferShapeSplitV(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);    
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    
    auto sizeSplitsList = context->GetAttrs()->GetListInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, sizeSplitsList);
    
    const int64_t *sizeSplits = sizeSplitsList->GetData();
    OP_CHECK_NULL_WITH_CONTEXT(context, sizeSplits);
    
    auto splitDimAttr = context->GetAttrs()->GetInt(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, splitDimAttr);

    const int64_t splitNum = sizeSplitsList->GetSize();
    int64_t splitDim = *splitDimAttr;

    //Todo: CheckTheDataType()

    if(CheckInputs(xShape, sizeSplits, splitDim, splitNum) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    // upgradeSplitDim(splitDimAttr, splitDim);
    // upgradeXShape(xShape, sizeSplits, splitDim, splitNum);
    

    for (int i = 0; i < splitNum; ++i) {
        gert::Shape* outShape = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
        *outShape = *xShape;
        outShape->SetDim(static_cast<size_t>(splitDim), sizeSplits[i]);
    }

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SplitV).InferShape(InferShapeSplitV);
} // namespace ops