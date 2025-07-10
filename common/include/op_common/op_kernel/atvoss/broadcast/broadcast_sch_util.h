/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file broadcast_template_util.h
 * \brief
 */
#ifndef ASCENDC_BROADCAST_TMPLATE_UTILS_H_
#define ASCENDC_BROADCAST_TMPLATE_UTILS_H_

#include "broadcast_base_struct.h"

template <class ElemDag, size_t N>
__aicore__ inline void GetUbBroadcastShapeInfo(const int64_t (&oriShape)[N], int64_t inputUblength[2],
                                               uint32_t (&ubFormershape)[N], uint32_t (&ubTailshape)[N],
                                               const BroadcastBaseTilingData<ElemDag>* tilingData)
{
    int64_t ubFormerLength = 1;
    int64_t ubTailLength = 1;
    if (oriShape[tilingData->ubSplitAxis] == 1) {
        ubFormershape[0] = 1;
        ubTailshape[0] = 1;
    } else {
        ubTailshape[0] = tilingData->ubTail;
        ubTailLength = tilingData->ubTail;
        ubFormershape[0] = tilingData->ubFormer;
        ubFormerLength = tilingData->ubFormer;
    }

    int j = 1;
    for (uint64_t i = tilingData->ubSplitAxis + 1; i < tilingData->shapeLen; i++) {
        ubFormershape[j] = oriShape[i];
        ubTailshape[j] = oriShape[i];
        ubFormerLength *= oriShape[i];
        ubTailLength *= oriShape[i];
        j = j + 1;
    }

    inputUblength[0] = ubFormerLength;
    inputUblength[1] = ubTailLength;
}
#endif