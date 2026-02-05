/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file dynamic_partition_with_w_mc.h
 * \brief impl of DynamicPartition which multiple cores at axis W
 */

#ifndef OP_KERNEL_DYNAMIC_PARTITION_WITH_W_MC_H_
#define OP_KERNEL_DYNAMIC_PARTITION_WITH_W_MC_H_

#include "dynamic_partition_base.h"

namespace DynPart
{
using namespace AscendC;

template <typename T, bool isSingleW = false>
class DynPartWithWMC : public DynPartBase<T>
{
public:
    __aicore__ inline DynPartWithWMC(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR partitions, GM_ADDR y, GM_ADDR yshape,
                                const DynPartTilingData* tilingDataPtr, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    const DynPartTilingData* tdPtr_ = nullptr;
};

template <typename T, bool isSingleW>
__aicore__ inline void DynPartWithWMC<T, isSingleW>::Init(GM_ADDR x, GM_ADDR partitions, GM_ADDR y, GM_ADDR yshape,
                                                          const DynPartTilingData* tilingDataPtr, TPipe* pipeIn)
{
    tdPtr_ = tilingDataPtr;
    this->BaseInit(x, partitions, y, yshape, tilingDataPtr, pipeIn);
}

template <typename T, bool isSingleW>
__aicore__ inline void DynPartWithWMC<T, isSingleW>::Process()
{
    int32_t partLpCnt = tdPtr_->numPartitions / NUM_PARTITION_UNIT;
    int32_t partLeft = tdPtr_->numPartitions % NUM_PARTITION_UNIT;
    for (int32_t pLpIdx = 0; pLpIdx < partLpCnt; ++pLpIdx) {
        int32_t begPart = pLpIdx * NUM_PARTITION_UNIT;
        int32_t endPart = (pLpIdx + 1) * NUM_PARTITION_UNIT;
        this->SetPartBaseZero(this->pBaseQue_);
        if constexpr (!isSingleW) {
            this->MultiplePartProcess(this->pBaseQue_, begPart, endPart);
        } else {
            this->SinglePartProcess(this->pBaseQue_, begPart, endPart);
        }
        auto ubPartBase = this->pBaseQue_.template DeQue<uint64_t>();
        this->RefreshOutputShapes(ubPartBase, NUM_PARTITION_UNIT,
                                  static_cast<int64_t>(pLpIdx * NUM_PARTITION_UNIT * SHAPE_GAP));
        this->pBaseQue_.FreeTensor(ubPartBase);
    }
    if (partLeft > 0) {
        int32_t begPart = partLpCnt * NUM_PARTITION_UNIT;
        int32_t endPart = tdPtr_->numPartitions;
        this->SetPartBaseZero(this->pBaseQue_);
        if constexpr (!isSingleW) {
            this->MultiplePartProcess(this->pBaseQue_, begPart, endPart);
        } else {
            this->SinglePartProcess(this->pBaseQue_, begPart, endPart);
        }
        auto ubPartBase = this->pBaseQue_.template DeQue<uint64_t>();
        this->RefreshOutputShapes(ubPartBase, partLeft, partLpCnt * NUM_PARTITION_UNIT * SHAPE_GAP);
        this->pBaseQue_.FreeTensor(ubPartBase);
    }
}

}  // namespace DynPart

#endif  // OP_KERNEL_DYNAMIC_PARTITION_WITH_W_MC_H_