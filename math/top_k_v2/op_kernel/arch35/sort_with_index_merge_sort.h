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
 * \file radix_sort_with_index.h
 * \brief radix_sort_with_index kernel entry
 */

#ifndef SORT_WITH_INDEX_MERGE_SORT_H
#define SORT_WITH_INDEX_MERGE_SORT_H

#include "../../sort_with_index/arch35/merge_sort_with_index.h"

using namespace AscendC;
using namespace SortWithIndex;

template <typename T, typename CONVERT_TYPE, typename TILING_DATA_TYPE, bool IS_LARGEST, typename INDEX_TYPE>
class SortWithIndexMergeSort: public SortWithIndex::MergeSortWithIndex<T, CONVERT_TYPE, TILING_DATA_TYPE, IS_LARGEST, INDEX_TYPE> {
public:
    __aicore__ inline SortWithIndexMergeSort(){}
    __aicore__ inline void Init(GM_ADDR inputValue, GM_ADDR presetIndex, GM_ADDR value, GM_ADDR indices,
                                GM_ADDR workSpace, const TILING_DATA_TYPE* tilingData, TPipe* pipe);
}

template <typename T, typename CONVERT_TYPE, typename TILING_DATA_TYPE, bool IS_LARGEST, typename INDEX_TYPE>
__aicore__ inline void SortWithIndexMergeSort<T, CONVERT_TYPE, TILING_DATA_TYPE, IS_LARGEST, INDEX_TYPE>::Init(
    GM_ADDR inputValue, GM_ADDR presetIndex, GM_ADDR value, GM_ADDR indices, GM_ADDR workSpace,
    const TILING_DATA_TYPE* tilingData, TPipe* pipe)
{
    InitTilingData(tilingData);
    MergeSort::InitBuffers(inputValue, value, indices, workSpace, pipe);
    MergeSort::presetIndexGm_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(presetIndex));
    // vbs init
    MergeSortWithIndex::vbsSortMe.SetPipe(pipe);
    MergeSortWithIndex::vbsSortMe.MergeSortInitBuffer(MergeSort::numTileData_, MergeSort::oneCoreRowNum_, MergeSort::mergSortAcApiNeedBufferSize_);
}

template <typename T, typename CONVERT_TYPE, typename TILING_DATA_TYPE, bool IS_LARGEST, typename INDEX_TYPE>
__aicore__ inline void SortWithIndexMergeSort<T, CONVERT_TYPE, TILING_DATA_TYPE, IS_LARGEST, INDEX_TYPE>::InitTilingData(const TILING_DATA_TYPE* tilingData)
{
    // 尾轴size 512
    MergeSort::outputLastDimValue_ = tilingData->outputLastDimValueForSort;
    MergeSort::numTileData_ = tilingData->numTileDataSizeForSort;
    MergeSort::unsortedDimNum_ = tilingData->unsortedDimNumForSort;
    MergeSort::sortLoopTimes_ = tilingData->sortLoopTimesForSort;
    MergeSort::unsortedDimParallel_ = tilingData->unsortedDimParallelForSort;
    MergeSort::oneCoreRowNum_ = tilingData->oneCoreRowNumForSort;
    // 高阶API需要的临时空间大小
    MergeSort::mergSortAcApiNeedBufferSize_ = tilingData->mergSortAcApiNeedBufferSizeForSort;
    MergeSort::radixSortApiNeedSpace_ = tilingData->sortAcApiNeedBufferSizeForSort;
}
    
#endif // SORT_WITH_INDEX_MERGE_SORT_H
