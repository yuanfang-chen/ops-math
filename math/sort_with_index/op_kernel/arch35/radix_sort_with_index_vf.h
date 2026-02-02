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
 * \file radix_sort_with_index_vf.h
 * \brief radix_sort_with_index Vector Fuction
 */

#ifndef RADIX_SORT_WITH_INDEX_VF_H
#define RADIX_SORT_WITH_INDEX_VF_H

template <int32_t NUM_PASS, typename T_INDEX, typename T_INDEX_TO>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM_NUM) __aicore__ void CopyExcusiveSumToGmB64(uint32_t excusiveBinOffset,
    __gm__ T_INDEX *excusiveBinsGm, __ubuf__ T_INDEX *blockExcusiveBuffer)
{
    for (int i = Simt::GetThreadIdx(); i < RADIX_SORT_BIN_NUM * NUM_PASS / 2; i += THREAD_DIM_NUM) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            uint32_t offset = i + j * RADIX_SORT_BIN_NUM * NUM_PASS / 2;
            T_INDEX srcData = blockExcusiveBuffer[offset];
            Simt::AtomicAdd<T_INDEX>(excusiveBinsGm + excusiveBinOffset + offset, srcData);
        }
    }
}

template <int32_t NUM_PASS, typename T_INDEX, typename T_INDEX_TO>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM_NUM) __aicore__ void CopyExcusiveSumToGmB8B16B32(uint32_t excusiveBinOffset,
    __gm__ T_INDEX *excusiveBinsGm, __ubuf__ T_INDEX *blockExcusiveBuffer)
{
    for (int i = Simt::GetThreadIdx(); i < RADIX_SORT_BIN_NUM * NUM_PASS; i += THREAD_DIM_NUM) {
        uint32_t offset = i;
        T_INDEX srcData = blockExcusiveBuffer[offset];
        Simt::AtomicAdd<T_INDEX>(excusiveBinsGm + excusiveBinOffset + offset, srcData);
    }
}

template <typename T, typename CONVERT_TYPE, typename UNSINGED_TYPE, int32_t NUM_PASS, bool IS_DESCEND>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM_NUM) __aicore__ void CopyOutGmWithIndex(uint32_t round, uint32_t tileDataStart, uint32_t cureTileSize,
                            uint32_t outputXUnsortedAxisOffset, uint32_t unsortedAxisIdOffset,
                            __ubuf__ uint16_t* blockExcusiveSumAddr, __gm__ volatile uint32_t* excusiveBinsGmAddr,
                            __ubuf__ int32_t* blockDataInGlobalPosAddr, __ubuf__ uint32_t* sortedIndexLocalAddr,
                            __ubuf__ int32_t* xInputIndexLocalAddr, __ubuf__ uint8_t* inputX8BitValueAddr,
                            __ubuf__ T* xInputValueLocalAddr, __ubuf__ uint32_t* blockHistFlagAddr,
                            __ubuf__ uint16_t* blockHistAddr, __gm__ volatile uint32_t* indexDoubleBufferGmAddr,
                            __gm__ volatile T* inputXDoubleBufferAddr)
{
    for (int i = Simt::GetThreadIdx(); i < RADIX_SORT_BIN_NUM; i += THREAD_DIM_NUM) {
        // how many data key = i and block id le to now block id
        uint32_t blockHistCumsumVal = blockHistFlagAddr[i];
        blockHistCumsumVal = blockHistCumsumVal & VALUE_MASK;
        // block key=i excusive sum
        uint32_t blockExcusiveSumVal = blockExcusiveSumAddr[i];
        // block key=i num
        uint32_t blockHistVal = blockHistAddr[i];
        // global key<i num
        uint32_t globalKeyOffsetVal = excusiveBinsGmAddr[unsortedAxisIdOffset + i + RADIX_SORT_BIN_NUM * round];
        // now block key=i pos
        // real stand for block data in global pos which not have in block pos
        uint32_t finalpos = globalKeyOffsetVal + blockHistCumsumVal - blockHistVal - blockExcusiveSumVal;
        blockDataInGlobalPosAddr[i] = finalpos;
    }
    Simt::ThreadBarrier();
    for (int i = Simt::GetThreadIdx(); i < cureTileSize; i += THREAD_DIM_NUM) {
        // i stand for pos
        // sorted lcoal index content  stand for data index
        uint32_t localDataIndex = sortedIndexLocalAddr[i];
        // blockDataInGlobalPos stand for one data in globa pos
        // i stand for data in now block pos
        uint32_t dataFinalGlobalPos = blockDataInGlobalPosAddr[inputX8BitValueAddr[localDataIndex]] + i;
        // store to gm
        inputXDoubleBufferAddr[dataFinalGlobalPos + outputXUnsortedAxisOffset] = xInputValueLocalAddr[localDataIndex];
        indexDoubleBufferGmAddr[dataFinalGlobalPos + outputXUnsortedAxisOffset] = xInputIndexLocalAddr[localDataIndex];
    }
}

#endif // RADIX_SORT_WITH_INDEX_VF_H