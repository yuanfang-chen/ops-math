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
 * \file reduce_mean_with_count.h
 * \brief
 */
#ifndef __REDUCE_MEAN_WITH_COUNT_H__
#define __REDUCE_MEAN_WITH_COUNT_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_mean_with_count_tiling_data.h"
#include "reduce_mean_with_count_tiling_key.h"

namespace NsReduceMeanWithCount {

using namespace AscendC;

constexpr static const int32_t DOUBLE_BUFFER_NUM = 2;
constexpr static const int32_t SINGLE_BUFFER_NUM = 1;

template <typename T, typename DTYPE=T>
class ReduceMeanWithCount {
public:
    __aicore__ inline ReduceMeanWithCount(){};

    template <int METHOD>
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace,
        const ReduceMeanWithCountTilingData* tilingData);

    template <int METHOD>
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInA(int32_t roundA, int32_t roundR);
    __aicore__ inline void CopyOutA(int32_t roundA);
    __aicore__ inline void ReduceInsideCore();

    __aicore__ inline void SmallReduce();
    __aicore__ inline void BigReduceA();
    __aicore__ inline void ReduceBetweenCore();

private:
    __aicore__ inline void CopyInB(int32_t roundA, int32_t roundR);

private:
    __aicore__ inline void CopyInSmallBlock(
        AscendC::LocalTensor<T>& x, AscendC::LocalTensor<T>& count, AscendC::LocalTensor<T>& count_sum, int64_t src_a,
        int64_t src_r, int64_t dst_a, int64_t dst_r);
    __aicore__ inline void CopyOutSmallBlock(int32_t dst_outer_a);

    __aicore__ inline static int64_t GetInputGMPositionOnAxis(const DimCoordInfo* info, int64_t outer_pos, bool& incomplete);
    __aicore__ inline int64_t GetOutGMPositionOnAxis(int64_t outer_pos, bool& incomplete);
    __aicore__ inline static int64_t GetGMBeginPosition(
        const DimCoordInfo* ainfo, const DimCoordInfo* rinfo, int64_t outer_a, int64_t outer_r, bool& incomplete);
private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inputQueueX_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inputQueueCount_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inputQueueCountSum_;

    TBuf<QuePosition::VECCALC> castTmp1; 
    TBuf<QuePosition::VECCALC> castTmp2;
    TBuf<QuePosition::VECCALC> castTmp3;

    //totalSmallBlockInputLen * sizeof(DTYPE)
    TBuf<QuePosition::VECCALC> calcTmp1;
    //totalSmallBlockInputLen * sizeof(DTYPE)
    TBuf<QuePosition::VECCALC> calcTmp2;
    //totalSmallBlockReducedLen * sizeof(DTYPE)
    TBuf<QuePosition::VECCALC> calcTmpReduce;

    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outputQueueY_;

    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> countGm;
    AscendC::GlobalTensor<T> countSumGm;
    AscendC::GlobalTensor<T> yGM;

    AscendC::GlobalTensor<DTYPE> workGlobalMemory;

    const ReduceMeanWithCountTilingData* tilingData;

    size_t currentSmallBlockInputLen;
    int64_t currentCoreTileALen;
    int64_t currentCoreTileRLen;
};

template <typename T, typename DTYPE>
template <int METHOD>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::Init(
    GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace,
    const ReduceMeanWithCountTilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();

    if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_A) {
        // 顺序算R剩余K个，然后二叉树归约R
        // 要求尽可能并行放R
    } else if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_B) {
        //
    }

    xGm.SetGlobalBuffer((__gm__ T*)x);
    countGm.SetGlobalBuffer((__gm__ T*)count);
    countSumGm.SetGlobalBuffer((__gm__ T*)count_sum);
    yGM.SetGlobalBuffer((__gm__ T*)y);

    workGlobalMemory.SetGlobalBuffer((__gm__ T*)workspace);

    // 每个小块大小都是 tilingData->smallBlockInputLenAligned
    const int64_t totalSmallBlockInputLen = tilingData->smallBlockInputLenAligned * tilingData->n_a * tilingData->n_r;

    pipe_.InitBuffer(inputQueueX_, DOUBLE_BUFFER_NUM, totalSmallBlockInputLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCount_, DOUBLE_BUFFER_NUM, totalSmallBlockInputLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCountSum_, DOUBLE_BUFFER_NUM, totalSmallBlockInputLen * sizeof(T));
    
    if constexpr (!std::is_same<T,DTYPE>::value) {
        pipe_.InitBuffer(castTmp1, totalSmallBlockInputLen * sizeof(DTYPE));
        pipe_.InitBuffer(castTmp2, totalSmallBlockInputLen * sizeof(DTYPE));
        pipe_.InitBuffer(castTmp3, totalSmallBlockInputLen * sizeof(DTYPE));
    }

    pipe_.InitBuffer(calcTmp1, totalSmallBlockInputLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp2, totalSmallBlockInputLen * sizeof(DTYPE));

    const int64_t totalSmallBlockReducedLen = tilingData->innerACntAligned * tilingData->n_a * tilingData->n_r;
    pipe_.InitBuffer(calcTmpReduce, totalSmallBlockReducedLen * sizeof(DTYPE));

    const int64_t totalSmallBlockOutputLen = tilingData->innerACntAligned * tilingData->n_a;
    pipe_.InitBuffer(outputQueueY_, DOUBLE_BUFFER_NUM, totalSmallBlockOutputLen * sizeof(T));
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CopyInA(int32_t roundA, int32_t roundR)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    AscendC::LocalTensor<T> xLocal = inputQueueX_.AllocTensor<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.AllocTensor<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.AllocTensor<T>();

    // 顺序算R剩余1个，然后放到GM中，原子加，二叉树归约R，再原子加到输出的位置
    // 要求不同核间尽可能并行放R

    //计算本轮A坐标
    currentCoreTileALen = roundA < tilingData->outATileInfo.incompleteRound ?
        tilingData->outATileInfo.bigCoreFullTileLen :
        tilingData->outATileInfo.bigCoreIncompleteTileLen;
    int64_t src_a = roundA * tilingData->n_a;


    //计算本核心R坐标

    int64_t tileRLen = roundR < tilingData->outRTileInfo.incompleteRound ? 
        tilingData->outRTileInfo.bigCoreFullTileLen :
        tilingData->outRTileInfo.bigCoreIncompleteTileLen;
    
    int64_t coreBeginR = blockIdx * (tileRLen-1) + std::min(blockIdx, tilingData->bigCoreCount);
    currentCoreTileRLen = tileRLen - (blockIdx < tilingData->bigCoreCount ? 0 : 1);
    int64_t src_r = roundR * tilingData->n_r + coreBeginR;

    for (int64_t i = 0; i <= currentCoreTileALen; i++) {
        for (int64_t j = 0; j <= currentCoreTileRLen; j++) {
            CopyInSmallBlock(xLocal, countLocal, countSumLocal, src_a + i, src_r + j, i, j);
        }
    }

    inputQueueX_.EnQue(xLocal);
    inputQueueX_.EnQue(countLocal);
    inputQueueX_.EnQue(countSumLocal);
}

template <typename T, typename DTYPE>
__aicore__ inline int64_t ReduceMeanWithCount<T,DTYPE>::GetInputGMPositionOnAxis(
    const DimCoordInfo* info, int64_t outer_pos, bool& incomplete)
{
    int64_t pos = 0;
    if (info->dimCount > 0) {
        // 大块坐标最低维可能对应多步
        int64_t outerDim0Len = ((info->len[0] + info->step0 - 1) / info->step0);
        int64_t k = outer_pos % outerDim0Len;
        if (info->incompleteOuterPos > 0 && k == info->incompleteOuterPos) {
            incomplete = true;
        }
        pos += outer_pos % outerDim0Len * info->stride[0];
        outer_pos /= outerDim0Len;

        for (int64_t i = 1; i < info->dimCount; i++) {
            pos += outer_pos % (info->len[i]) * info->stride[i];
            outer_pos /= info->len[i];
        }
    }
    return pos;
}
template <typename T, typename DTYPE>
__aicore__ inline int64_t ReduceMeanWithCount<T,DTYPE>::GetOutGMPositionOnAxis(
    int64_t outer_pos, bool& incomplete)
{
    const auto &info = tilingData->bigBlockACoordInfo;
    int64_t pos = 0;
    if (tilingData->bigBlockACoordInfo.dimCount>0) {
        // 大块坐标最低维可能对应多步
        int64_t outerDim0Len = ((info.len[0] + info.step0 - 1) / info.step0);
        int64_t k = outer_pos % outerDim0Len;
        if (info.incompleteOuterPos > 0 && k == info.incompleteOuterPos) {
            incomplete = true;
        }

        pos += outer_pos % outerDim0Len * tilingData->FA * tilingData->s;
        outer_pos /= outerDim0Len;

        for (int64_t i = 1; i < info->dimCount; i++) {
            pos += outer_pos % (info->len[i]) * info->stride[i];
            outer_pos /= info->len[i];
        }
    }
    return pos;
}

template <typename T, typename DTYPE>
__aicore__ inline int64_t ReduceMeanWithCount<T,DTYPE>::GetGMBeginPosition(
    const DimCoordInfo* aInfo, const DimCoordInfo* rInfo, int64_t outer_a, int64_t outer_r, bool& incomplete)
{
    return GetInputGMPositionOnAxis(aInfo, outer_a, incomplete) + GetInputGMPositionOnAxis(rInfo, outer_r, incomplete);
}

// 将 GM 中的[src_a][src_r]对应的3个小块复制到localtensor中
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CopyInSmallBlock(
    AscendC::LocalTensor<T>& x, AscendC::LocalTensor<T>& count, AscendC::LocalTensor<T>& count_sum, int64_t src_outer_a,
    int64_t src_outer_r, int64_t dst_outer_a, int64_t dst_outer_r)
{
    // 计算xGM对应的小块开始地址

    bool incomplete = false;
    int64_t gmBeginPosition = GetGMBeginPosition(
        &this->tilingData->bigBlockACoordInfo, &this->tilingData->bigBlockRCoordInfo, src_outer_a, src_outer_r,
        incomplete);
    
    this->currentSmallBlockInputLen = incomplete ? this->tilingData->incompleteSmallBlockInputLen : this->tilingData->smallBlockInputLen;
    DataCopyExtParams dataCopyExtParams{
        1,
        this->currentSmallBlockInputLen*sizeof(T),
        0, 0, 0};
    DataCopyPadExtParams<T> dataCopyPadExtParams{
        !incomplete,
        0,                                                             // left
        incomplete ? this->tilingData->incompleteSmallBlockPadLen : 0, // right
        static_cast<T>(0)};
    int64_t localBeginPosition =
        (dst_outer_a * currentCoreTileRLen + dst_outer_r) * this->tilingData->smallBlockInputLenAligned;

    AscendC::DataCopyPad(x[localBeginPosition], xGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);
    AscendC::DataCopyPad(count[localBeginPosition], countGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);

    dataCopyPadExtParams.paddingValue = static_cast<T>(1);
    AscendC::DataCopyPad(
        count_sum[localBeginPosition], countSumGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CopyOutSmallBlock(int32_t dst_outer_a)
{
    // 计算xGM对应的小块开始地址
    bool incomplete = false;
    (void)GetInputGMPositionOnAxis(&tilingData->bigBlockACoordInfo, dst_outer_a, incomplete);
    
    int64_t localBeginPosition = dst_outer_a * tilingData->smallBlockInputLenAligned;
    

    // AscendC::DataCopyPad(
    //     count_sum[localBeginPosition], countSumGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CopyOutA(int32_t roundA)
{
    for (int64_t i = 0; i <= currentCoreTileALen; i++) {
        CopyOutSmallBlock(roundA * tilingData->n_a);
    }
}



// 结果存放在reducedTempTensor中
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceInsideCore()
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.DeQue();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.DeQue();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.DeQue();

    AscendC::LocalTensor<DTYPE> tempTensor1 = calcTmp1.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> tempTensor2 = calcTmp2.Get<DTYPE>();

    // 计算结果
    if constexpr (!std::is_same<T,DTYPE>::value) {
        AscendC::LocalTensor<DTYPE> castTmp1Local = castTmp1.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp2Local = castTmp2.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp3Local = castTmp3.Get<DTYPE>();

        AscendC::Cast<DTYPE, T>(castTmp1Local, xLocal);
        AscendC::Cast<DTYPE, T>(castTmp2Local, countLocal);
        AscendC::Cast<DTYPE, T>(castTmp3Local, countSumLocal);

        AscendC::Mul(tempTensor1, castTmp1Local, castTmp2Local, this->currentSmallBlockInputLen);
        AscendC::Div(tempTensor2, tempTensor1, castTmp3Local, this->currentSmallBlockInputLen);
    } else {
        AscendC::Mul(tempTensor1, xLocal, countLocal, this->currentSmallBlockInputLen);
        AscendC::Div(tempTensor2, tempTensor1, countSumLocal, this->currentSmallBlockInputLen);
    }

    // 小块归约
    SmallReduce();

    // 大块归约
    BigReduceA();


    inputQueueX_.FreeTensor(xLocal);
    inputQueueX_.FreeTensor(countLocal);
    inputQueueX_.FreeTensor(countSumLocal);
}

// 归约掉小块中的R
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::SmallReduce()
{
    AscendC::LocalTensor<DTYPE> smallBlock = calcTmp2.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmpReduce.Get<DTYPE>();
    
    if(tilingData->smallBlockInputLen <= VECTOR_OP_MASK_LENGTH) {
        // 1次WholeReduceSum
        size_t smallBlockBegin=0, reducedTempTensorBegin=0;
        for(int outer_a=0; outer_a<currentCoreTileALen; outer_a++) {
            for(int outer_r=0; outer_r<currentCoreTileRLen; outer_r++) {

                for(int inner_a=0; inner_a<tilingData->innerACnt; inner_a++) {
                    AscendC::WholeReduceSum(
                        reducedTempTensor[
                            reducedTempTensorBegin +
                            inner_a
                        ], //dst
                        smallBlock[smallBlockBegin], //src
                        tilingData->mask[inner_a][0], //mask
                        1, //repeatTime
                        1, //dstRepStride
                        1, //srcBlkStride，mask已经确定了
                        1 //srcRepStride
                    );
                }

                reducedTempTensorBegin += tilingData->innerACntAligned;
                smallBlockBegin += tilingData->smallBlockInputLenAligned;
            }
        }
    } else {
        // TODO 检查calcTmp1空间够不够用（2*tilingData->innerACntAligned）
        AscendC::LocalTensor<DTYPE> countTempTensor = calcTmp1.Get<DTYPE>();
        // 2次WholeReduceSum
        size_t smallBlockBegin=0, reducedTempTensorBegin=0;
        for(int outer_a=0; outer_a<currentCoreTileALen; outer_a++) {
            for(int outer_r=0; outer_r<currentCoreTileRLen; outer_r++) {

                for(int inner_a=0; inner_a<tilingData->innerACnt; inner_a++) {
                    // 处理256Bytes
                    AscendC::WholeReduceSum(
                        countTempTensor[
                            inner_a
                        ], //dst
                        smallBlock[smallBlockBegin], //src
                        tilingData->mask[inner_a][0], //mask
                        1, //repeatTime
                        1, //dstRepStride
                        1, //srcBlkStride，mask已经确定了
                        1 //srcRepStride
                    );
                    AscendC::WholeReduceSum(
                        countTempTensor[
                            inner_a + tilingData->innerACntAligned
                        ], //dst
                        smallBlock[
                            smallBlockBegin + VECTOR_OP_DATABLOCK_SIZE/sizeof(DTYPE)
                        ], //src
                        tilingData->mask[inner_a][1], //mask
                        1, //repeatTime
                        1, //dstRepStride
                        1, //srcBlkStride，mask已经确定了
                        1 //srcRepStride
                    );
                }

                AscendC::Add(
                    reducedTempTensor[
                        reducedTempTensorBegin
                    ],
                    countTempTensor,
                    countTempTensor[tilingData->innerACntAligned],
                    tilingData->innerACnt
                );

                reducedTempTensorBegin += tilingData->innerACntAligned;
                smallBlockBegin += tilingData->smallBlockInputLenAligned;
            }
        }
        
    }
    
}

// 归约掉核内小块间的R
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::BigReduceA()
{
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmpReduce.Get<DTYPE>();
    for(int i=0; i<currentCoreTileALen; i++) {

        // 归约R轴，二叉树求和
        for(int d=1; d<currentCoreTileRLen; d*=2) {
            for(int j=0; j<currentCoreTileRLen-d; j+=d) {
                AscendC::LocalTensor<DTYPE> A = reducedTempTensor[
                    (i*currentCoreTileRLen+j) * tilingData->innerACntAligned
                ];
                AscendC::LocalTensor<DTYPE> B = reducedTempTensor[
                    (i*currentCoreTileRLen+j+d) * tilingData->innerACntAligned
                ];
                // A+=B
                AscendC::Add(A, A, B, tilingData->innerACnt);
            }
        }
    }
}

// 结果存放在reducedTempTensor中，长度为n_a * tilingData->innerACntAligned
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceBetweenCore()
{
    size_t blockIdx = GetBlockIdx();
    size_t smallBlockSize = tilingData->n_a * tilingData->innerACntAligned;
    size_t globalMemoryBegin = smallBlockSize*(blockIdx/2);

    // 长度为 n_a*I_a*ceil(K/2)
    AscendC::GlobalTensor<DTYPE> reduceInGlobalMemory = workGlobalMemory[globalMemoryBegin];
    AscendC::LocalTensor<DTYPE> reduceLocalMemory = calcTmpReduce.Get<DTYPE>();

    AscendC::SyncAll();
    if((blockIdx&1) == 0){
        AscendC::DataCopy(reduceInGlobalMemory, reduceLocalMemory, smallBlockSize);
    }

    bool finished = false;

    for(size_t i=1; i<=GetBlockNum(); i<<=1) {
        
        if(i>1) {
            // 搬入
            AscendC::SyncAll();
            if(blockIdx & i) {
                AscendC::DataCopy(
                    reduceLocalMemory,
                    reduceInGlobalMemory,
                    smallBlockSize
                );
            }
        }

        // 搬出
        AscendC::SyncAll();
        if((blockIdx & i)==1 && !finished) {
            AscendC::SetAtomicAdd<DTYPE>();
            AscendC::DataCopy(
                workGlobalMemory[smallBlockSize*((blockIdx-i)/2)],
                reduceLocalMemory,
                smallBlockSize);
            AscendC::DisableDmaAtomic();

            finished = true;
        }
    }

    AscendC::SyncAll();
    if(blockIdx==0) {
        // 搬入
        AscendC::DataCopy(
            reduceLocalMemory,
            reduceInGlobalMemory,
            smallBlockSize
        );
    }
}


template <typename T, typename DTYPE>
template <int METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::Process()
{
    if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_A) {
        for(int a=0; a<tilingData->aRounds; a++) {
            for(int r=0; r<tilingData->rRounds; r++) {
                CopyInA(a, r);
                ReduceInsideCore();
                ReduceBetweenCore();
                // CopyOut(/*参数列表*/);
            }
        }
    } else if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_B) {
        CopyInB(/*参数列表*/);
    }
}

} // namespace NsReduceMeanWithCount
#endif // REDUCE_MEAN_WITH_COUNT_H