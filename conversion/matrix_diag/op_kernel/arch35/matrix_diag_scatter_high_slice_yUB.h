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
 * \file matrix_diag_big_n.h
 * \brief impl of MatrixDiagAsc  n > 128B
 */

#ifndef OP_KERNEL_MATRIX_DIAG_SCATTER_SLICE_YUB
#define OP_KERNEL_MATRIX_DIAG_SCATTER_SLICE_YUB

#include "../inc/platform.h"
#include "matrix_diag_tiling_data_struct.h"

namespace MatrixDiagAsc
{
using namespace AscendC;

constexpr uint16_t VECTOR_LENGTH = platform::GetVRegSize();
constexpr uint16_t NUM_256 = 256;
constexpr uint16_t NUM_32 = 32;

template <typename T, typename U>
class MatrixDiagSliceYUb
{
public:
    __aicore__ inline MatrixDiagSliceYUb(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const MatrixDiagScatterLargeTilingData* tilingDataPtr, TPipe* pipe);
    __aicore__ inline void Process();
    __aicore__ inline void MatrixDiagCopyGM2Ub(int64_t xGMOffset, int64_t UbUnitElementLocal);
    __aicore__ inline void MatrixDiagComputeIdx(uint32_t UbUnitElementLocal, LocalTensor<U>& curIndexLocal);

    template <typename V>
    __aicore__ inline void GenScatterIndex(uint32_t UbUnitElementLocal, LocalTensor<U>& curIndexLocal);
    __aicore__ inline void MatrixDiagScatter(uint32_t UbUnitElementLocal, LocalTensor<U>& curIndexLocal);

    __aicore__ inline void MatrixDiagCopyOut(int64_t yGMOffset, uint32_t UbUnitElementLocal, int64_t dstStrideLocal);
    __aicore__ inline void MatrixDiagCopyOutZero(int64_t yGMOffset, int64_t ubUnitHigh, int64_t ubUnitWidth, int64_t dstStrideLocal);

private:
    TPipe* pipe_ = nullptr;
    const MatrixDiagScatterLargeTilingData* tdPtr_ = nullptr;

    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    TBuf<QuePosition::VECCALC> indexBuf_;
    TBuf<QuePosition::VECCALC> indexTailBuf_;

    GlobalTensor<T> inputGM_;
    GlobalTensor<T> outputGM_;

    int64_t blockIdx_ = 0;
    int64_t bufferCnt_ = 2;  // enable db

    int64_t actualCoreNum_ = 0;
    int64_t nSize_ = 0;
    int64_t curUbFactor_ = 0;
    int64_t curUbTailFactor_ = 0;
    int64_t curUbCount_ = 0;
    int64_t curUbTotalCount_ = 0;
    int64_t curBlockFactor_ = 0;
    int64_t curBlockTailFactor_ = 0;
    int64_t curBlockMainCount_ = 0;

    int64_t wholeBlockFactor_ = 0;
    int64_t blockStartIdx_ = 0;
    int64_t ubStartIdx_ = 0;

    LocalTensor<U> indexLocal_;
    LocalTensor<U> indexTailLocal_;
};

template <typename T, typename U>
__aicore__ inline void MatrixDiagSliceYUb<T, U>::Init(GM_ADDR x, GM_ADDR y, const MatrixDiagScatterLargeTilingData* tilingDataPtr, TPipe* pipe)
{

    blockIdx_ = GetBlockIdx();

    tdPtr_ = tilingDataPtr;
    pipe_ = pipe;

    actualCoreNum_ = tdPtr_->realCoreNum;
    nSize_ = tdPtr_->nSize;
    curUbFactor_ = tdPtr_->nUbFactor;
    curUbTailFactor_ = tdPtr_->nUbTailFactor;
    curUbCount_ = tdPtr_->nUbCount;
    curBlockFactor_ = tdPtr_->blockFactor;
    curBlockTailFactor_ = tdPtr_->blockTailFactor;
    curBlockMainCount_ = tdPtr_->blockMainCount;

    wholeBlockFactor_ = blockIdx_ * curBlockFactor_;
    curUbTotalCount_ = curUbCount_ * curUbCount_;

    if (curUbTailFactor_ == 0) {
        curUbTailFactor_ = curUbFactor_;
    }

    if (blockIdx_ > (curBlockMainCount_ - 1)) {
        wholeBlockFactor_ = curBlockFactor_ * curBlockMainCount_ + (blockIdx_ - curBlockMainCount_) * curBlockTailFactor_;
    }

    blockStartIdx_ = wholeBlockFactor_;
    ubStartIdx_ = wholeBlockFactor_ - curUbTotalCount_ * (wholeBlockFactor_ / curUbTotalCount_);// 在n*n中的idx，从0开始

    inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    pipe_->InitBuffer(inQue_, bufferCnt_, curUbFactor_ * sizeof(T));
    pipe_->InitBuffer(outQue_, bufferCnt_, curUbFactor_ * curUbFactor_ * sizeof(T));
    pipe_->InitBuffer(indexBuf_, VECTOR_LENGTH);
    pipe_->InitBuffer(indexTailBuf_, VECTOR_LENGTH);


    indexLocal_ = indexBuf_.Get<U>();
    indexTailLocal_ = indexTailBuf_.Get<U>();
}

template <typename T, typename U>
__aicore__ inline void MatrixDiagSliceYUb<T, U>::Process()
{
    if (blockIdx_ > (actualCoreNum_ - 1)) {
        return;
    }
    
    int64_t UbLoops = curBlockFactor_;

    if (blockIdx_ > (curBlockMainCount_ - 1)) {  // 是尾核
        UbLoops = curBlockTailFactor_;
    }

    MatrixDiagComputeIdx(curUbFactor_, indexLocal_);

    uint32_t ubUnitWidthAlign = (curUbTailFactor_ + (NUM_32/sizeof(T)) - 1) / (NUM_32/sizeof(T)) * (NUM_32/sizeof(T));
    MatrixDiagComputeIdx(ubUnitWidthAlign, indexTailLocal_);

    // AscendC::PipeBarrier<PIPE_V>();

    for (int64_t idx_blockFactor = 0; idx_blockFactor < UbLoops; ++idx_blockFactor) {
        int64_t ubIdx = (ubStartIdx_ + idx_blockFactor) - curUbTotalCount_ * ((ubStartIdx_ + idx_blockFactor) / curUbTotalCount_); // 对 curUbTotalCount_ 取模，是因为一个核可能处理的UB块数大于curUbTotalCount_
        int64_t ubRowIdx =  ubIdx / curUbCount_;
        int64_t ubColIdx =  ubIdx - curUbCount_ * (ubIdx / curUbCount_);
        int64_t batchIdx = blockStartIdx_ / curUbTotalCount_;

        blockStartIdx_ = blockStartIdx_ + 1;

        int64_t xGmOffset = batchIdx * nSize_ + ubColIdx * curUbFactor_;
        int64_t yGmOffset = batchIdx * nSize_ * nSize_ + ubRowIdx * nSize_ * curUbFactor_+ ubColIdx * curUbFactor_;

        if (ubColIdx == ubRowIdx) {
            MatrixDiagCopyGM2Ub(xGmOffset, curUbFactor_);

            if (ubColIdx == curUbCount_ - 1) {
                MatrixDiagScatter(ubUnitWidthAlign, indexTailLocal_);
                MatrixDiagCopyOut(yGmOffset, curUbTailFactor_, nSize_ - curUbTailFactor_);
            } else {
                MatrixDiagScatter(curUbFactor_, indexLocal_);
                MatrixDiagCopyOut(yGmOffset, curUbFactor_, nSize_ - curUbFactor_);
            }
        } else if ((ubColIdx < curUbCount_ - 1) && (ubRowIdx < curUbCount_ - 1)) {
            MatrixDiagCopyOutZero(yGmOffset, curUbFactor_, curUbFactor_, nSize_ - curUbFactor_);
        } else if ((ubColIdx == curUbCount_ - 1) && (ubRowIdx < curUbCount_ - 1)) {
            MatrixDiagCopyOutZero(yGmOffset, curUbFactor_, curUbTailFactor_, nSize_ - curUbTailFactor_);
        } else if ((ubRowIdx == curUbCount_ - 1) && (ubColIdx < curUbCount_ - 1)) {
            MatrixDiagCopyOutZero(yGmOffset, curUbTailFactor_, curUbFactor_, nSize_ - curUbFactor_);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void MatrixDiagSliceYUb<T, U>::MatrixDiagCopyGM2Ub(int64_t xGMOffset, int64_t UbUnitElementLocal)
{
    LocalTensor<T> UbFactorLocal = inQue_.AllocTensor<T>();

    DataCopyExtParams copyInParams;
    copyInParams.blockCount = 1;
    copyInParams.blockLen = UbUnitElementLocal * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    DataCopyPadExtParams<T> copyInPadParams {false, 0, 0, 0};
    DataCopyPad(UbFactorLocal, inputGM_[xGMOffset], copyInParams, copyInPadParams);

    inQue_.EnQue<T>(UbFactorLocal);
}

template <typename T, typename U>
__aicore__ inline void MatrixDiagSliceYUb<T, U>::MatrixDiagScatter(uint32_t UbUnitElementLocal, LocalTensor<U>& curIndexLocal)
{
    // yUb dup 0
    LocalTensor<T> yUbFactorLocal = outQue_.AllocTensor<T>();
    Duplicate(yUbFactorLocal, static_cast<T>(0), UbUnitElementLocal * UbUnitElementLocal);
    auto yUbAddr = (__ubuf__ T *)yUbFactorLocal.GetPhyAddr();

    AscendC::PipeBarrier<PIPE_V>();
    
    // index
    auto indexAddr = (__ubuf__ U *)curIndexLocal.GetPhyAddr();

    // xUb
    LocalTensor<T> UbFactorLocal = inQue_.DeQue<T>();
    auto xUbAddr = (__ubuf__ T *)UbFactorLocal.GetPhyAddr();

    uint16_t vfLen = VECTOR_LENGTH / sizeof(U);

    if constexpr (sizeof(T) == 1) {
        uint32_t xUbMain = UbUnitElementLocal > vfLen ? vfLen : UbUnitElementLocal;
        uint32_t xUbTail = UbUnitElementLocal > vfLen ? (UbUnitElementLocal - vfLen) : 0;

        uint16_t mStride = xUbMain * (UbUnitElementLocal + 1);
        __VEC_SCOPE__
        {
            MicroAPI::MaskReg p0 = AscendC::MicroAPI::UpdateMask<U>(xUbMain);
            MicroAPI::MaskReg p1 = AscendC::MicroAPI::UpdateMask<U>(xUbTail);
            MicroAPI::RegTensor<U> vd1;
            MicroAPI::RegTensor<U> indexReg;
            MicroAPI::RegTensor<T> xReg;
            MicroAPI::RegTensor<T> xReg0;
            MicroAPI::RegTensor<T> xReg1;

            MicroAPI::DataCopy(indexReg, indexAddr);
            MicroAPI::DataCopy(xReg, xUbAddr);
            MicroAPI::Interleave(xReg0, xReg1, xReg, xReg);
            MicroAPI::DataCopyScatter(yUbAddr, xReg0, indexReg, p0);
            MicroAPI::Adds(vd1, indexReg, mStride, p1);
            MicroAPI::DataCopyScatter(yUbAddr, xReg1, vd1, p1);
        }
        
    } else {

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg p0 = AscendC::MicroAPI::UpdateMask<U>(UbUnitElementLocal);
            MicroAPI::RegTensor<U> indexReg;
            MicroAPI::RegTensor<T> xReg;

            MicroAPI::DataCopy(indexReg, indexAddr);
            MicroAPI::DataCopy(xReg, xUbAddr);
            MicroAPI::DataCopyScatter(yUbAddr, xReg, indexReg, p0);
        }
    }

    outQue_.EnQue<T>(yUbFactorLocal);
    inQue_.FreeTensor(UbFactorLocal);
}

template <typename T, typename U>
__aicore__ inline void MatrixDiagSliceYUb<T, U>::MatrixDiagCopyOut(int64_t yGmOffset, uint32_t UbUnitElementLocal, int64_t dstStrideLocal)
{
    LocalTensor<T> yUbFactorLocal = outQue_.DeQue<T>();

    DataCopyExtParams copyInParams;
    copyInParams.blockCount = UbUnitElementLocal;
    copyInParams.blockLen = UbUnitElementLocal * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = dstStrideLocal * sizeof(T);
    DataCopyPad(outputGM_[yGmOffset], yUbFactorLocal, copyInParams);

    outQue_.FreeTensor(yUbFactorLocal);
}

template <typename T, typename U>
__aicore__ inline void MatrixDiagSliceYUb<T, U>::MatrixDiagCopyOutZero(int64_t yGmOffset, int64_t ubUnitHigh, int64_t ubUnitWidth, int64_t dstStrideLocal)
{

    // yUb dup 0
    LocalTensor<T> yUbFactorLocal = outQue_.AllocTensor<T>();
    int32_t ubUnitWidthAlign = (ubUnitWidth + (NUM_32/sizeof(T)) - 1) / (NUM_32/sizeof(T)) * (NUM_32/sizeof(T));
    Duplicate(yUbFactorLocal, static_cast<T>(0), ubUnitHigh * ubUnitWidthAlign);

    outQue_.EnQue<T>(yUbFactorLocal);
    LocalTensor<T> yUbFactorLocal1 = outQue_.DeQue<T>();

    DataCopyExtParams copyInParams;
    copyInParams.blockCount = ubUnitHigh;
    copyInParams.blockLen = ubUnitWidth * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = dstStrideLocal * sizeof(T);
    DataCopyPad(outputGM_[yGmOffset], yUbFactorLocal1, copyInParams);

    // outQue_.FreeTensor(yUbFactorLocal);
    outQue_.FreeTensor(yUbFactorLocal1);
}

template <typename T, typename U>
__aicore__ inline void MatrixDiagSliceYUb<T, U>::MatrixDiagComputeIdx(uint32_t UbUnitElementLocal, LocalTensor<U>& curIndexLocal)
{

    // 计算index
    if constexpr (IsSameType<U, uint32_t>::value) {
        GenScatterIndex<int32_t>(UbUnitElementLocal, curIndexLocal);
    } else if constexpr (IsSameType<U, uint16_t>::value) {
        GenScatterIndex<int16_t>(UbUnitElementLocal, curIndexLocal);
    } else if constexpr (IsSameType<U, uint64_t>::value) {
        GenScatterIndex<int64_t>(UbUnitElementLocal, curIndexLocal);
    }
}

template <typename T, typename U>
template <typename V>
__aicore__ inline void MatrixDiagSliceYUb<T, U>::GenScatterIndex(uint32_t UbUnitElementLocal, LocalTensor<U>& curIndexLocal)
{
    auto dstAddr = (__ubuf__ U *)curIndexLocal.GetPhyAddr();
    uint16_t vfLen = VECTOR_LENGTH / sizeof(U);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<U> indexReg;
        MicroAPI::RegTensor<V> tmp;
        MicroAPI::RegTensor<U> v0;
        MicroAPI::RegTensor<U> vd1;
        MicroAPI::RegTensor<U> vd2;
        MicroAPI::RegTensor<U> vd3;
        MicroAPI::RegTensor<U> vd4;
        MicroAPI::RegTensor<U> vd5;
        MicroAPI::RegTensor<U> vd6;
        uint32_t num = vfLen;
        MicroAPI::MaskReg p0 = AscendC::MicroAPI::UpdateMask<U>(num);
        MicroAPI::Arange(tmp, 0);
        indexReg = (MicroAPI::RegTensor<U> &)tmp;
        MicroAPI::Duplicate(v0, static_cast<U>(UbUnitElementLocal), p0);
        MicroAPI::Div(vd1, indexReg, v0, p0);
        MicroAPI::Muls(vd2, vd1, UbUnitElementLocal * UbUnitElementLocal, p0);
        MicroAPI::Mul(vd3, vd1, v0, p0);
        MicroAPI::Sub(vd4, indexReg, vd3, p0);
        MicroAPI::Muls(vd5, vd4, UbUnitElementLocal + 1, p0);
        MicroAPI::Add(vd6, vd2, vd5, p0);
        MicroAPI::DataCopy(dstAddr, vd6, p0);
    }
}
}
#endif // OP_KERNEL_MATRIX_DIAG_SCATTER_SLICE_YUB