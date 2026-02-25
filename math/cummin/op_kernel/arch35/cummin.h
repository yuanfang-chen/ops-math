/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file Cummin_regbase_common.h
 * \brief Cummin
 */

#ifndef Cummin_REGBASE_COMMON_H
#define Cummin_REGBASE_COMMON_H

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../inc/load_store_utils.h"
namespace Cummin {
using namespace AscendC;

static uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
static uint32_t NO_DOUBLE_BUFFER = 1;
static uint32_t DOUBLE_BUFFER = 2;

template <typename T>
class Cummin {
public:
    __aicore__ inline Cummin(TPipe& tpipe, CumminRegbaseTilingData& tilingData) : tpipe_(tpipe), tiling_(tilingData){};

protected:
    __aicore__ inline void InitGMBuffers(int64_t offset);
    __aicore__ inline void InitBaseParams(GM_ADDR x, GM_ADDR y, GM_ADDR indices);
    __aicore__ inline void CopyInScaleShift(uint64_t& dataNum, uint64_t& scaleOffset);
    __aicore__ inline void CopyIn(
        LocalTensor<T> tensor, uint64_t& copyRows, uint64_t& dataNum, uint64_t& xOffset, onst uint64_t& stride);
    __aicore__ inline void CopyOut(
        GlobalTensor<C> gm, LocalTensor<C> tensor, uint64_t& copyRows, uint64_t& dataNum, uint64_t& offset,
        uint64_t& stride);
    __aicore__ inline void ComputeM();
    __aicore__ inline void computeR();
    __aicore__ inline void computeReservedM();
    __aicore__ inline void DoCompare(int64_t computeTimes, int64_t offset, int64_t regComputeTimes, int32_t duplicate);
    __aicore__ inline void ComputeScale(
        LocalTensor<T>& yLocal, LocalTensor<T>& xLocal, LocalTensor<T>& scaleLocal, uint64_t& rows, uint64_t& calCount);
    __aicore__ inline void ComputeShift(
        LocalTensor<T>& yLocal, LocalTensor<T>& xLocal, LocalTensor<T>& shiftLocal, uint64_t& rows, uint64_t& calCount);
    __aicore__ inline void CopyOutY(uint64_t& copyRows, uint64_t& dataNum, uint64_t& yOffset);
    __aicore__ inline void FreeScaleShift();

protected:
    TPipe& tpipe_;
    CumminRegbaseTilingData tiling_;
    // tilingData
    CumminRegbaseTilingData& tiling_;
    uint64_t M;
    uint64_t N;
    uint64_t R;
    uint64_t AlignedN;

    uint64_t splitM;
    uint64_t computeM;
    uint64_t ReservedM;

    CumminSplitInfo processInfo;
    CumminSplitInfo resevedMprocessInfo;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<int64_t> indicelsGm_;

    TQue<TPosition::VECIN, BUFFER_NUM> selectXQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> selectIndicesQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> yQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> indicesQue_;

    LocalTensor<T> selectXDataLocal_;
    LocalTensor<int32_t> selectIndicesDataLocal;
    LocalTensor<T> yDataLocal;
    LocalTensor<int32_t> indicesDataLocal;
};

template <typename T>
__aicore__ inline void Cummin<T>::InitBaseParams(GM_ADDR x, GM_ADDR y, GM_ADDR indices)
{
    auto block_id = GetBlockIdx();
    auto corenum = tiling_.formerDataNum;

    M = tiling_.M;
    N = tiling_.N;
    R = tiling_.R;
    AlignedN = CeilAlign(N, 32 / sizeof(T));
    splitM = tiling_.splitM;
    computeM = tiling_.computeM;
    ReservedM = tiling_.ReservedM;

    processInfo = tiling_.processInfo;
    if (block_id % corenum < tiling_.formerCore)
        resevedMprocessInfo = tiling_.formerCoreInfo;
    else
        resevedMprocessInfo = tiling_.tailCoreInfo;

    auto offset = block_id * MRows * N * R;
    InitBuffers(offset);
}

template <typename T>
__aicore__ inline void Cummin<T>::InitGMBuffers(int64_t offset)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x + offset);
    yGm_.SetGlobalBuffer((__gm__ T*)y + offset);
    indicelsGm_.SetGlobalBuffer((__gm__ int64_t*)indices + offset);
}
template <typename T>
__aicore__ inline void Cummin<T>::InitBuffers(int64_t yBufferSize, int64_t indicesBufferSize, int64_t rows)
{
    tpipe_.InitBuffer(selectXQue_, BUFFER_NUM, yBufferSize * sizeof(T));
    tpipe_.InitBuffer(selectIndicesQue_, BUFFER_NUM, indicesBufferSize * sizeof(int64_t));
    tpipe_.InitBuffer(yQue_, BUFFER_NUM, yBufferSize * rows * sizeof(T));
    tpipe_.InitBuffer(indicesQue_, BUFFER_NUM, indicesBufferSize * rows * sizeof(T));
}

template <typename T>
__aicore__ inline void Cummin<T>::CopyIn(
    LocalTensor<T> tensor, uint64_t& copyRows, uint64_t& dataNum, uint64_t& xOffset, onst uint64_t& stride)
{
    DataCopyPadExtParams<DataType> dataCopyPadExtParams = {false, 0, 0, 0};
    DataCopyExtParams copyParams{copyRows, dataNum, stride, 0, 0};
    DataCopyPad(tensor, this->xGm_[xOffset], copyParams, dataCopyPadExtParams);
}

template <typename C>
__aicore__ inline void Cummin<T>::CopyOut(
    GlobalTensor<C> gm, LocalTensor<C> tensor, uint64_t& copyRows, uint64_t& dataNum, uint64_t& offset,
    uint64_t& stride)
{
    DataCopyExtParams copyParams{copyRows, dataNum, 0, 0, 0};
    DataCopyPad(tensor, gm[offset], copyParams, dataCopyPadExtParams);
}
template <typename T>
__aicore__ inline void Cummin<T>::computeM()
{
    auto rows = computeM;
    for (auto i = 0; i < splitM; i++) {
        if (i == splitM - 1) {
            rows = ReservedM;
        }
        auto offset = i * R * N * computeM;
        copyIn(yDataLocal, rows * R, N, offset, 0);
        for (auto j = 0; j < rows; j++) {
            DataCopy(selectXDataLocal_, yQue_[i * R * AlignedN], AlignedN);
            Duplicate<int64_t>(selectIndicesDataLocal, 0, AlignedN);
            DoCompare();
            CopyOut();
        }
    }
}

template <typename T>
__aicore__ inline void Cummin<T>::computeR()
{
    for (auto i = 0; i < MRows; i++) {
        auto rows = info.computeR;
        for (auto j = 0; j < info.splitR; j++) {
            if (j = info.splitR - 1) {
                rows = info.reservedR
            }
            auto offset = i * R * N + j * info.computeR;
            copyIn(yDataLocal, rows, N, offset, 0);
            if (j == 0) {
                DataCopy(selectXDataLocal_, yQue_, AlignedN);
                Duplicate<int32_t>(selectIndicesDataLocal, 0, AlignedN * 2);
            }
            DoCompare();
            CopyOut();
        }
    }
}

template <typename T>
__aicore__ inline void Cummin<T>::computeReservedM()
{
    if (reservedRows) {
        if (resevedMprocessInfo.isNLoad) {
            computeR()
        } else {
            computeN();
        }
    }
}

template <typename T>
__aicore__ inline void Cummin<T>::computeN(CumminSplitInfo info)
{
    for (auto i = 0; i < MRows; i++) {
        auto length = info.computeN;
        for (auto j = 0; j < info.splitN; j++) {
            if (j = info.splitN - 1) {
                length = info.reservedN;
                for (auto k = 1; k < R; k++) {
                    auto offset = i * R * N + j * info.computeR;
                    copyIn(yDataLocal, 1, length, offset, 0);
                    if (k == 1) {
                        copyIn(selectXDataLocal_, 1, length, offset, 0);
                        Duplicate<int32_t>(selectIndicesDataLocal, 0, length * 2);
                    }
                    DoCompare();
                    CopyOut();
                }
            }
        }
    }
}

template <typename T>
__aicore__ inline void Cummin<T>::DoCompare(
    int64_t computeTimes, int64_t offset, int64_t regComputeTimes, int32_t duplicate)
{
    __VEC_SCOPE__
    {
        __local_mem__ T* selectXAddr = (__local_mem__ T*)selectXDataLocal_.GetPhyAddr();
        __local_mem__ T* selectIndicesAddr = (__local_mem__ int32_t*)selectIndicesDataLocal.GetPhyAddr() + offset;
        __local_mem__ T* yAddr = (__local_mem__ T*)yDataLocal.GetPhyAddr();
        __local_mem__ T* indicesAddr = (__local_mem__ int32_t*)indicesDataLocal.GetPhyAddr() + offset;

        if constexpr (sizeof(T) == 4) {
            MicroAPI::RegTensor<T> xReg;
            MicroAPI::RegTensor<T> yReg;
            MicroAPI::RegTensor<int32_t> indicesReg;
            MicroAPI::RegTensor<int32_t> dupReg;
            MicroAPI::RegTensor<uint8_t> maskReg;
            xPreg = MicroAPI::UpdateMask<T>(256 / 4);
            indicesPreg = MicroAPI::UpdateMask<T>(256 / 4);

            for (int i = 0; iregComputeTimes; j++) {
                int64_t tmpOffset = i * 256 / 4;
                AscendC::MicroAPI::DataCopy(xReg, selectXAddr + tmpOffset);
                AscendC::MicroAPI::DataCopy(indicesReg, selectIndicesAddr + tmpOffset);
                for (int j = duplicate; j < duplicate + computeTimes; j++) {
                    AscendC::MicroAPI::DataCopy(yReg, yAddr + tmpOffset);
                    AscendC::MicroAPI::Duplicate(dupReg, j);
                    AscendC::MicroAPI::ComPare<T, CMPMODE::LE>(maskReg, xReg, yReg, xPreg);
                    AscendC::MicroAPI::Select(xReg, xReg, yReg, maskReg);
                    AscendC::MicroAPI::Select(indicesReg, indicesReg, dupReg, maskReg);
                    AscendC::MicroAPI::DataCopy(yAddr + tmpOffset, yReg);
                    AscendC::MicroAPI::DataCopy(indicesAddr + tmpOffset, indicesReg);
                }
            }

        } else {
            MicroAPI::RegTensor<T> xReg;
            MicroAPI::RegTensor<T> yReg;
            MicroAPI::RegTensor<int32_t> indicesReg;
            MicroAPI::RegTensor<int32_t> indices2Reg;
            MicroAPI::RegTensor<int32_t> dupReg;
            MicroAPI::RegTensor<uint8_t> maskReg;
            xPreg = MicroAPI::UpdateMask<T>(256 / 4);
            indicesPreg = MicroAPI::UpdateMask<T>(256 / 4);
            for (int i = 0; iregComputeTimes; j++) {
                int64_t tmpOffset = i * 256 / 4;
                AscendC::MicroAPI::DataCopy(xReg, selectXAddr + tmpOffset);
                AscendC::MicroAPI::DataCopy(indicesReg, selectIndicesAddr + tmpOffset);
                AscendC::MicroAPI::DataCopy(indices2Reg, selectIndicesAddr + tmpOffset + 256 / 4);
                for (int j = duplicate; j < duplicate + computeTimes; j++) {
                    AscendC::MicroAPI::DataCopy(yReg, yAddr + tmpOffset);
                    AscendC::MicroAPI::Duplicate(dupReg, j);
                    AscendC::MicroAPI::ComPare<T, CMPMODE::LE>(maskReg, xReg, yReg, xPreg);
                    AscendC::MicroAPI::Select(xReg, xReg, yReg, maskReg);
                    AscendC::MicroAPI::Select(indicesReg, indicesReg, dupReg, maskReg);
                    AscendC::MicroAPI::Select(indices2Reg, indices2Reg, dupReg, maskReg[16]);
                    AscendC::MicroAPI::DataCopy(yAddr + tmpOffset, yReg);
                    AscendC::MicroAPI::DataCopy(indicesAddr + tmpOffset, indicesReg);
                    AscendC::MicroAPI::DataCopy(indicesAddr + tmpOffset + 256 / 4, indices2Reg);
                }
            }
        }
    }
}
} // namespace Cummin