/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it's and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _BATCH_TO_SPACE_N_D_SMALL_C_H_
#define _BATCH_TO_SPACE_N_D_SMALL_C_H_

#include <set>
#include <unordered_map>
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "batch_to_space_nd_tiling_data.h"

namespace B2SND {
using namespace AscendC;
using namespace Ops::Base;

template <typename T>
class BatchToSpaceSmallC {
private:
    constexpr static uint32_t BUFFER_NUM = 2;
    constexpr static uint32_t UB_BLOCK = Ops::Base::GetUbBlockSize();
    constexpr static uint32_t BLK_ELEMS = UB_BLOCK / sizeof(T);
    constexpr static uint32_t VL_SIZE = Ops::Base::GetVRegSize();
    constexpr static uint32_t VL_ELEMS = VL_SIZE / sizeof(T);
    constexpr static uint8_t MAX_DIMS_NUM = 8;
    constexpr static uint8_t MAX_CROP_NUM = 3;
    constexpr static uint8_t MAX_CROP_DIM_NUM = 2;
    constexpr static uint8_t N_C_NUM = 2;
    constexpr static uint8_t COPYPARAM_IDX = 0;
    constexpr static uint8_t LOOP1PARAM_IDX = 1;
    constexpr static uint8_t LOOP2PARAM_IDX = 2;
    constexpr static uint8_t OUTLOOP1_IDX = 3;
    constexpr static uint8_t OUTLOOP2_IDX = 4;
    constexpr static uint8_t LEFT_CROP = 0;
    constexpr static uint8_t RIGHT_CROP = 1;
    constexpr static uint8_t OFFSET_UPATE_STRIDE = 2;
    constexpr static int8_t CROP_START_INDEX = 4;
    constexpr static uint8_t TMP_SIZE_REG = 0;
    constexpr static uint8_t TMP_BS_REG = 1;
    constexpr static int8_t BS_PIXEL_MAP[4][3] = {{-1, -1, -1}, {2, -1, -1}, {3, 4, -1}, {4, 5, 6}};
    const std::set<int8_t> OFFSET_INDEXS = {0, 2, 4};
    const B2SNDSmallCTilingData* tilingData_ = nullptr;
    GlobalTensor<T> inputGM_;
    GlobalTensor<T> outputGM_;
    int64_t blockIdx_;
    uint64_t oriInShape_[MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t outShape_[MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t croppedInShape_[MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t tiledInShape_[MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t tiledOutShape_[MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t crop_[MAX_CROP_NUM][MAX_CROP_DIM_NUM] = {{0, 0}, {0, 0}, {0, 0}};
    uint64_t cropOffset_[MAX_CROP_NUM][MAX_CROP_DIM_NUM] = {{0, 0}, {0, 0}, {0, 0}};
    uint64_t copyMode_[MAX_CROP_NUM] = {false, false, false};
    uint8_t inUbAxis_{0};
    uint8_t outUbAxis_{0};
    uint32_t inUbFactor_{0};
    uint32_t outUbFactor_{0};
    uint32_t ubTotalCount_{0};
    uint32_t ubPerCount_{0};
    uint8_t outIndexs_{0};
    int8_t indexMap_[MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t outdexMap_[MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t copyInAxis{0};
    uint64_t inIndex_[MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t cropIndex_[MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t srcStride_[MAX_DIMS_NUM] = {1, 1, 1, 1, 1, 1, 1, 1};
    uint64_t outStride_[MAX_DIMS_NUM] = {1, 1, 1, 1, 1, 1, 1, 1};
    uint64_t ubInStride_[MAX_DIMS_NUM] = {1, 1, 1, 1, 1, 1, 1, 1};
    uint64_t ubOutStride_[MAX_DIMS_NUM] = {1, 1, 1, 1, 1, 1, 1, 1};
    uint8_t blockDimNum_{0};
    uint8_t shapeDimNum_{0};
    uint32_t ubTileSize_{0};
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> inQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue_;
    DataCopyPadExtParams<T> padParams_{false, 0, 0, 0};
    using RangeType_ = std::conditional_t<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>;
    using IdxType_ = std::conditional_t<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>;
    using CastType_ =
        std::conditional_t<sizeof(T) == 1, std::conditional_t<std::is_same_v<T, uint8_t>, uint16_t, int16_t>, T>;
    uint32_t vlSize_ = static_cast<uint32_t>(Ops::Base::GetVRegSize() / sizeof(CastType_));

public:
    __aicore__ inline BatchToSpaceSmallC()
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const B2SNDSmallCTilingData* tilingData, TPipe* pipe)
    {
        pipe_ = pipe;
        tilingData_ = tilingData;
        ubTileSize_ = tilingData->ubTileSize;
        pipe_->InitBuffer(inQueue_, BUFFER_NUM, ubTileSize_);
        pipe_->InitBuffer(outQueue_, BUFFER_NUM, ubTileSize_);
        blockIdx_ = GetBlockIdx();
        inputGM_.SetGlobalBuffer((__gm__ T*)x);
        outputGM_.SetGlobalBuffer((__gm__ T*)y);
        for (int8_t i = 0; i < MAX_DIMS_NUM; ++i) {
            oriInShape_[i] = tilingData->oriInShape[i];
            croppedInShape_[i] = tilingData->croppedInShape[i];
        }
        shapeDimNum_ = MAX_CROP_DIM_NUM * blockDimNum_ + N_C_NUM;
        CalIndexMap();
        for (int8_t i = 0; i < MAX_CROP_NUM; ++i) {
            for (int8_t j = 0; j < MAX_CROP_DIM_NUM; ++j) {
                crop_[i][j] = tilingData->crops[i][j];
            }
        }
        inUbAxis_ = tilingData->inUbAxis;
        outUbAxis_ = tilingData->outUbAxis;
        inUbFactor_ = tilingData->inUbFactor;
        outUbFactor_ = tilingData->outUbFactor;
        ubTotalCount_ = tilingData->ubTotalCount;
        ubPerCount_ = tilingData->ubPerCount;
        blockDimNum_ = tilingData->blockDimNum;
        uint64_t srcShapeSize = 1UL;
        uint64_t outShapeSize = 1UL;
        for (int8_t i = MAX_DIMS_NUM - 1; i >= 0; --i) {
            int8_t outI = indexMap_[i];
            outShape_[i] = oriInShape_[outI];
            srcStride_[i] = srcShapeSize;
            srcShapeSize *= oriInShape_[i];
            outStride_[i] = outShapeSize;
            outShapeSize *= outShape_[i];
            if (outI > blockDimNum_ && outI <= MAX_CROP_DIM_NUM * blockDimNum_) {
                outShapeSize = outShapeSize - (crop_[outI - blockDimNum_ - 1][0]
                 + crop_[outI - blockDimNum_ - 1][1]) * outStride_[i + 1];
                outStride_[i] = (outStride_[i] > outShapeSize) ? outShapeSize : outStride_[i]; 
            }
        }
        GetOuterAxes(inUbAxis_, outUbAxis_, outIndexs_);
        CalcCropIndex(blockDimNum_, oriInShape_, crop_, cropIndex_);
    }

    __aicore__ inline void Process()
    {
        uint64_t startIdx = blockIdx_ * tilingData_->ubPerCount;
        if (startIdx >= tilingData_->ubTotalCount) {
            return;
        }

        uint64_t endIdx = (blockIdx_ + 1UL) * tilingData_->ubPerCount;
        endIdx = (endIdx < tilingData_->ubTotalCount ? endIdx : tilingData_->ubTotalCount);

        for (uint64_t idx = startIdx; idx < endIdx; idx++) {
            uint64_t curIdx = idx;
            uint64_t gmStart{0};
            for (uint8_t i = 0; i < MAX_CROP_NUM; ++i) {
                for (uint8_t j = 0; j < MAX_CROP_DIM_NUM; ++j) {
                    cropOffset_[i][j] = 0;
                }
            }
            for (int8_t i = shapeDimNum_ - 1; i >= 0; --i) {
                tiledInShape_[i] = CalUbFactor(i);
                if ((outIndexs_ & (1 << i)) != 0) {
                    inIndex_[i] = curIdx % croppedInShape_[i] * tiledInShape_[i];
                    curIdx /= croppedInShape_[i];
                }
                gmStart += (inIndex_[i] + cropIndex_[i]) * srcStride_[i];
            }
            //计算预截取后还需要crop多少
            for (uint8_t i = 0; i < MAX_CROP_NUM; ++i) {
                copyMode_[i] = false;
            }
            for (int8_t i = 0; i < blockDimNum_; ++i) {
                int8_t index1 = i + 1 + blockDimNum_;
                if (croppedInShape_[index1] == 1){
                    continue;
                }
                uint64_t crop_i0 = crop_[i][0] / croppedInShape_[i];
                uint64_t crop_i1 = crop_[i][1] / croppedInShape_[i];
                if (inIndex_[index1] == 0){
                    cropOffset_[i][0] = inIndex_[i] > crop_i0 ? 0 : (inIndex_[i] +
                     tiledInShape_[i] < crop_i0 ? tiledInShape_[i] : crop_i0 - inIndex_[i]);
                }
                if (inIndex_[index1] + tiledInShape_[index1] >= croppedInShape_[index1]){
                    cropOffset_[i][1] = inIndex_[i] + tiledInShape_[i] < croppedInShape_[i] - crop_i1 ? 0 :
                    (inIndex_[i] < croppedInShape_[i] - crop_i1 ? inIndex_[i] + tiledInShape_[i]
                     + crop_i1 - croppedInShape_[i] : tiledInShape_[i]); 
                }
                if (i + blockDimNum_ + 1 == inUbAxis_ || i + blockDimNum_ + 1 == outUbAxis_) {
                    if ((cropOffset_[i][0] > 0 || cropOffset_[i][1]) > 0 &&
                     tiledInShape_[i + blockDimNum_ + 1] > 1){
                        copyMode_[i] = true;
                    }
                }
            }
            CalUbStride();
            LocalTensor<T> srcLocal = inQueue_.AllocTensor<T>();
            LocalTensor<T> src = srcLocal[(idx & 1) * tilingData_->ubTileSize / sizeof(T)];
            LocalTensor<T> dstLocal = outQueue_.AllocTensor<T>();
            LocalTensor<T> dst = dstLocal[(idx & 1) * tilingData_->ubTileSize / sizeof(T)];

            CopyIn(src, gmStart, idx);
            Compute(idx);
            CopyOut(dst, idx);
        }
    }

    __aicore__ inline void CopyIn(const LocalTensor<T>& src, uint64_t gmStart, uint64_t idx)
    {
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = 1;
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        LoopModeParams loopParams = {1, 1, 0, 0, 0, 0};
        uint64_t outerLoop1 = 1;
        uint64_t outerLoop2 = 1;
        uint64_t outSrcStride1 = 0;
        uint64_t outSrcStride2 = 0;
        uint64_t outDstStride1 = 0;
        uint64_t outDstStride2 = 0;
        uint64_t tempFactor = 1;
        int8_t tempIndex = 0;
        for (int8_t i = MAX_CROP_DIM_NUM * blockDimNum_ + N_C_NUM - 1; i >= 0; i--) {
            tempFactor = tempFactor * tiledInShape_[i];
            if ((copyInAxis & (1 << i)) != 0 || i == 0){
                if (tempIndex == COPYPARAM_IDX){
                    copyInParams.blockLen = tempFactor * sizeof(T);
                    copyInParams.dstStride = (i == 0) ? 0 : (ubInStride_[i - 1] - tempFactor) / BLK_ELEMS;
                } else if (tempIndex == LOOP1PARAM_IDX){
                    copyInParams.blockCount = tempFactor;
                    loopParams.loop1SrcStride = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                    loopParams.loop1DstStride = (i == 0) ? 0 : ubInStride_[i - 1] * sizeof(T);
                } else if (tempIndex == LOOP2PARAM_IDX){
                    loopParams.loop1Size = tempFactor;
                    loopParams.loop2SrcStride = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                    loopParams.loop2DstStride = (i == 0) ? 0 : ubInStride_[i - 1] * sizeof(T);
                } else if (tempIndex == OUTLOOP1_IDX){
                    loopParams.loop2Size = tempFactor;
                    outSrcStride1 = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                    outDstStride1 = (i == 0) ? 0 : ubInStride_[i - 1] * sizeof(T);
                } else if (tempIndex == OUTLOOP2_IDX){
                    outerLoop1 = tempFactor;
                    outSrcStride2 = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                    outDstStride2 = (i == 0) ? 0 : ubInStride_[i - 1] * sizeof(T);
                } else {
                    outerLoop2 = tempFactor;
                }
                tempIndex = tempIndex + 1;
                tempFactor = 1;
            }
        }
        for (uint64_t a = 0; a < outerLoop2; a++){
            for (uint64_t b = 0; b < outerLoop1; b++){
                SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
                DataCopyPad<T, PaddingMode::Compact>(src[a * outDstStride2 + b * outDstStride1],
                 inputGM_[gmStart + a * outSrcStride2 + b * outSrcStride1], copyInParams, padParams_);
                ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
            }
        }
    }

    __aicore__ inline void Compute(uint64_t idx)
    {
        LocalTensor<T> input = inQueue_.DeQue<T>();
        LocalTensor<T> output = outQueue_.AllocTensor<T>();
        __ubuf__ T* inputAddr = (__ubuf__ T*)input.GetPhyAddr();
        __ubuf__ T* outputAddr = (__ubuf__ T*)output.GetPhyAddr();
        __ubuf__ T* outputAddrTmp = outputAddr;

        uint32_t tiledProcessSize = CalTiledSize();
        uint32_t vlSize = vlSize_;
        uint16_t loopNum = (tiledProcessSize + vlSize_ - 1) / vlSize_;
        uint16_t blockDimNum = blockDimNum_;
        uint16_t shapeDimNum = shapeDimNum_;
        uint8_t inUbAxis = inUbAxis_;
        uint8_t outUbAxis = outUbAxis_;
        uint16_t hasBsAxis[blockDimNum_] = {0, 0, 0};
        uint16_t noBsAxis[blockDimNum_] = {1, 1, 1};
        uint8_t outdexMap[shapeDimNum_];
        uint64_t offsets[blockDimNum_];
        uint64_t outStrides[shapeDimNum_];
        uint64_t tiledOutShape[shapeDimNum_];
        uint64_t tiledInStride[shapeDimNum_];
        for (uint8_t i = 0; i < blockDimNum_; ++i) {
            offsets[i] = cropOffset_[i][0] % tiledOutShape_[MAX_CROP_DIM_NUM * i + N_C_NUM];
        }
        uint64_t tiledInShapeSize = 1UL;
        for (int8_t i = shapeDimNum - 1; i >= 0 ; --i) {
            outStrides[i] = ubOutStride_[i];
            tiledOutShape[i] = tiledOutShape_[i];
            tiledInStride[i] = tiledInShapeSize;
            tiledInShapeSize *= tiledInShape_[i];
            outdexMap[i] = outdexMap_[i];
        }
        for (uint8_t i = OFFSET_UPATE_STRIDE; i < shapeDimNum; i += OFFSET_UPATE_STRIDE) {
            if (outdexMap[i] == inUbAxis || outdexMap[i] == outUbAxis) {
                hasBsAxis[i] = 1;
                noBsAxis[i] = 0;
            } else {
                hasBsAxis[i] = 0;
                noBsAxis[i] = 1;
            }
        }

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<RangeType_> tmpIdxReg;
            MicroAPI::RegTensor<IdxType_> idxReg;
            // MicroAPI::RegTensor<IdxType_> offsetReg[blockDimNum];
            // MicroAPI::RegTensor<IdxType_> outIdxReg[shapeDimNum];
            // MicroAPI::RegTensor<IdxType_> outStrideReg[shapeDimNum];
            MicroAPI::RegTensor<IdxType_> offsetReg[2];
            MicroAPI::RegTensor<IdxType_> outIdxReg[6];
            MicroAPI::RegTensor<IdxType_> outStrideReg[6];
            MicroAPI::RegTensor<IdxType_> outAddrReg;
            MicroAPI::RegTensor<IdxType_> tmpCalReg;
            MicroAPI::RegTensor<T> dstReg;
            MicroAPI::RegTensor<T> dstRegT;
            MicroAPI::UnalignReg uReg;
            MicroAPI::MaskReg mask;
            MicroAPI::MaskReg offsetMask;
            for (uint16_t i = 0; i < blockDimNum; ++i) {
                MicroAPI::Duplicate(offsetReg[i], offsets[i]);
            }
            for (uint16_t i = 0; i < shapeDimNum; ++i) {
                MicroAPI::Duplicate(outStrideReg[i], outStrides[i]);
            }

            for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                MicroAPI::Arange(tmpIdxReg, loopIdx * vlSize);
                idxReg = (MicroAPI::RegTensor<IdxType_>&)tmpIdxReg;
                mask = MicroAPI::UpdateMask<IdxType_>(tiledProcessSize);
                for (uint16_t i = 0; i < shapeDimNum; ++i) {
                    outIdxReg[i] = idxReg;
                    for (uint16_t j = 0; j < i; ++j) {
                        // outIndex = index % front stride
                        MicroAPI::Div(tmpCalReg, outIdxReg[i], outStrideReg[i], mask);
                        MicroAPI::Mul(tmpCalReg, tmpCalReg, outStrideReg[i], mask);
                        MicroAPI::Sub(outIdxReg[i], idxReg, tmpCalReg, mask);
                    }
                    // outIndex = index / last stride
                    MicroAPI::Div(outIdxReg[i], outIdxReg[i], outStrideReg[i], mask);
                }
                for (uint16_t i = OFFSET_UPATE_STRIDE; i < shapeDimNum; i += OFFSET_UPATE_STRIDE) {
                    // bs is ub axis
                    for (uint16_t j = 0; j < hasBsAxis[j]; ++j) {
                        MicroAPI::Compares(offsetMask, outIdxReg[i - 1], 0, mask);
                    }

                    // bs is not ub axis
                    for (uint16_t j = 0; j < noBsAxis[j]; ++j) {
                        offsetMask = mask;
                    }

                    // bs = (bs + offset) % shape size
                    MicroAPI::Add(outStrideReg[TMP_BS_REG], outIdxReg[i], offsetReg[i / MAX_CROP_DIM_NUM - 1], offsetMask);
                    MicroAPI::Duplicate(outStrideReg[TMP_SIZE_REG], tiledOutShape[i]);
                    MicroAPI::Div(tmpCalReg, outStrideReg[TMP_BS_REG], outStrideReg[TMP_SIZE_REG], offsetMask);
                    MicroAPI::Mul(tmpCalReg, outStrideReg[TMP_SIZE_REG], tmpCalReg, offsetMask);
                    MicroAPI::Sub(outIdxReg[i], outStrideReg[TMP_BS_REG], tmpCalReg, offsetMask);

                    // n/h/l = n/h/l + (bs + offset) / e
                    MicroAPI::Div(outStrideReg[TMP_BS_REG], outStrideReg[TMP_BS_REG], outStrideReg[TMP_SIZE_REG], offsetMask);
                    MicroAPI::Add(outIdxReg[i - 1], outIdxReg[i - 1], outStrideReg[TMP_BS_REG], offsetMask);
                }

                // outAddr = i.N * s.N + ... + n.C
                MicroAPI::Duplicate(idxReg, 0);
                for (uint16_t i = 0; i < shapeDimNum; ++i) {
                    MicroAPI::Muls(tmpCalReg, outIdxReg[i], tiledInStride[outdexMap[i]], mask);
                    MicroAPI::Add(idxReg, idxReg, tmpCalReg, mask);
                }

                // gather
                MicroAPI::Gather(
                    (MicroAPI::RegTensor<CastType_>&)dstReg, inputAddr + loopIdx * vlSize, idxReg, mask);
                outputAddrTmp = outputAddr + loopIdx * vlSize;
                if constexpr (sizeof(T) == 1) {
                    MicroAPI::Pack(dstRegT, (MicroAPI::RegTensor<CastType_>&)dstReg);
                    MicroAPI::StoreUnAlign(outputAddrTmp, dstRegT, uReg, vlSize);
                } else {
                    MicroAPI::StoreUnAlign(outputAddrTmp, dstReg, uReg, vlSize);
                }
            }
            MicroAPI::StoreUnAlignPost(outputAddrTmp, uReg, 0);
        }

        outQueue_.EnQue<T>(output);
        inQueue_.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(const LocalTensor<T>& dst, uint64_t idx)
    {
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;
        DataCopyExtParams copyOutParamsL;
        copyOutParamsL.blockCount = 1;
        copyOutParamsL.srcStride = 0;
        copyOutParamsL.dstStride = 0;
        DataCopyExtParams copyOutParamsF;
        copyOutParamsF.blockCount = 1;
        copyOutParamsF.srcStride = 0;
        copyOutParamsF.dstStride = 0;
        LoopModeParams loopParams = {1, 1, 0, 0, 0, 0};
        uint64_t outAddr = 0;
        uint64_t tempOffset = 0;
        int8_t axis1 = 0;
        int8_t axis2 = 0;
        for (int8_t i = MAX_CROP_DIM_NUM * blockDimNum_ + 1; i >= 0; i--) {
            int8_t outI = indexMap_[i];
            if (outI < blockDimNum_){
                tempOffset = (inIndex_[outI + blockDimNum_ + 1] + cropIndex_[outI + blockDimNum_ + 1])
                 * oriInShape_[outI] + inIndex_[outI] + cropIndex_[outI];
                tempOffset = (tempOffset > crop_[outI][0]) ? tempOffset - crop_[outI][0] : 0;
                outAddr = outAddr + tempOffset * outStride_[i];
            } else if (outI == blockDimNum_) {
                outAddr = outAddr + (inIndex_[outI] + cropIndex_[outI]) * outStride_[i];
            }
            if (outI == outUbAxis_ || outI == inUbAxis_){
                if (axis1 == 0) {
                    axis1 = i;
                } else {
                    axis2 = i;
                }
            }
        }
        if (inIndex_[axis1] >= blockDimNum_) {
            copyOutParams.blockLen = tiledInShape_[indexMap_[axis1]] * ubOutStride_[axis1] * sizeof(T);
            copyOutParams.srcStride = (ubOutStride_[axis1 - 1] - copyOutParams.blockLen / sizeof(T)) / BLK_ELEMS;
            if (axis2 == 0) {
                copyOutParams.blockCount = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis1 - 1];
                DataCopyPad(dst, outputGM_[outAddr], copyOutParams);
            } else if (inIndex_[axis2] >= blockDimNum_){
                copyOutParams.blockCount = ubOutStride_[axis2 - 1] / ubOutStride_[axis1 - 1];
                loopParams.loop1SrcStride = ubOutStride_[axis2 - 1] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis2 - 1] * sizeof(T);
                loopParams.loop1Size = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis2 - 1];
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                DataCopyPad(dst, outputGM_[outAddr], copyOutParams);
                ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
            } else {
                int8_t hasFirst = (cropOffset_[indexMap_[axis2]][0] > 0 &&
                 tiledInShape_[indexMap_[axis2]] > cropOffset_[indexMap_[axis2]][0]) ? 1 : 0;
                int8_t hasLast = (cropOffset_[indexMap_[axis2]][1] > 0 &&
                 tiledInShape_[indexMap_[axis2]] > cropOffset_[indexMap_[axis2]][1]) ? 1 : 0;
                loopParams.loop1SrcStride = ubOutStride_[axis2 - 2] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis2 - 2] * sizeof(T);
                uint64_t tempBlockCount = ubOutStride_[axis2] / ubOutStride_[axis1 - 1];
                uint64_t tempLoopSize = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis2 - 2];

                if (hasFirst) {
                    copyOutParams.blockCount = (tiledInShape_[indexMap_[axis2]] - cropOffset_[indexMap_[axis2]][0])
                     * tempBlockCount;
                    loopParams.loop1Size = tempLoopSize;
                    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                    DataCopyPad(dst, outputGM_[outAddr], copyOutParams);
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                }
                uint64_t inOffset = hasFirst ? ubOutStride_[axis2 - 1]: 0;
                uint64_t outOffset = hasFirst ? (croppedInShape_[indexMap_[axis2]]
                 - cropOffset_[indexMap_[axis2]][0]) * outStride_[axis2] : 0;
                if (hasLast) {
                    uint64_t inOffsetL = ubOutStride_[axis2 - 2] - ubOutStride_[axis2 - 1];
                    uint64_t outOffsetL = outOffset + loopParams.loop1Size / tempLoopSize * outStride_[axis2 - 1];
                    copyOutParams.blockCount = (tiledInShape_[indexMap_[axis2]] - cropOffset_[indexMap_[axis2]][1])
                     * tempBlockCount;
                    loopParams.loop1Size = tempLoopSize;
                    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                    DataCopyPad(dst[inOffsetL], outputGM_[outAddr + outOffsetL], copyOutParams);
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                }
                copyOutParams.blockCount = tiledInShape_[indexMap_[axis2]] * tempBlockCount;
                loopParams.loop1SrcStride = ubOutStride_[axis2 - 1] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis2 - 1] * sizeof(T);
                loopParams.loop1Size = tiledInShape_[indexMap_[axis2 - 1]] -
                 (cropOffset_[indexMap_[axis2]][0] > 0 ? 1 : 0) - (cropOffset_[indexMap_[axis2]][1] > 0 ? 1 : 0);
                loopParams.loop2SrcStride = ubOutStride_[axis2 - 2] * sizeof(T);
                loopParams.loop2DstStride = outStride_[axis2 - 2] * sizeof(T);
                loopParams.loop2Size = tempLoopSize; 
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                DataCopyPad(dst[inOffset] , outputGM_[outAddr + outOffset], copyOutParams);
                ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
            }
        } else {
            int8_t hasFirst = cropOffset_[indexMap_[axis1]][0] > 0 ? 1 : 0;
            int8_t hasLast = cropOffset_[indexMap_[axis1]][1] > 0 ? 1 : 0;
            copyOutParams.blockLen = tiledInShape_[indexMap_[axis1]] * ubOutStride_[axis1] * sizeof(T);
            copyOutParams.srcStride = (ubOutStride_[axis1 - 1] - copyOutParams.blockLen / sizeof(T)) / BLK_ELEMS;
            copyOutParams.dstStride = (outStride_[axis1 - 1] - copyOutParams.blockLen / sizeof(T)) * sizeof(T);
            copyOutParams.blockCount = tiledInShape_[indexMap_[axis1 - 1]] - hasFirst - hasLast;
            copyOutParamsF.blockLen = ubOutStride_[axis1] * (tiledInShape_[indexMap_[axis1]]
             - cropOffset_[indexMap_[axis1]][0]) * sizeof(T);
            copyOutParamsF.srcStride = (ubOutStride_[axis1 - 2] - copyOutParamsF.blockLen / sizeof(T)) / BLK_ELEMS;
            copyOutParamsF.dstStride = (outStride_[axis1 - 2] - copyOutParamsF.blockLen / sizeof(T)) * sizeof(T);
            copyOutParamsL.blockLen = ubOutStride_[axis1] * (tiledInShape_[indexMap_[axis1]]
             - cropOffset_[indexMap_[axis1]][1]) * sizeof(T);
            copyOutParamsL.srcStride = (ubOutStride_[axis1 - 2] - copyOutParamsL.blockLen / sizeof(T)) / BLK_ELEMS;
            copyOutParamsL.dstStride = (outStride_[axis1 - 2] - copyOutParamsL.blockLen / sizeof(T)) * sizeof(T);
            hasFirst = (hasFirst > 0 && copyOutParamsF.blockLen > 0) ? 1 : 0;
            hasLast = (hasLast > 0 && copyOutParamsL.blockLen > 0) ? 1 : 0;
            uint64_t inOffset = hasFirst ? ubOutStride_[axis1 - 1]: 0;
            uint64_t outOffset = hasFirst ? (croppedInShape_[indexMap_[axis1]] - crop_[indexMap_[axis1]][0] %
             croppedInShape_[indexMap_[axis1]]) * outStride_[axis1] : 0;
            uint64_t inOffsetL = ubOutStride_[axis1 - 2] - ubOutStride_[axis1 - 1];
            uint64_t outOffsetL = outOffset + copyOutParams.blockCount * outStride_[axis1 - 1];
            if (axis2 == 0){
                uint64_t tempFactor = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis1 - 2];
                if (hasFirst) {
                    copyOutParamsF.blockCount = copyOutParamsF.blockCount * tempFactor;
                    DataCopyPad(dst, outputGM_, copyOutParamsF);
                }
                loopParams.loop1SrcStride = ubOutStride_[axis1 - 2] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis1 - 2] * sizeof(T);
                loopParams.loop1Size = tempFactor;
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                DataCopyPad(dst[inOffset], outputGM_[outAddr + outOffset], copyOutParams);
                ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                if (hasLast) {
                    copyOutParamsL.blockCount = copyOutParamsL.blockCount * tempFactor;
                    DataCopyPad(dst[inOffsetL], outputGM_[outAddr + outOffsetL], copyOutParamsL);
                }
            } else if (inIndex_[axis2] >= blockDimNum_){
                uint64_t tempFactor = ubOutStride_[axis2 - 1] / ubOutStride_[axis1 - 2];    
                loopParams.loop1SrcStride = ubOutStride_[axis2 - 2] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis2 - 2] * sizeof(T);
                loopParams.loop1Size = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis2 - 1];
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                if (hasFirst) {
                    copyOutParamsF.blockCount = copyOutParamsF.blockCount * tempFactor;
                    DataCopyPad(dst, outputGM_, copyOutParamsF);
                }
                if (hasLast) {
                    copyOutParamsL.blockCount = copyOutParamsL.blockCount * tempFactor;
                    DataCopyPad(dst[inOffsetL], outputGM_[outAddr + outOffsetL], copyOutParamsL);
                }
                ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                loopParams.loop1SrcStride = ubOutStride_[axis1 - 2] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis1 - 2] * sizeof(T);
                loopParams.loop1Size = tempFactor;
                loopParams.loop2SrcStride = ubOutStride_[axis2 - 2] * sizeof(T);
                loopParams.loop2DstStride = outStride_[axis2 - 2] * sizeof(T);
                loopParams.loop2Size = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis2 - 2];
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                DataCopyPad(dst[inOffset], outputGM_[outAddr + outOffset], copyOutParams);
                ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
            } else {
                int8_t hasFirst2 = (cropOffset_[indexMap_[axis2]][0] > 0 &&
                 tiledInShape_[indexMap_[axis2]] > cropOffset_[indexMap_[axis2]][0]) ? 1 : 0;
                int8_t hasLast2 = (cropOffset_[indexMap_[axis2]][1] > 0 &&
                 tiledInShape_[indexMap_[axis2]] > cropOffset_[indexMap_[axis2]][1]) ? 1 : 0;
                loopParams.loop1SrcStride = ubOutStride_[axis2 - 2] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis2 - 2] * sizeof(T);
                uint64_t tempFactor = ubOutStride_[axis2 - 1] / ubOutStride_[axis1 - 2];
                //uint64_t tempBlockCount = copyOutParams.blockCount;
                uint64_t tempLoopSize = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis2 - 2];
                loopParams.loop1Size = tempLoopSize;
                LoopModeParams loopParamsM;
                loopParamsM.loop1SrcStride = ubOutStride_[axis1 - 2] * sizeof(T);
                loopParamsM.loop1DstStride = outStride_[axis1 - 2] * sizeof(T);
                loopParamsM.loop1Size = 1;
                loopParamsM.loop2SrcStride = ubOutStride_[axis2 - 2] * sizeof(T);
                loopParamsM.loop2DstStride = outStride_[axis2 - 2] * sizeof(T);
                loopParamsM.loop2Size = tempLoopSize;

                if (hasFirst2) {
                    copyOutParamsF.blockCount = (tiledInShape_[indexMap_[axis2]] - cropOffset_[indexMap_[axis2]][0])
                     * tempFactor;
                    copyOutParamsL.blockCount = (tiledInShape_[indexMap_[axis2]] - cropOffset_[indexMap_[axis2]][0])
                     * tempFactor;
                    loopParamsM.loop1Size = (tiledInShape_[indexMap_[axis2]] - cropOffset_[indexMap_[axis2]][0]) * tempFactor;
                    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                    if (hasFirst) {
                        DataCopyPad(dst, outputGM_, copyOutParamsF);
                    }
                    if (hasLast) {
                        DataCopyPad(dst[inOffsetL], outputGM_[outAddr + outOffsetL], copyOutParamsL);
                    }
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                    SetLoopModePara(loopParamsM, DataCopyMVType::UB_TO_OUT);
                    DataCopyPad(dst[inOffset], outputGM_[outAddr + outOffset], copyOutParams);
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                }
                uint64_t inOffset2 = hasFirst2 ? ubOutStride_[axis2 - 1]: 0;
                uint64_t outOffset2 = hasFirst2 ? (croppedInShape_[indexMap_[axis2]] -
                 cropOffset_[indexMap_[axis2]][0]) * outStride_[axis2] : 0;
                uint64_t midNum = tiledInShape_[indexMap_[axis2 - 1]] -
                 (cropOffset_[indexMap_[axis2]][0] > 0 ? 1 : 0) - (cropOffset_[indexMap_[axis2]][1] > 0 ? 1 : 0);

                if (hasLast2) {
                    uint64_t inOffsetL2 = ubOutStride_[axis2 - 2] - ubOutStride_[axis2 - 1];
                    uint64_t outOffsetL2 = outOffset2 + midNum * outStride_[axis2 - 1];
                    copyOutParamsF.blockCount = (tiledInShape_[indexMap_[axis2]] - cropOffset_[indexMap_[axis2]][1])
                     * tempFactor;
                    copyOutParamsL.blockCount = (tiledInShape_[indexMap_[axis2]] - cropOffset_[indexMap_[axis2]][1])
                     * tempFactor;
                    loopParamsM.loop1Size = (tiledInShape_[indexMap_[axis2]] - cropOffset_[indexMap_[axis2]][1]) * tempFactor;
                    
                    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                    if (hasFirst) {
                        DataCopyPad(dst[inOffsetL2], outputGM_[outAddr + outOffsetL2], copyOutParamsF);
                    }
                    if (hasLast) {
                        DataCopyPad(dst[inOffsetL + inOffsetL2], outputGM_[outAddr + outOffsetL + outOffsetL2], copyOutParamsL);
                    }
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                    SetLoopModePara(loopParamsM, DataCopyMVType::UB_TO_OUT);
                    DataCopyPad(dst[inOffset + inOffsetL2], outputGM_[outAddr + outOffset + inOffsetL2], copyOutParams);
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                }
                copyOutParamsF.blockCount = tiledInShape_[indexMap_[axis2]] * tempFactor;
                copyOutParamsL.blockCount = tiledInShape_[indexMap_[axis2]] * tempFactor;
                loopParams.loop2Size = tempLoopSize;
                loopParams.loop1Size = midNum; 
                loopParams.loop1SrcStride = ubOutStride_[axis2 - 1] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis2 - 1] * sizeof(T);
                loopParams.loop2SrcStride = ubOutStride_[axis2 - 2] * sizeof(T);
                loopParams.loop2DstStride = outStride_[axis2 - 2] * sizeof(T);
                loopParamsM.loop1Size = tiledInShape_[indexMap_[axis2]] * tempFactor;
                loopParamsM.loop2Size = loopParams.loop1Size;
                loopParamsM.loop2SrcStride = ubOutStride_[axis2 - 1] * sizeof(T);
                loopParamsM.loop2DstStride = outStride_[axis2 - 1] * sizeof(T);
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                if (hasFirst) {
                    DataCopyPad(dst[inOffset2], outputGM_[outAddr + outOffset2], copyOutParamsF);
                }
                if (hasLast) {
                    DataCopyPad(dst[inOffsetL + inOffset2], outputGM_[outAddr + outOffsetL + outOffset2], copyOutParamsL);
                }
                ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                for (auto i = 0; i < tempLoopSize; i++){
                    SetLoopModePara(loopParamsM, DataCopyMVType::UB_TO_OUT);
                    DataCopyPad(dst[inOffset + inOffset2 + i * ubOutStride_[axis2 - 2]],
                     outputGM_[outAddr + outOffset + outOffset2 + i * outStride_[axis2 - 2]], copyOutParams);
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                }
            }
        }
    }

    __aicore__ inline uint32_t CalTiledSize()
    {
        uint32_t res = tiledOutShape_[0] * tiledOutShape_[shapeDimNum_ - 1];
        for (uint8_t dim = 1; dim <= blockDimNum_; ++dim) {
            uint8_t blockDim = dim * MAX_CROP_DIM_NUM;
            if (outdexMap_[blockDim] != inUbAxis_ && outdexMap_[blockDim] != outUbAxis_) {
                res *= tiledOutShape_[blockDim] * tiledOutShape_[blockDim - 1];
            } else {
                res *= (tiledOutShape_[blockDim] *
                    tiledOutShape_[blockDim - 1] - cropOffset_[dim - 1][0] - cropOffset_[dim - 1][1]);
            }
        }
    }

    // 计算公共外轴
    __aicore__ inline void GetOuterAxes(
        uint8_t inUbAxis, uint8_t outUbAxis, uint8_t& outerAxes)
    {
        outerAxes = 0;
        outerAxes |= (1 << inUbAxis);
        outerAxes |= (1 << outUbAxis);

        if (inUbAxis >= shapeDimNum_ || outUbAxis >= shapeDimNum_) {
            return;
        }

        const uint8_t minAxis = Std::min(inUbAxis, outUbAxis);
        if (minAxis <= 0) {
            return;
        }

        const uint8_t cAxisIdx = shapeDimNum_ - 1;
        for (uint8_t axisIdx = 0; axisIdx < minAxis; ++axisIdx) {
            if (axisIdx != cAxisIdx) {
                outerAxes |= (1 << axisIdx);
            }
        }
    }

    // 计算转置前张量索引和转后张量索引的映射
    __aicore__ inline void CalIndexMap() {
        uint8_t outputIdx = 0;
        indexMap_[outputIdx++] = blockDimNum_;
        for (uint8_t i = 0; i < blockDimNum_; ++i) {
            indexMap_[outputIdx++] = blockDimNum_ + i + 1;
            indexMap_[outputIdx++] = i;
        }
        indexMap_[outputIdx++] = shapeDimNum_ - 1;
        for (uint8_t i = 0; i < outputIdx; ++i) {
            outdexMap_[indexMap_[i]] = i;
        }
    }

    __aicore__ inline void CalUbStride() {
        uint64_t curInStride = 1;
        uint64_t curOutStride = 1;
        for (int8_t i = MAX_CROP_DIM_NUM * blockDimNum_ + N_C_NUM - 1; i >= 0; i--) {
            ubInStride_[i] = curInStride;
            ubOutStride_[i] = curOutStride;
            if (i == 0) {break;}
            int8_t outI = indexMap_[i];
            curInStride = curInStride * tiledInShape_[i];
            if (tiledInShape_[i] != oriInShape_[i] && tiledInShape_[i] > 1){
                copyInAxis |= (1 << i);
                curInStride = Ops::Base::CeilAlign(curInStride, static_cast<uint64_t>(BLK_ELEMS));
            }
            curOutStride = curOutStride * tiledInShape_[outI];
            //W/H/D轴需处理crop
            if (outI > blockDimNum_ && outI <= MAX_CROP_DIM_NUM * blockDimNum_){
                uint64_t cropOff = (cropOffset_[outI - blockDimNum_ - 1][0]
                 + cropOffset_[outI - blockDimNum_ - 1][1]) * ubOutStride_[i + 1];
                curOutStride = curOutStride > cropOff ? curOutStride - cropOff : 0;
                ubOutStride_[i] = (ubOutStride_[i] > curOutStride) ? curOutStride : ubOutStride_[i];
            }
            if (outI == outUbAxis_ || outI == inUbAxis_){
                curOutStride = Ops::Base::CeilAlign(curOutStride, static_cast<uint64_t>(BLK_ELEMS));
            }
        }
    }

    __aicore__ inline uint32_t CalUbFactor(int8_t index) {
        uint32_t res = 1;
        if ((outIndexs_ & (1 << index)) != 0){
            if (index == inUbAxis_) {
                res = inIndex_[index] + inUbFactor_ > croppedInShape_[index] ? croppedInShape_[index]
                 - inIndex_[index] : inUbFactor_;
            } else if (index == outUbAxis_) {
                res = inIndex_[index] + outUbFactor_ > croppedInShape_[index] ? croppedInShape_[index]
                 - inIndex_[index] : outUbFactor_;
            } 
        } else {
            res = croppedInShape_[index];
        }
        return res;
    }

    // 计算输入shape截取数据后的偏移
    __aicore__ inline void CalcCropIndex(
        uint8_t dimension, uint32_t oriInShape[8], uint32_t crop[3][2], uint32_t result[8])
    {
        for (uint8_t dim = 0; dim < dimension; ++dim) {
            int8_t pixelDim = BS_PIXEL_MAP[dimension][dim];
            result[pixelDim] = crop[dim][0] / oriInShape[dim];
            if (crop[dim][0] / oriInShape[dim] == (oriInShape[pixelDim] * oriInShape[dim] - crop[dim][1] - 1) / oriInShape[dim]) {
                result[dim] = crop[dim][0] % oriInShape[dim];
            }
        }
    }
};

} // namespace B2SND

#endif // _BATCH_TO_SPACE_N_D_SMALL_C_H_