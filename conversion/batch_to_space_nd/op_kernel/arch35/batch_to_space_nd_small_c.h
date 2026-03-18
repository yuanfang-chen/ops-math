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

#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "batch_to_space_nd_tiling_data.h"

namespace B2SND {
using namespace AscendC;
using namespace Ops::Base;

template <typename T, uint8_t BLOCK_DIM_NUM>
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
    constexpr static uint8_t SHAPE_DIM_NUM = MAX_CROP_DIM_NUM * BLOCK_DIM_NUM + N_C_NUM;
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
    bool copyMode_[MAX_CROP_NUM] = {false, false, false};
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
    uint32_t ubTileSize_{0};
    bool noCut_{false};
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
        inUbAxis_ = tilingData->inUbAxis;
        outUbAxis_ = tilingData->outUbAxis;
        inUbFactor_ = tilingData->inUbFactor;
        outUbFactor_ = tilingData->outUbFactor;
        ubTotalCount_ = tilingData->ubTotalCount;
        ubPerCount_ = tilingData->ubPerCount;   
        for (int8_t i = 0; i < MAX_DIMS_NUM; ++i) {
            oriInShape_[i] = tilingData->oriInShape[i];
            croppedInShape_[i] = tilingData->croppedInShape[i];
        }
        if (inUbAxis_ == 0 && oriInShape_[0] == inUbFactor_) {
            noCut_ = true;
        }
        
        for (int8_t i = 0; i < MAX_CROP_NUM; ++i) {
            for (int8_t j = 0; j < MAX_CROP_DIM_NUM; ++j) {
                crop_[i][j] = tilingData->crops[i][j];
            }
        }
        pipe_->InitBuffer(inQueue_, BUFFER_NUM, ubTileSize_);
        pipe_->InitBuffer(outQueue_, BUFFER_NUM, ubTileSize_);
        blockIdx_ = GetBlockIdx();
        inputGM_.SetGlobalBuffer((__gm__ T*)x);
        outputGM_.SetGlobalBuffer((__gm__ T*)y);
        
        CalIndexMap();
       
        uint64_t srcShapeSize = 1UL;
        uint64_t outShapeSize = 1UL;
        for (int8_t i = SHAPE_DIM_NUM - 1; i >= 0; --i) {
            int8_t outI = indexMap_[i];
            outShape_[i] = oriInShape_[outI];
            srcStride_[i] = srcShapeSize;
            srcShapeSize *= oriInShape_[i];
            outStride_[i] = outShapeSize;
            outShapeSize *= outShape_[i];
            if (outI > BLOCK_DIM_NUM && outI <= MAX_CROP_DIM_NUM * BLOCK_DIM_NUM) {
                outShapeSize = outShapeSize - (crop_[outI - BLOCK_DIM_NUM - 1][0]
                 + crop_[outI - BLOCK_DIM_NUM - 1][1]) * outStride_[i + 1];
                outStride_[i] = (outStride_[i] > outShapeSize) ? outShapeSize : outStride_[i]; 
            }
        }
        if (!noCut_) {
            GetOuterAxes(inUbAxis_, outUbAxis_, outIndexs_);
        }
 
        CalcCropIndex(oriInShape_, crop_, cropIndex_);
    }

    __aicore__ inline void Process()
    {
        uint64_t startIdx = blockIdx_ * ubPerCount_;
        if (startIdx >= ubTotalCount_) {
            return;
        }

        uint64_t endIdx = (blockIdx_ + 1UL) * ubPerCount_;
        endIdx = (endIdx < ubTotalCount_ ? endIdx : ubTotalCount_);

        for (uint64_t idx = startIdx; idx < endIdx; idx++) {
            uint64_t curIdx = idx;
            uint64_t gmStart{0};
            for (uint8_t i = 0; i < MAX_CROP_NUM; ++i) {
                for (uint8_t j = 0; j < MAX_CROP_DIM_NUM; ++j) {
                    cropOffset_[i][j] = 0;
                }
            }
            for (int8_t i = SHAPE_DIM_NUM - 1; i >= 0; --i) {
                tiledInShape_[i] = CalUbFactor(i);
                if ((outIndexs_ & (1 << i)) != 0) {
                    inIndex_[i] = curIdx % croppedInShape_[i] * tiledInShape_[i];
                    curIdx /= croppedInShape_[i];
                } else {
                    inIndex_[i] = 0;
                }
                gmStart += (inIndex_[i] + cropIndex_[i]) * srcStride_[i];
            }
            //计算预截取后还需要crop多少
            for (uint8_t i = 0; i < MAX_CROP_NUM; ++i) {
                copyMode_[i] = false;
            }
            copyInAxis = 0;
            for (int8_t i = 0; i < BLOCK_DIM_NUM; ++i) {
                int8_t index1 = i + 1 + BLOCK_DIM_NUM;
                if (croppedInShape_[index1] == 1){
                    continue;
                }
                uint64_t crop_i0 = crop_[i][0] % croppedInShape_[i];
                uint64_t crop_i1 = crop_[i][1] % croppedInShape_[i];
                if (inIndex_[index1] == 0){
                    cropOffset_[i][0] = inIndex_[i] > crop_i0 ? 0 : (inIndex_[i] +
                     tiledInShape_[i] < crop_i0 ? tiledInShape_[i] : crop_i0 - inIndex_[i]);
                }
                if (inIndex_[index1] + tiledInShape_[index1] >= croppedInShape_[index1]){
                    cropOffset_[i][1] = inIndex_[i] + tiledInShape_[i] < croppedInShape_[i] - crop_i1 ? 0 :
                    (inIndex_[i] < croppedInShape_[i] - crop_i1 ? inIndex_[i] + tiledInShape_[i]
                     + crop_i1 - croppedInShape_[i] : tiledInShape_[i]); 
                }
                if (i + BLOCK_DIM_NUM + 1 == inUbAxis_ || i + BLOCK_DIM_NUM + 1 == outUbAxis_) {
                    if ((cropOffset_[i][0] > 0 || cropOffset_[i][1]) > 0 &&
                     tiledInShape_[i + BLOCK_DIM_NUM + 1] > 1){
                        copyMode_[i] = true;
                    }
                }
            }
            CalUbStride();
            // LocalTensor<T> srcLocal = inQueue_.AllocTensor<T>();
            // LocalTensor<T> src = srcLocal[(idx & 1) * tilingData_->ubTileSize / sizeof(T)];
            // LocalTensor<T> dstLocal = outQueue_.AllocTensor<T>();
            // LocalTensor<T> dst = dstLocal[(idx & 1) * tilingData_->ubTileSize / sizeof(T)];

            CopyIn(gmStart, idx);
            Compute(idx);
            CopyOut(idx);
        }
    }

    __aicore__ inline void CopyIn(uint64_t gmStart, uint64_t idx)
    {
        LocalTensor<T> src = inQueue_.AllocTensor<T>();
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
        for (int8_t i = SHAPE_DIM_NUM - 1; i >= 0; i--) {
            tempFactor = tempFactor * tiledInShape_[i];
            if ((copyInAxis & (1 << i)) != 0 || i == 0){
                if (tempIndex == COPYPARAM_IDX){
                    if (tiledInShape_[i] > 1 || i == 0){
                        copyInParams.blockLen = tempFactor * sizeof(T);
                        copyInParams.dstStride = (i == 0) ? 0 : (ubInStride_[i - 1] - tempFactor) / BLK_ELEMS;
                        copyInParams.srcStride = (i == 0) ? 0 : (srcStride_[i - 1] - tempFactor) * sizeof(T);
                    }
                } else if (tempIndex == LOOP1PARAM_IDX){
                    if (tiledInShape_[i] > 1 || i == 0){
                        copyInParams.blockCount = tempFactor;
                        loopParams.loop1SrcStride = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                        loopParams.loop1DstStride = (i == 0) ? 0 : ubInStride_[i - 1] * sizeof(T);
                    } else {
                        copyInParams.srcStride = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T) - copyInParams.blockLen;
                    }   
                } else if (tempIndex == LOOP2PARAM_IDX){
                    if (tiledInShape_[i] > 1 || i == 0){
                        loopParams.loop1Size = tempFactor;
                        loopParams.loop2SrcStride = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                        loopParams.loop2DstStride = (i == 0) ? 0 : ubInStride_[i - 1] * sizeof(T);
                    } else {
                        loopParams.loop1SrcStride = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                    }  
                } else if (tempIndex == OUTLOOP1_IDX){
                    if (tiledInShape_[i] > 1 || i == 0){
                        loopParams.loop2Size = tempFactor;
                        outSrcStride1 = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                        outDstStride1 = (i == 0) ? 0 : ubInStride_[i - 1] * sizeof(T);
                    } else {
                        loopParams.loop2SrcStride = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                    }  
                } else if (tempIndex == OUTLOOP2_IDX){
                    if (tiledInShape_[i] > 1 || i == 0){
                        outerLoop1 = tempFactor;
                        outSrcStride2 = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                    } else {
                        outSrcStride1 = (i == 0) ? 0 : srcStride_[i - 1] * sizeof(T);
                    }  
                } else {
                    outerLoop2 = tempFactor;
                }
                if (tiledInShape_[i] > 1) {
                    tempIndex = tempIndex + 1;
                    tempFactor = 1;}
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
        inQueue_.EnQue(src);
    }

    __aicore__ inline void Compute(uint64_t idx)
    {
        LocalTensor<T> input = inQueue_.DeQue<T>();
        LocalTensor<T> output = outQueue_.AllocTensor<T>();
        __ubuf__ T* inputAddr = (__ubuf__ T*)input.GetPhyAddr();
        __ubuf__ T* outputAddr = (__ubuf__ T*)output.GetPhyAddr();
        __ubuf__ T* outputAddrTmp = outputAddr;

        uint32_t tiledProcessSize = ubOutStride_[0] * tiledInShape_[indexMap_[0]];
        uint32_t vlSize = vlSize_;
        uint16_t loopNum = (tiledProcessSize + vlSize_ - 1) / vlSize_;
        uint8_t inUbAxis = inUbAxis_;
        uint8_t outUbAxis = outUbAxis_;
        uint16_t hasBsAxis[BLOCK_DIM_NUM];
        uint16_t noBsAxis[BLOCK_DIM_NUM];
        uint8_t outdexMap[MAX_DIMS_NUM];
        uint64_t offsets[BLOCK_DIM_NUM];
        uint64_t outStrides[SHAPE_DIM_NUM];
        uint64_t tiledOutShape[SHAPE_DIM_NUM];
        uint64_t tiledInStride[SHAPE_DIM_NUM];
        
        uint64_t tiledInShapeSize = 1UL;
        for (int8_t i = SHAPE_DIM_NUM - 1; i >= 0 ; --i) {
            outStrides[i] = ubOutStride_[i];
            tiledOutShape[i] = tiledInShape_[indexMap_[i]];
            tiledInStride[i] = tiledInShapeSize;
            tiledInShapeSize *= tiledInShape_[i];
        }
 	 
        for (uint8_t i = 0; i < MAX_DIMS_NUM; ++i) {
            outdexMap[i] = outdexMap_[i];
        }

        uint16_t blockDimNum = static_cast<uint16_t>(BLOCK_DIM_NUM);
        uint16_t shapeDimNum = static_cast<uint16_t>(SHAPE_DIM_NUM);

        for (uint8_t i = 0; i < blockDimNum; ++i) {
            offsets[i] = cropOffset_[i][0] % tiledOutShape[MAX_CROP_DIM_NUM * i + N_C_NUM];
        }
        for (uint8_t i = OFFSET_UPATE_STRIDE; i < shapeDimNum; i += OFFSET_UPATE_STRIDE) {
            if ((outdexMap[i] == inUbAxis || outdexMap[i] == outUbAxis) && !noCut_) {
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
            MicroAPI::RegTensor<IdxType_> offsetReg;
            MicroAPI::RegTensor<IdxType_> outIdxReg;
            MicroAPI::RegTensor<IdxType_> outStrideReg;
            MicroAPI::RegTensor<IdxType_> outAddrReg;
            MicroAPI::RegTensor<IdxType_> tmpCalReg;
            MicroAPI::RegTensor<T> dstReg;
            MicroAPI::RegTensor<T> dstRegT;
            MicroAPI::UnalignReg uReg;
            MicroAPI::MaskReg mask;
            MicroAPI::MaskReg offsetMask;
            /*for (uint16_t i = 0; i < blockDimNum; ++i) {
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
                        MicroAPI::Duplicate(outStrideReg, outStrides[j]);
                        MicroAPI::Div(tmpCalReg, outIdxReg[i], outStrideReg[i], mask);
                        MicroAPI::Mul(tmpCalReg, tmpCalReg, outStrideReg[i], mask);
                        MicroAPI::Sub(outIdxReg[i], idxReg, tmpCalReg, mask);
                    }
                    // outIndex = index / last stride
                    MicroAPI::Div(outIdxReg[i], outIdxReg[i], outStrideReg[i], mask);
                }
                for (uint16_t i = 0; i < shapeDimNum; ++i) {
                    // bs is ub axis
                    uint16_t index = (i + 1) * MAX_CROP_DIM_NUM;
                    uint16_t cond = hasBsAxis[index];
                    for (uint16_t j = 0; j < cond; ++j) {
                        MicroAPI::Compares(offsetMask, outIdxReg[index - 1], 0, mask);
                    }

                    // bs is not ub axis
                    cond = noBsAxis[index];
                    for (uint16_t j = 0; j < cond; ++j) {
                        offsetMask = mask;
                    }

                    // bs = (bs + offset) % shape size
                    MicroAPI::Add(outStrideReg[TMP_BS_REG], outIdxReg[index], offsetReg[i], offsetMask);
                    MicroAPI::Duplicate(outStrideReg[TMP_SIZE_REG], tiledOutShape[index]);
                    MicroAPI::Div(tmpCalReg, outStrideReg[TMP_BS_REG], outStrideReg[TMP_SIZE_REG], offsetMask);
                    MicroAPI::Mul(tmpCalReg, outStrideReg[TMP_SIZE_REG], tmpCalReg, offsetMask);
                    MicroAPI::Sub(outIdxReg[index], outStrideReg[TMP_BS_REG], tmpCalReg, offsetMask);

                    // n/h/l = n/h/l + (bs + offset) / e
                    MicroAPI::Div(outStrideReg[TMP_BS_REG], outStrideReg[TMP_BS_REG], outStrideReg[TMP_SIZE_REG], offsetMask);
                    MicroAPI::Add(outIdxReg[index - 1], outIdxReg[index - 1], outStrideReg[TMP_BS_REG], offsetMask);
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
            MicroAPI::StoreUnAlignPost(outputAddrTmp, uReg, 0);*/
        }

        outQueue_.EnQue<T>(output);
        inQueue_.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(uint64_t idx)
    {
        LocalTensor<T> dst = outQueue_.DeQue<T>();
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
        for (int8_t i = MAX_CROP_DIM_NUM * BLOCK_DIM_NUM + 1; i >= 0; i--) {
            int8_t outI = indexMap_[i];
            if (outI < BLOCK_DIM_NUM){
                tempOffset = (inIndex_[outI + BLOCK_DIM_NUM + 1] + cropIndex_[outI + BLOCK_DIM_NUM + 1])
                 * oriInShape_[outI] + inIndex_[outI] + cropIndex_[outI];
                tempOffset = (tempOffset > crop_[outI][0]) ? tempOffset - crop_[outI][0] : 0;
                outAddr = outAddr + tempOffset * outStride_[i];
            } else if (outI == BLOCK_DIM_NUM) {
                outAddr = outAddr + (inIndex_[outI] + cropIndex_[outI]) * outStride_[i];
            }
            if ((outI == outUbAxis_ || outI == inUbAxis_) && !noCut_){
                if (axis1 == 0) {
                    axis1 = i;
                } else {
                    axis2 = i;
                }
            }
        }
        if (indexMap_[axis1] >= BLOCK_DIM_NUM) {
            copyOutParams.blockLen = tiledInShape_[indexMap_[axis1]] * ubOutStride_[axis1] * sizeof(T);
            copyOutParams.srcStride = axis1 == 0 ? 0 : (ubOutStride_[axis1 - 1] - copyOutParams.blockLen / sizeof(T)) / BLK_ELEMS;
            if (axis2 == 0) {
                copyOutParams.blockCount = axis1 == 0 ? 1 : ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis1 - 1];
                DataCopyPad(outputGM_[outAddr], dst, copyOutParams);
            } else if (indexMap_[axis2] >= BLOCK_DIM_NUM){
                copyOutParams.blockCount = ubOutStride_[axis2 - 1] / ubOutStride_[axis1 - 1];
                loopParams.loop1SrcStride = ubOutStride_[axis2 - 1] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis2 - 1] * sizeof(T);
                loopParams.loop1Size = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis2 - 1];
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                DataCopyPad(outputGM_[outAddr], dst, copyOutParams);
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
                    DataCopyPad(outputGM_[outAddr], dst, copyOutParams);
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
                    DataCopyPad(outputGM_[outAddr + outOffsetL], dst[inOffsetL], copyOutParams);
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
                DataCopyPad(outputGM_[outAddr + outOffset], dst[inOffset], copyOutParams);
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
                    DataCopyPad(outputGM_[outAddr], dst, copyOutParamsF);
                }
                loopParams.loop1SrcStride = ubOutStride_[axis1 - 2] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis1 - 2] * sizeof(T);
                loopParams.loop1Size = tempFactor;
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                DataCopyPad(outputGM_[outAddr + outOffset], dst[inOffset], copyOutParams);
                ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                if (hasLast) {
                    copyOutParamsL.blockCount = copyOutParamsL.blockCount * tempFactor;
                    DataCopyPad(outputGM_[outAddr + outOffsetL], dst[inOffsetL], copyOutParamsL);
                }
            } else if (indexMap_[axis2] >= BLOCK_DIM_NUM){
                uint64_t tempFactor = ubOutStride_[axis2 - 1] / ubOutStride_[axis1 - 2];    
                loopParams.loop1SrcStride = ubOutStride_[axis2 - 2] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis2 - 2] * sizeof(T);
                loopParams.loop1Size = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis2 - 1];
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                if (hasFirst) {
                    copyOutParamsF.blockCount = copyOutParamsF.blockCount * tempFactor;
                    DataCopyPad(outputGM_[outAddr], dst, copyOutParamsF);
                }
                if (hasLast) {
                    copyOutParamsL.blockCount = copyOutParamsL.blockCount * tempFactor;
                    DataCopyPad(outputGM_[outAddr + outOffsetL], dst[inOffsetL], copyOutParamsL);
                }
                ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                loopParams.loop1SrcStride = ubOutStride_[axis1 - 2] * sizeof(T);
                loopParams.loop1DstStride = outStride_[axis1 - 2] * sizeof(T);
                loopParams.loop1Size = tempFactor;
                loopParams.loop2SrcStride = ubOutStride_[axis2 - 2] * sizeof(T);
                loopParams.loop2DstStride = outStride_[axis2 - 2] * sizeof(T);
                loopParams.loop2Size = ubOutStride_[0] * tiledInShape_[indexMap_[0]] / ubOutStride_[axis2 - 2];
                SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
                DataCopyPad(outputGM_[outAddr + outOffset], dst[inOffset], copyOutParams);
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
                        DataCopyPad(outputGM_[outAddr], dst, copyOutParamsF);
                    }
                    if (hasLast) {
                        DataCopyPad(outputGM_[outAddr + outOffsetL], dst[inOffsetL], copyOutParamsL);
                    }
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                    SetLoopModePara(loopParamsM, DataCopyMVType::UB_TO_OUT);
                    DataCopyPad(outputGM_[outAddr + outOffset], dst[inOffset], copyOutParams);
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
                        DataCopyPad(outputGM_[outAddr + outOffsetL2], dst[inOffsetL2], copyOutParamsF);
                    }
                    if (hasLast) {
                        DataCopyPad(outputGM_[outAddr + outOffsetL + outOffsetL2], dst[inOffsetL + inOffsetL2], copyOutParamsL);
                    }
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                    SetLoopModePara(loopParamsM, DataCopyMVType::UB_TO_OUT);
                    DataCopyPad(outputGM_[outAddr + outOffset + outOffsetL2], dst[inOffset + inOffsetL2], copyOutParams);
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
                    DataCopyPad(outputGM_[outAddr + outOffset2], dst[inOffset2], copyOutParamsF);
                }
                if (hasLast) {
                    DataCopyPad(outputGM_[outAddr + outOffsetL + outOffset2], dst[inOffsetL + inOffset2], copyOutParamsL);
                }
                ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                for (auto i = 0; i < tempLoopSize; i++){
                    SetLoopModePara(loopParamsM, DataCopyMVType::UB_TO_OUT);
                    DataCopyPad(outputGM_[outAddr + outOffset + outOffset2 + i * outStride_[axis2 - 2]],
                     dst[inOffset + inOffset2 + i * ubOutStride_[axis2 - 2]], copyOutParams);
                    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
                }
            }
        }
        outQueue_.FreeTensor(dst);
    }

    // 计算公共外轴
    __aicore__ inline void GetOuterAxes(
        uint8_t inUbAxis, uint8_t outUbAxis, uint8_t& outerAxes)
    {
        outerAxes = 0;
        outerAxes |= (1 << inUbAxis);
        outerAxes |= (1 << outUbAxis);

        if (inUbAxis >= SHAPE_DIM_NUM || outUbAxis >= SHAPE_DIM_NUM) {
            return;
        }

        const int8_t minAxis = Std::min(inUbAxis, outUbAxis);
        if (minAxis <= 0 ) {
            return;
        }

        const uint8_t cAxisIdx = SHAPE_DIM_NUM - 1;
        for (uint8_t axisIdx = 0; axisIdx < minAxis; ++axisIdx) {
            if (axisIdx != cAxisIdx) {
                outerAxes |= (1 << axisIdx);
            }
        }
    }

    // 计算转置前张量索引和转后张量索引的映射
    __aicore__ inline void CalIndexMap() {
        uint8_t outputIdx = 0;
        indexMap_[outputIdx++] = BLOCK_DIM_NUM;
        for (uint8_t i = 0; i < BLOCK_DIM_NUM; ++i) {
            indexMap_[outputIdx++] = BLOCK_DIM_NUM + i + 1;
            indexMap_[outputIdx++] = i;
        }
        indexMap_[outputIdx++] = SHAPE_DIM_NUM - 1;
        for (uint8_t i = 0; i < outputIdx; ++i) {
            outdexMap_[indexMap_[i]] = i;
        }
    }

    __aicore__ inline void CalUbStride() {
        uint64_t curInStride = 1;
        uint64_t curOutStride = 1;
        for (int8_t i = SHAPE_DIM_NUM - 1; i >= 0; i--) {
            ubInStride_[i] = curInStride;
            ubOutStride_[i] = curOutStride;
            if (i == 0) {break;}
            int8_t outI = indexMap_[i];
            curInStride = curInStride * tiledInShape_[i];
            if (tiledInShape_[i] != oriInShape_[i]){
                copyInAxis |= (1 << i);
                if (tiledInShape_[i] > 1) {
                curInStride = Ops::Base::CeilAlign(curInStride, static_cast<uint64_t>(BLK_ELEMS));
                }
            }
            curOutStride = curOutStride * tiledInShape_[outI];
            //W/H/D轴需处理crop
            if (outI > BLOCK_DIM_NUM && outI <= MAX_CROP_DIM_NUM * BLOCK_DIM_NUM){
                uint64_t cropOff = (cropOffset_[outI - BLOCK_DIM_NUM - 1][0]
                 + cropOffset_[outI - BLOCK_DIM_NUM - 1][1]) * ubOutStride_[i + 1];
                curOutStride = curOutStride > cropOff ? curOutStride - cropOff : 0;
                ubOutStride_[i] = (ubOutStride_[i] > curOutStride) ? curOutStride : ubOutStride_[i];
            }
            if ((outI == outUbAxis_ || outI == inUbAxis_) && !noCut_){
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
        uint64_t oriInShape[8], uint64_t crop[3][2], uint64_t result[8])
    {
        for (uint8_t dim = 0; dim < BLOCK_DIM_NUM; ++dim) {
            int8_t pixelDim = BS_PIXEL_MAP[BLOCK_DIM_NUM][dim];
            result[pixelDim] = crop[dim][0] / oriInShape[dim];
            if (crop[dim][0] / oriInShape[dim] == (oriInShape[pixelDim] * oriInShape[dim] - crop[dim][1] - 1) / oriInShape[dim]) {
                result[dim] = crop[dim][0] % oriInShape[dim];
            }
        }
    }
};

} // namespace B2SND

#endif // _BATCH_TO_SPACE_N_D_SMALL_C_H_