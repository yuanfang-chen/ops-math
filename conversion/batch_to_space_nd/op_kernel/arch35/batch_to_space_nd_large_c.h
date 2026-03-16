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
 * \file batch_to_space_largec.h
 * \brief batch_to_space_largec
 */

#ifndef BATCH_TO_SPACE_LARGEC_H
#define BATCH_TO_SPACE_LARGEC_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "batch_to_space_nd_tiling_data.h"

namespace B2SND {
using namespace AscendC;
using namespace Ops::Base;

template <typename T>
class BatchToSpaceLargeC {
private:
    TPipe* pipe_ = nullptr;
    const B2SNDLargeCTilingData* tdPtr_ = nullptr;

    // buffer
    GlobalTensor<T> inputGm_;
    GlobalTensor<T> outputGm_;
    TQue<QuePosition::VECIN, 1> inQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;

    uint32_t blockIdx_{0};
    uint32_t rank_{0};
    uint32_t blockShapeSize_{0};
    uint64_t blockShapeProduct_{1};
    uint8_t ubAxis_{0};
    uint32_t ubFactor_{0};
    int32_t outputTileSize_{0};

    // tileQueryNums矩阵维度 totalcount/N',切H时用该矩阵来索引。
    int32_t tileQueryNumsDim_{0};
    // 整块切分内部切分矩阵维度
    int32_t innerTileNumsDim_{0};

    uint32_t headTilesDim_{0};
    uint32_t tailTilesDim_{0};

    constexpr static uint32_t BUFFER_NUM = 2;
    constexpr static uint32_t UB_BLOCK = Ops::Base::GetUbBlockSize();

    uint64_t inStride_[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t outStride_[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

public:
    __aicore__ inline BatchToSpaceLargeC(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const B2SNDLargeCTilingData* tilingData)
    {
        blockIdx_ = GetBlockIdx();
        tdPtr_ = tilingData;
        rank_ = tdPtr_->input.rank; // N` + M + C >2：等于2时remain_shape为0，进gather模板；<6：block_shape大于3时走SIMT
        blockShapeSize_ = rank_ - 2; // M
        ubAxis_ = tdPtr_->ubAxis;
        ubFactor_ = tdPtr_->ubFactor;

        inputGm_.SetGlobalBuffer((__gm__ T*)x);
        outputGm_.SetGlobalBuffer((__gm__ T*)y);
        pipe_->InitBuffer(inQueue_, BUFFER_NUM, tdPtr_->outputBufferSize);
    }

    __aicore__ inline void Process()
    {
        // 空tensor直接返回
        for (uint8_t i = 0; i < rank_; i++) {
            if (tdPtr_->input.outShape[i] == 0) {
                return;
            }
        }

        uint32_t startIdx = blockIdx_ * tdPtr_->perCoreCount;
        if (startIdx >= tdPtr_->totalCount) {
            return;
        }

        uint64_t inShapeSize = 1UL;
        uint64_t outShapeSize = 1UL;
        for (int64_t i = rank_ - 1; i >= 0; --i) {
            // compute in stride
            inStride_[i] = inShapeSize;
            inShapeSize *= tdPtr_->input.inShape[i];
            // compute out stride
            outStride_[i] = outShapeSize;
            outShapeSize *= tdPtr_->input.outShape[i];
        }

        for (uint8_t i = 0; i < blockShapeSize_; i++) {
            blockShapeProduct_ *= tdPtr_->input.blockShape[i];
        }

        LocalTensor<T> srcLocal = inQueue_.AllocTensor<T>();

        uint32_t endIdx = (blockIdx_ + 1L) * tdPtr_->perCoreCount;
        endIdx = endIdx < tdPtr_->totalCount ? endIdx : tdPtr_->totalCount;
        uint64_t curOutIndex[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t idx = startIdx; idx < endIdx; idx++) {
            uint64_t outIndex[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            uint64_t inIndex[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t ubAxisInCopyNum = 0;

            // CopyIn
            CopyIn(srcLocal, curOutIndex, inIndex, ubAxisInCopyNum, idx);
            SetEvent<HardEvent::MTE2_MTE3>();
            // CopyOut
            CopyOut(srcLocal, outIndex, ubAxisInCopyNum);
            SetEvent<HardEvent::MTE3_V>();

            // Update outIndex for next iteration
            for (uint8_t i = 0; i < rank_; i++) {
                outIndex[i] = curOutIndex[i];
            }
        }
    }

private:
    __aicore__ inline void CalculateOutIndex(uint32_t curIdx, uint64_t* outIndex)
    {
        for (int8_t i = ubAxis_; i >= 0; i--) { // Changed from uint8_t to int8_t to handle potential negative
            uint64_t factor = tdPtr_->input.outShape[i];
            if (i == ubAxis_) {
                factor = Ops::Base::CeilDiv(factor, static_cast<uint64_t>(ubFactor_));
            }
            if (factor != 0) {
                outIndex[i] = (i == ubAxis_ ? curIdx % factor * ubFactor_ : curIdx % factor);
            }
            if (factor != 0) {
                curIdx = curIdx / factor;
            }
        }
    }

    __aicore__ inline void Conver2InIndex(uint64_t* outIndex, uint64_t* inIndex)
    {
        // transalate outIndex to inIndex
        // compute inIndex[1..M] and blockOffset
        uint64_t blockOffset = 0;
        for (uint8_t i = 0; i < blockShapeSize_; i++) {
            uint64_t u = outIndex[i + 1] + tdPtr_->input.crops[i][0];
            uint64_t b = tdPtr_->input.blockShape[i];
            uint64_t t = u % b;
            inIndex[i + 1] = u / b;
            blockOffset = blockOffset * b + t;
        }
        // N
        inIndex[0] = outIndex[0] * blockShapeProduct_ + blockOffset;
        // C
        inIndex[rank_ - 1] = outIndex[rank_ - 1];
    }

    __aicore__ inline void CopyIn(
        const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
    {
        if (ubAxis_ >= rank_) {
            return;
        }

        // 计算从最后一维开始的偏移量
        // 偏移量0表示最后一维，偏移量1表示倒数第二维，依此类推
        int offsetFromEnd = rank_ - 1 - ubAxis_;

        // 根据rank和偏移量确定当前轴的语义
        if (rank_ == 5) {
            // NDHWC: [N, D, H, W, C]
            // 偏移量: 0->C, 1->W, 2->H, 3->D, 4->N
            switch (offsetFromEnd) {
                case 0:
                    DoCopyInAxisC(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                case 1:
                    DoCopyInAxisW(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                case 2:
                    DoCopyInAxisH(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                case 3:
                    DoCopyInAxisD(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                case 4:
                    DoCopyInAxisN(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                default:
                    break;
            }
        } else if (rank_ == 4) {
            // NHWC: [N, H, W, C]
            // 偏移量: 0->C, 1->W, 2->H, 3->N
            switch (offsetFromEnd) {
                case 0:
                    DoCopyInAxisC(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                case 1:
                    DoCopyInAxisW(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                case 2:
                    DoCopyInAxisH(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                case 3:
                    DoCopyInAxisN(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                default:
                    break;
            }
        } else if (rank_ == 3) {
            // 假设为[N, W, C]格式
            // 偏移量: 0->C, 1->W, 2->N
            switch (offsetFromEnd) {
                case 0:
                    DoCopyInAxisC(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                case 1:
                    DoCopyInAxisW(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                case 2:
                    DoCopyInAxisN(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                    break;
                default:
                    break;
            }
        }
    }

    __aicore__ inline void DoCopyInAxisC(
        const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
    {
        CalculateOutIndex(idx, outIndex);
        Conver2InIndex(outIndex, inIndex);

        uint64_t ubTailFactor = tdPtr_->input.outShape[ubAxis_] % ubFactor_;
        ubTailFactor = (ubTailFactor == 0) ? ubFactor_ : ubTailFactor;
        uint32_t ubAxisOutCopyNum =
            (outIndex[ubAxis_] + ubFactor_ > tdPtr_->input.outShape[ubAxis_]) ? ubTailFactor : ubFactor_;
        ubAxisInCopyNum = ubAxisOutCopyNum;

        uint64_t inAddr = 0;
        for (uint8_t i = 0; i < rank_; i++) {
            inAddr += inIndex[i] * inStride_[i];
        }
        uint32_t copyInNum = ubAxisInCopyNum * inStride_[ubAxis_];
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = copyInNum * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
    }

    __aicore__ inline void DoCopyInAxisW(
        const LocalTensor<T>& src, const uint64_t* outIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
    {
        CalcFactorAxisW(ubAxisInCopyNum, idx);
        // TODO calc outIndex
        Conver2InIndex(outIndex, inIndex);

        uint64_t inAddr = 0;
        uint32_t strideC = tdPtr_->input.outShape[0];
        for (uint8_t i = 0; i < rank_; i++) {
            inAddr += inIndex[i] * inStride_[i];
            if (i != 0) {
                strideC *= tdPtr_->input.inShape[i];
            }
        }

        DataCopyExtParams copyInParams;
        copyInParams.blockCount = ubAxisInCopyNum;
        copyInParams.blockLen = inStride_[ubAxis_] * sizeof(T);
        copyInParams.srcStride = strideC * sizeof(T);
        copyInParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
    }

    __aicore__ inline void CalcFactorAxisW(uint32_t& ubAxisInCopyNum, uint32_t idx)
    {
        uint32_t headCountAxis = tdPtr_->input.blockShape[ubAxis_ - 1] -
                                 tdPtr_->input.crops[ubAxis_ - 1][0] % tdPtr_->input.blockShape[ubAxis_ - 1];
        uint32_t tailCountAxis = tdPtr_->input.blockShape[ubAxis_ - 1] -
                                 tdPtr_->input.crops[ubAxis_ - 1][1] % tdPtr_->input.blockShape[ubAxis_ - 1];
        uint32_t centerCountAxis = tdPtr_->input.outShape[ubAxis_] - headCountAxis - tailCountAxis;

        uint32_t headLoop = Ops::Base::CeilDiv(headCountAxis, ubFactor_);
        uint32_t headMode = headCountAxis % ubFactor_;
        uint32_t centerLoop = Ops::Base::CeilDiv(centerCountAxis, ubFactor_);
        uint32_t centerMode = centerCountAxis % ubFactor_;
        uint32_t tailLoop = Ops::Base::CeilDiv(tailCountAxis, ubFactor_);
        uint32_t tailMode = tailCountAxis % ubFactor_;
        uint32_t wLoop = headLoop + centerLoop + tailLoop;
        // uin32_t outerLoop = 1;
        // for (uint8_t i = ubAxis_; i >= 0; i--) {
        //     outerLoop* = tdPtr_->input.outShape[i];
        // }
        // outerLoop * wLoop 应该等于 tdPtr_->totalCount
        uint32_t wIndex = idx % wLoop;
        if (wIndex < headLoop) {
            if (headMode != 0 && wIndex == headLoop - 1) {
                ubAxisInCopyNum = headMode;
            } else {
                ubAxisInCopyNum = ubFactor_;
            }
        } else if (wIndex >= headLoop && wIndex < headLoop + centerLoop) {
            wIndex -= headLoop;
            if (centerMode != 0 && wIndex == centerLoop - 1) {
                ubAxisInCopyNum = centerMode;
            } else {
                ubAxisInCopyNum = ubFactor_;
            }
        } else {
            wIndex -= headLoop + centerLoop;
            if (tailMode != 0 && wIndex == tailLoop - 1) {
                ubAxisInCopyNum = tailMode;
            } else {
                ubAxisInCopyNum = ubFactor_;
            }
        }
    }

    __aicore__ inline uint32_t getTileNumByInnerModIdx(
        uint32_t innerModIdx, uint32_t ubRealFactorTotal, uint32_t ubFactor)
    {
        // 计算完整块的数量
        uint32_t fullBlocks = ubRealFactorTotal / ubFactor;
        // 计算余数（最后一个不完整块的大小）
        uint32_t remainder = ubRealFactorTotal % ubFactor;
        // 如果余数为0，说明所有块都是完整的
        if (remainder == 0) {
            // 所有位置都返回ubFactor
            return ubFactor;
        }
        // 如果当前索引小于完整块的数量，返回ubFactor
        if (innerModIdx < fullBlocks) {
            return ubFactor;
        }
        // 如果当前索引等于完整块的数量，返回余数
        else if (innerModIdx == fullBlocks) {
            return remainder;
        } else {
            return 0; // 错误情况
        }
    }

    __aicore__ inline uint32_t getTileNumByIdx(
        uint32_t idx, uint32_t tileQueryNumsDim, uint32_t innerTileNumsDim, uint32_t headLen, uint32_t tailLen,
        uint32_t ubRealFactorTotal)
    {
        uint32_t modIdx = idx % tileQueryNumsDim;

        // 头部区域（索引0）
        if (modIdx < headTilesDim_) {
            return getTileNumByInnerModIdx(modIdx, headLen, ubFactor_); // 头部tile数量
        }

        // 尾部区域（最后一个索引）
        if (modIdx >= tileQueryNumsDim - tailTilesDim_) {
            return getTileNumByInnerModIdx(
                modIdx - (tileQueryNumsDim - tailTilesDim_), tailLen, ubFactor_); // 尾部tile数量
        }

        // 中间区域
        uint32_t middleIdx = modIdx - headTilesDim_; // 减去头部
        uint32_t innerModIdx = middleIdx % innerTileNumsDim;

        // 从innerTileNums数组中获取对应的值
        return getTileNumByInnerModIdx(innerModIdx, ubRealFactorTotal, ubFactor_);
    }

    __aicore__ inline void DoCopyInAxisH(
        const LocalTensor<T>& src, uint64_t* curOutIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
    {
        uint32_t cropHtop = tdPtr_->input.crops[blockShapeSize_ - 2][0];
        uint32_t cropHbottom = tdPtr_->input.crops[blockShapeSize_ - 2][1];

        uint32_t BSH = tdPtr_->input.blockShape[blockShapeSize_ - 2];

        // 内部循环矩阵 总索引矩阵减去头尾 / ubfactor 向上取整
        headTilesDim_ = Ops::Base::CeilDiv(BSH - cropHtop, ubFactor_);
        tailTilesDim_ = Ops::Base::CeilDiv(BSH - cropHbottom, ubFactor_);
        tileQueryNumsDim_ = tdPtr_->totalCount / (tdPtr_->input.outShape[0]);

        innerTileNumsDim_ = Ops::Base::CeilDiv(tileQueryNumsDim_ - headTilesDim_ - tailTilesDim_, ubFactor_);

        uint32_t curUbFactor =
            getTileNumByIdx(idx, tileQueryNumsDim_, innerTileNumsDim_, BSH - cropHtop, BSH - cropHbottom, BSH);
        ubAxisInCopyNum = curUbFactor;
        DoCopyInAxisHForTile(src, curOutIndex, inIndex, curUbFactor);
    }

    __aicore__ inline void DoCopyInAxisHForTile(
        const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t curUbFactor)
    {
        uint32_t cropLeft = tdPtr_->input.crops[blockShapeSize_ - 1][0];
        uint32_t cropRight = tdPtr_->input.crops[blockShapeSize_ - 1][1];
        uint32_t H = tdPtr_->input.inShape[rank_ - 3];
        uint32_t W = tdPtr_->input.inShape[rank_ - 2];
        uint32_t C = tdPtr_->input.inShape[rank_ - 1];
        uint32_t BSW = tdPtr_->input.blockShape[blockShapeSize_ - 1];

        uint64_t product = 1;
        // N轴后的乘积
        for (uint32_t i = 1; i < rank_; i++) {
            product *= tdPtr_->input.inShape[i];
        }
        uint32_t instrideBSW = product;
        uint32_t instrideBSH = instrideBSW * tdPtr_->input.blockShape[blockShapeSize_ - 1];
        // outw*outc
        uint32_t outW = tdPtr_->input.outShape[rank_ - 2];
        uint32_t outC = tdPtr_->input.outShape[rank_ - 1];

        uint64_t inAddr = 0;
        uint64_t tempOutIndex[MAX_INPUT_RANK];
        for (uint8_t i = 0; i < rank_; i++) {
            tempOutIndex[i] = outIndex[i];
        }

        DataCopyExtParams copyInParams;
        LoopModeParams loopParams;
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        //  w方向有crop w方向上连续的长度 BSW-cropLeft
        if (cropLeft != 0) {
            Conver2InIndex(tempOutIndex, inIndex);
            inAddr = 0;
            for (uint8_t i = 0; i < rank_; i++) {
                inAddr += inIndex[i] * inStride_[i];
            }

            copyInParams.blockCount = BSW - cropLeft;
            copyInParams.blockLen = C * sizeof(T);
            copyInParams.srcStride = instrideBSW * sizeof(T) - C * sizeof(T);
            copyInParams.dstStride = 0;

            loopParams.loop1DstStride = outW * outC * sizeof(T);
            loopParams.loop1SrcStride = instrideBSH * sizeof(T);
            loopParams.loop1Size = curUbFactor;
            loopParams.loop2Size = 1;

            SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
            DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
            ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

            // 输出点在 w轴前进
            tempOutIndex[rank_ - 2] += BSW - cropLeft;
        }

        // w方向上连续的长度
        Conver2InIndex(tempOutIndex, inIndex);
        inAddr = 0;
        for (uint8_t i = 0; i < rank_; i++) {
            inAddr += inIndex[i] * inStride_[i];
        }

        copyInParams.blockCount =
            (W - Ops::Base::CeilDiv(BSW - cropLeft, BSW) - Ops::Base::CeilDiv(BSW - cropRight, BSW)) * BSW;
        copyInParams.blockLen = C * sizeof(T);
        copyInParams.srcStride = instrideBSW * sizeof(T) - C * sizeof(T);
        copyInParams.dstStride = 0;

        loopParams.loop1DstStride = outW * outC * sizeof(T);
        loopParams.loop1SrcStride = instrideBSH * sizeof(T);
        loopParams.loop1Size = curUbFactor;
        loopParams.loop2Size = 1;

        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

        // 输出点在 w轴前进
        tempOutIndex[rank_ - 2] +=
            (W - Ops::Base::CeilDiv(BSW - cropLeft, BSW) - Ops::Base::CeilDiv(BSW - cropRight, BSW)) * BSW;

        if (cropRight != 0) {
            Conver2InIndex(tempOutIndex, inIndex);
            inAddr = 0;
            for (uint8_t i = 0; i < rank_; i++) {
                inAddr += inIndex[i] * inStride_[i];
            }

            copyInParams.blockCount = BSW - cropRight;
            copyInParams.blockLen = C * sizeof(T);
            copyInParams.srcStride = instrideBSW * sizeof(T) - C * sizeof(T);
            copyInParams.dstStride = 0;

            loopParams.loop1DstStride = outW * outC * sizeof(T);
            loopParams.loop1SrcStride = instrideBSH * sizeof(T);
            loopParams.loop1Size = curUbFactor;
            loopParams.loop2Size = 1;

            SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
            DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
            ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        }
    }

    __aicore__ inline void DoCopyInAxisD(
        const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
    {
        // TODO: Implement D axis copy logic
        // This is a placeholder for the D dimension in NDHWC format
    }

    __aicore__ inline void DoCopyInAxisN(
        const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
    {
        // TODO: Implement N axis copy logic
        // This is a placeholder for the N dimension
    }

    __aicore__ inline void updateOutIndexByCarry(uint64_t* outIndex, uint32_t curUbFactor, uint32_t axis)
    {
        outIndex[axis] += curUbFactor;
        while (axis < rank_ && tdPtr_->input.outShape[axis] > 0 && outIndex[axis] >= tdPtr_->input.outShape[axis]) {
            outIndex[axis] = 0;
            if (axis > 0) {
                axis--;
                outIndex[axis] += 1;
            } else {
                break;
            }
        }
    }

    __aicore__ inline void CopyOut(const LocalTensor<T>& src, const uint64_t* outIndex, uint32_t ubAxisOutCopyNum)
    {
        uint64_t outAddr = 0;
        for (uint32_t i = 0; i < rank_; i++) {
            outAddr += outIndex[i] * outStride_[i];
        }
        uint32_t copyOutNum = ubAxisOutCopyNum * outStride_[ubAxis_];
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = copyOutNum * sizeof(T);
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;
        DataCopyPad(outputGm_[outAddr], src[0], copyOutParams);
    }

    template <HardEvent EVENT>
    __aicore__ inline void SetEvent()
    {
        TEventID eventId = GetTPipePtr()->FetchEventID(EVENT);
        SetFlag<EVENT>(eventId);
        WaitFlag<EVENT>(eventId);
    }
   __aicore__ inline void CalculateOutIndex(uint32_t curIdx, uint64_t* outIndex)
   {
       for (int8_t i = ubAxis_; i >= 0; i--) {
           uint64_t factor = tdPtr_->input.outShape[i];
           if (i == ubAxis_) {
               factor = Ops::Base::CeilDiv(factor, static_cast<uint64_t>(ubFactor_));
           }
           if (factor != 0) {
               outIndex[i] = (i == ubAxis_ ? curIdx % factor * ubFactor_ : curIdx % factor);
           }
           if (factor != 0) {
               curIdx = curIdx / factor;
           }
       }
   }

   __aicore__ inline void Conver2InIndex(uint64_t* outIndex, uint64_t* inIndex)
   {
       // transalate outIndex to inIndex
       // compute inIndex[1..M] and blockOffset
       uint64_t blockOffset = 0;
       for (uint8_t i = 0; i < blockShapeSize_; i++) {
           uint64_t u = outIndex[i + 1] + tdPtr_->input.crops[i][0];
           uint64_t b = tdPtr_->input.blockShape[i];
           uint64_t t = u % b;
           inIndex[i + 1] = u / b;
           blockOffset = blockOffset * b + t;
       }
       // N
       inIndex[0] = outIndex[0] * blockShapeProduct_ + blockOffset;
       // C
       inIndex[rank_ - 1] = outIndex[rank_ - 1];
   }

   __aicore__ inline void CopyIn(
       const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
   {
       if (ubAxis_ >= rank_) {
           return;
       }

       // 计算从最后一维开始的偏移量
       // 偏移量0表示最后一维，偏移量1表示倒数第二维，依此类推
       int offsetFromEnd = rank_ - 1 - ubAxis_;

       // 根据rank和偏移量确定当前轴的语义
       if (rank_ == 5) {
           // NDHWC: [N, D, H, W, C]
           // 偏移量: 0->C, 1->W, 2->H, 3->D, 4->N
           switch (offsetFromEnd) {
               case 0:
                   DoCopyInAxisC(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                   break;
               case 1:
                   DoCopyInAxisW(src, outIndex, inIndex, ubAxisInCopyNum);
                   break;
               case 2:
                   DoCopyInAxisH(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                   break;
               case 3:
                   DoCopyInAxisD(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                   break;
               case 4:
                   DoCopyInAxisN(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                   break;
               default:
                   break;
           }
       } else if (rank_ == 4) {
           // NHWC: [N, H, W, C]
           // 偏移量: 0->C, 1->W, 2->H, 3->N
           switch (offsetFromEnd) {
               case 0:
                   DoCopyInAxisC(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                   break;
               case 1:
                   DoCopyInAxisW(src, outIndex, inIndex, ubAxisInCopyNum);
                   break;
               case 2:
                   DoCopyInAxisH(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                   break;
               case 3:
                   DoCopyInAxisN(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                   break;
               default:
                   break;
           }
       } else if (rank_ == 3) {
           // 假设为[N, W, C]格式
           // 偏移量: 0->C, 1->W, 2->N
           switch (offsetFromEnd) {
               case 0:
                   DoCopyInAxisC(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                   break;
               case 1:
                   DoCopyInAxisW(src, outIndex, inIndex, ubAxisInCopyNum);
                   break;
               case 2:
                   DoCopyInAxisN(src, outIndex, inIndex, ubAxisInCopyNum, idx);
                   break;
               default:
                   break;
           }
       }
   }

   __aicore__ inline void DoCopyInAxisC(
       const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
   {
       uint64_t ubTailFactor = tdPtr_->input.outShape[ubAxis_] % ubFactor_;
       ubTailFactor = (ubTailFactor == 0) ? ubFactor_ : ubTailFactor;
       CalculateOutIndex(idx, outIndex);
       Conver2InIndex(outIndex, inIndex);

       uint32_t ubAxisOutCopyNum =
           (outIndex[ubAxis_] + ubFactor_ > tdPtr_->input.outShape[ubAxis_]) ? ubTailFactor : ubFactor_;
       ubAxisInCopyNum = ubAxisOutCopyNum;

       uint64_t inAddr = 0;
       for (uint8_t i = 0; i < rank_; i++) {
           inAddr += inIndex[i] * inStride_[i];
       }
       uint32_t copyInNum = ubAxisInCopyNum * inStride_[ubAxis_];
       DataCopyExtParams copyInParams;
       copyInParams.blockCount = 1;
       copyInParams.blockLen = copyInNum * sizeof(T);
       copyInParams.srcStride = 0;
       copyInParams.dstStride = 0;
       DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
       DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
   }

   __aicore__ inline void DoCopyInAxisW(
       const LocalTensor<T>& src, const uint64_t* outIndex, uint64_t* inIndex, uint32_t ubAxisInCopyNum)
   {
       uint32_t lengthC = inStride_[ubAxis_];
       DataCopyExtParams copyInParams;
       copyInParams.blockCount = 1;
       copyInParams.blockLen = lengthC * sizeof(T);
       copyInParams.srcStride = 0;
       copyInParams.dstStride = 0;
       DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

       for (uint32_t i = 0; i < ubAxisInCopyNum; i++) {
           uint64_t outIndexW[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
           uint64_t inIndexW[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
           for (int j = 0; j < rank_; j++) {
               outIndexW[j] = outIndex[j];
           }
           outIndexW[rank_ - 2] += i; // W坐标在原来基础上递增

           Conver2InIndex(outIndexW, inIndexW);

           uint64_t inAddr = 0;
           for (uint8_t j = 0; j < rank_; j++) {
               inAddr += inIndexW[j] * inStride_[j];
           }
           // 判断indexW在W上是否有连续，减少拷贝次数
           DataCopyPad(src[i * lengthC], inputGm_[inAddr], copyInParams, padParams);
       }
   }

   __aicore__ inline uint32_t getTileNumByInnerModIdx(
       uint32_t innerModIdx, uint32_t ubRealFactorTotal, uint32_t ubFactor)
   {
       // 计算完整块的数量
       uint32_t fullBlocks = ubRealFactorTotal / ubFactor;
       // 计算余数（最后一个不完整块的大小）
       uint32_t remainder = ubRealFactorTotal % ubFactor;
       // 如果余数为0，说明所有块都是完整的
       if (remainder == 0) {
           // 所有位置都返回ubFactor
           return ubFactor;
       }
       // 如果当前索引小于完整块的数量，返回ubFactor
       if (innerModIdx < fullBlocks) {
           return ubFactor;
       }
       // 如果当前索引等于完整块的数量，返回余数
       else if (innerModIdx == fullBlocks) {
           return remainder;
       }
       else {
           return 0; // 错误情况
       }
   }

   __aicore__ inline uint32_t getTileNumByIdx(
       uint32_t idx, uint32_t tileQueryNumsDim, uint32_t innerTileNumsDim, uint32_t headLen, uint32_t tailLen,
       uint32_t ubRealFactorTotal)
   {
       uint32_t modIdx = idx % tileQueryNumsDim;

       // 头部区域（索引0）
       if (modIdx < headTilesDim_) {
           return getTileNumByInnerModIdx(modIdx, headLen, ubFactor_); // 头部tile数量
       }

       // 尾部区域（最后一个索引）
       if (modIdx >= tileQueryNumsDim - tailTilesDim_) {
           return getTileNumByInnerModIdx(
               modIdx - (tileQueryNumsDim - tailTilesDim_), tailLen, ubFactor_); // 尾部tile数量
       }

       // 中间区域
       uint32_t middleIdx = modIdx - headTilesDim_; // 减去头部
       uint32_t innerModIdx = middleIdx % innerTileNumsDim;

       // 从innerTileNums数组中获取对应的值
       return getTileNumByInnerModIdx(innerModIdx, ubRealFactorTotal, ubFactor_);
   }

   __aicore__ inline void DoCopyInAxisH(
       const LocalTensor<T>& src, uint64_t* curOutIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum,
       uint32_t idx)
   {
       uint32_t cropHtop = tdPtr_->input.crops[blockShapeSize_ - 2][0];
       uint32_t cropHbottom = tdPtr_->input.crops[blockShapeSize_ - 2][1];

       uint32_t BSH = tdPtr_->input.blockShape[blockShapeSize_ - 2];

       // 内部循环矩阵 总索引矩阵减去头尾 / ubfactor 向上取整
       headTilesDim_ = Ops::Base::CeilDiv(BSH - cropHtop, ubFactor_);
       tailTilesDim_ = Ops::Base::CeilDiv(BSH - cropHbottom, ubFactor_);
       tileQueryNumsDim_ = tdPtr_->totalCount / (tdPtr_->input.outShape[0]);

       innerTileNumsDim_ = Ops::Base::CeilDiv(tileQueryNumsDim_ - headTilesDim_ - tailTilesDim_, ubFactor_);

       uint32_t curUbFactor =
           getTileNumByIdx(idx, tileQueryNumsDim_, innerTileNumsDim_, BSH - cropHtop, BSH - cropHbottom, BSH);
       ubAxisInCopyNum = curUbFactor;
       DoCopyInAxisHForTile(src, curOutIndex, inIndex, curUbFactor);
   }

   __aicore__ inline void DoCopyInAxisHForTile(
       const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t curUbFactor)
   {
       uint32_t cropLeft = tdPtr_->input.crops[blockShapeSize_ - 1][0];
       uint32_t cropRight = tdPtr_->input.crops[blockShapeSize_ - 1][1];
       uint32_t H = tdPtr_->input.inShape[rank_ - 3];
       uint32_t W = tdPtr_->input.inShape[rank_ - 2];
       uint32_t C = tdPtr_->input.inShape[rank_ - 1];
       uint32_t BSW = tdPtr_->input.blockShape[blockShapeSize_ - 1];

       uint64_t product = 1;
       // N轴后的乘积
       for (uint32_t i = 1; i < rank_; i++) {
           product *= tdPtr_->input.inShape[i];
       }
       uint32_t instrideBSW = product;
       uint32_t instrideBSH = instrideBSW * tdPtr_->input.blockShape[blockShapeSize_ - 1];
       // outw*outc
       uint32_t outW = tdPtr_->input.outShape[rank_ - 2];
       uint32_t outC = tdPtr_->input.outShape[rank_ - 1];

       uint64_t inAddr = 0;

       DataCopyExtParams copyInParams;
       LoopModeParams loopParams;
       DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

       //  w方向有crop w方向上连续的长度 BSW-cropLeft
       if (cropLeft != 0) {
           Conver2InIndex(outIndex, inIndex);
           inAddr = 0;
           for (uint8_t i = 0; i < rank_; i++) {
               inAddr += inIndex[i] * inStride_[i];
           }

           copyInParams.blockCount = BSW - cropLeft;
           copyInParams.blockLen = C * sizeof(T);
           copyInParams.srcStride = instrideBSW * sizeof(T) - C * sizeof(T);
           copyInParams.dstStride = 0;

           loopParams.loop1DstStride = outW * outC * sizeof(T);
           loopParams.loop1SrcStride = instrideBSH * sizeof(T);
           loopParams.loop1Size = curUbFactor;
           loopParams.loop2Size = 1;

           SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
           DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
           ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

           // 输出点在 w轴前进
           outIndex[rank_ - 2] += BSW - cropLeft;
       }

       // w方向上连续的长度
       Conver2InIndex(outIndex, inIndex);
       inAddr = 0;
       for (uint8_t i = 0; i < rank_; i++) {
           inAddr += inIndex[i] * inStride_[i];
       }

       copyInParams.blockCount =
           (W - Ops::Base::CeilDiv(BSW - cropLeft, BSW) - Ops::Base::CeilDiv(BSW - cropRight, BSW)) * BSW;
       copyInParams.blockLen = C * sizeof(T);
       copyInParams.srcStride = instrideBSW * sizeof(T) - C * sizeof(T);
       copyInParams.dstStride = 0;

       loopParams.loop1DstStride = outW * outC * sizeof(T);
       loopParams.loop1SrcStride = instrideBSH * sizeof(T);
       loopParams.loop1Size = curUbFactor;
       loopParams.loop2Size = 1;

       SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
       DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
       ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

       // 输出点在 w轴前进
       outIndex[rank_ - 2] +=
           (W - Ops::Base::CeilDiv(BSW - cropLeft, BSW) - Ops::Base::CeilDiv(BSW - cropRight, BSW)) * BSW;

       if (cropRight != 0) {
           Conver2InIndex(tempOutIndex, inIndex);
           inAddr = 0;
           for (uint8_t i = 0; i < rank_; i++) {
               inAddr += inIndex[i] * inStride_[i];
           }

           copyInParams.blockCount = BSW - cropRight;
           copyInParams.blockLen = C * sizeof(T);
           copyInParams.srcStride = instrideBSW * sizeof(T) - C * sizeof(T);
           copyInParams.dstStride = 0;

           loopParams.loop1DstStride = outW * outC * sizeof(T);
           loopParams.loop1SrcStride = instrideBSH * sizeof(T);
           loopParams.loop1Size = curUbFactor;
           loopParams.loop2Size = 1;

           SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
           DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
           ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
       }
       // 尾轴处理完，h直接跳到下一个idx的位置。 w轴归0。
       outIndex[rank - 2] = 0;
       // 进位
       updateOutIndexByCarry(outIndex, curUbFactor, rank - 3);
   }

   __aicore__ inline void DoCopyInAxisD(
       const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
   {
       // TODO: Implement D axis copy logic
       // This is a placeholder for the D dimension in NDHWC format
   }

   __aicore__ inline void DoCopyInAxisN(
       const LocalTensor<T>& src, uint64_t* outIndex, uint64_t* inIndex, uint32_t& ubAxisInCopyNum, uint32_t idx)
   {
       // TODO: Implement N axis copy logic
       // This is a placeholder for the N dimension
   }

   __aicore__ inline void updateOutIndexByCarry(uint64_t* outIndex, uint32_t curUbFactor, uint32_t axis)
   {
       outIndex[axis] += curUbFactor;
       while (axis < rank_ && tdPtr_->input.outShape[axis] > 0 && outIndex[axis] >= tdPtr_->input.outShape[axis]) {
           outIndex[axis] = 0;
           if (axis > 0) {
               axis--;
               outIndex[axis] += 1;
           } else {
               break;
           }
       }
   }

   __aicore__ inline void CopyOut(const LocalTensor<T>& src, const uint64_t* outIndex, uint32_t ubAxisOutCopyNum)
   {
       uint64_t outAddr = 0;
       for (uint32_t i = 0; i < rank_; i++) {
           outAddr += outIndex[i] * outStride_[i];
       }
       uint32_t copyOutNum = ubAxisOutCopyNum * outStride_[ubAxis_];
       DataCopyExtParams copyOutParams;
       copyOutParams.blockCount = 1;
       copyOutParams.blockLen = copyOutNum * sizeof(T);
       copyOutParams.srcStride = 0;
       copyOutParams.dstStride = 0;
       DataCopyPad(outputGm_[outAddr], src[0], copyOutParams);
   }

   template <HardEvent EVENT>
   __aicore__ inline void SetEvent()
   {
       TEventID eventId = GetTPipePtr()->FetchEventID(EVENT);
       SetFlag<EVENT>(eventId);
       WaitFlag<EVENT>(eventId);
   }
};
} // namespace B2SND

#endif // BATCH_TO_SPACE_LARGEC_H