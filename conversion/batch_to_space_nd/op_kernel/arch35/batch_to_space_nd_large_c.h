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
template <typename T>
class BatchToSpaceLargeC {
private:
    TPipe* pipe_ = nullptr;
    const B2SNDLargeCTilingData* tdPtr_ = nullptr;
    GlobalTensor<T> inputGm_;
    GlobalTensor<T> outputGm_;
    TBuf<TPosition::VECCALC> inQueue_;

    uint32_t blockIdx_{0};
    uint32_t rank_{0};
    uint32_t blockShapeSize_{0};
    uint64_t blockShapeProduct_{1};
    uint8_t ubAxis_{0};
    uint32_t ubFactor_{0};
    int32_t outputTileSize_{0};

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
        outputTileSize_ = tdPtr_->outputBufferSize / BUFFER_NUM;
        pipe_->InitBuffer(inQueue_, tdPtr_->outputBufferSize);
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

        LocalTensor<T> input = inQueue_.Get<T>();

        uint32_t endIdx = (blockIdx_ + 1L) * tdPtr_->perCoreCount;
        endIdx = endIdx < tdPtr_->totalCount ? endIdx : tdPtr_->totalCount;

        if (ubAxis_ == rank_ - 3) { // 切H
            DoCopyInAxisH(src, outIndex, inIndex, tdPtr_->input.outShape[ubAxis_]);
        }

//        for (uint32_t idx = startIdx; idx < endIdx; idx++) {
//            uint64_t outIndex[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
//            uint64_t inIndex[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
//
//            CalculateOutIndex(idx, outIndex);
//
//            uint32_t ubAxisOutCopyNum =
//                (outIndex[ubAxis_] + ubFactor_ > tdPtr_->input.outShape[ubAxis_]) ? ubTailFactor : ubFactor_;
//            uint32_t ubAxisInCopyNum = ubAxisOutCopyNum;
//
//            LocalTensor<T> srcLocal = input[((idx - startIdx) & (BUFFER_NUM - 1)) * outputTileSize_ / sizeof(T)];
//            // CopyIn
//            CopyIn(srcLocal, outIndex, inIndex, ubAxisInCopyNum);
//            SetEvent<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
//            // CopyOut
//            CopyOut(srcLocal, outIndex, ubAxisOutCopyNum);
//            SetEvent<HardEvent::MTE3_V>(HardEvent::MTE3_V);
//        }
    }

private:
    __aicore__ inline void CalculateOutIndex(uint32_t curIdx, uint64_t* outIndex)
    {
        for (uint8_t i = ubAxis_; i >= 0; i--) {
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

    __aicore__ inline void Conver2InIndex(const uint64_t* outIndex, uint64_t* inIndex)
    {
        // // get outIdx
        // uint64_t outIdx = 0;
        // for (uint32_t i = 0; i < rank_; i++) {
        //     uint64_t revertOutIndex = outIndex[i]; // outIndex后面用，别直接修改
        //     if (i != 0) {
        //         revertOutIndex += tdPtr_->input.crops[i - 1][0];
        //     }
        //     outIdx += revertOutIndex * tdPtr_->input.outStride[i];
        // }

        // transalate  outIndex to inIndex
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
        const LocalTensor<T>& src, const uint64_t* outIndex, uint64_t* inIndex, uint32_t ubAxisInCopyNum)
    {
        // 计算本次要拷贝的C（假设为NDHWC，blockShape最大为3）
        if (ubAxis_ == rank_ - 1) { // 切C
            // C轴被切分
            DoCopyInAxisC(src, outIndex, inIndex, ubAxisInCopyNum);
        } else if (ubAxis_ == rank_ - 2) { // 切w
            // 拷贝ubAxisInCopyNum个C，即 outIndex、outIndex[-2]+1...outIndex[-2]+ubAxisInCopyNum-1
            DoCopyInAxisW(src, outIndex, inIndex, ubAxisInCopyNum);
        } else if (ubAxis_ == rank_ - 3) { // 切H
            DoCopyInAxisH(src, outIndex, inIndex, ubAxisInCopyNum);
        } else if (ubAxis_ == rank_ - 4) { // 切D
            //
        }
    }

    __aicore__ inline void DoCopyInAxisC(
        const LocalTensor<T>& src, const uint64_t* outIndex, uint64_t* inIndex, uint32_t ubAxisInCopyNum)
    {
        Conver2InIndex(outIndex, inIndex);

        uint64_t inAddr = 0;
        for (uint8_t i = 0; i < rank_; i++) {
            inAddr += inIndex[i] * inStride_[i];
        }
        DataCopyExtParams copyInParams;
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        copyInParams.blockCount = 1;
        copyInParams.blockLen = ubAxisInCopyNum * sizeof(T); // 此时stride为1
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(src, inputGm_[inAddr], copyInParams, padParams);
    }

    __aicore__ inline void DoCopyInAxisW(
        const LocalTensor<T>& src, const uint64_t* outIndex, uint64_t* inIndex, uint32_t ubAxisInCopyNum)
    {
        Conver2InIndex(outIndex, inIndex);

        uint64_t inAddr = 0;
        for (uint8_t i = 0; i < rank_; i++) {
            inAddr += inIndex[i] * inStride_[i];
        }

        uint32_t strideC = inIndex[rank_ - 1];
        DataCopyExtParams copyInParams;
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        copyInParams.blockCount = 1;
        copyInParams.blockLen = strideC * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;

        for (uint32_t i = 0; i < ubAxisInCopyNum; i++) {
            uint64_t outIndexW[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            uint64_t inIndexW[MAX_INPUT_RANK] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            for (int j = 0; j < MAX_INPUT_RANK; j++) {
                outIndexW[j] = outIndex[j];
            }
            outIndexW[rank_ - 2] = j; // W坐标递增
            Conver2InIndex(outIndexW, inIndexW);

            // copy every?
            DataCopyPad(src[i * strideC], inputGm_[inAddr + i * strideC], copyInParams, padParams);
        }
    }

    __aicore__ inline void DoCopyInAxisH(const LocalTensor<T>& src, const uint64_t* outIndex, uint64_t* inIndex, uint32_t ubAxisInCopyNum)
    {
        Conver2InIndex(outIndex, inIndex);
        uint32_t cropHtop = tdPtr_->input.crops[blockShapeSize_ - 2][0];
        uint32_t cropHbottom = tdPtr_->input.crops[blockShapeSize_ - 2][1];
        uint32_t BSH=tdPtr_->input.blockShape[blockShapeSize_ - 2];
        uint32_t H = tdPtr_->input.inShape[rank_ - 3];
        uint32_t W = tdPtr_->input.inShape[rank_ - 2];
        //如果头块有crop，头块单独搬运，idx = startIdx
        if (cropHtop!=0) {
            CopyHead(src, outIndex, inIndex, BSH - cropHtop, ubAxisInCopyNum);
            outIndex[rank - 3] += BSH - cropHtop;
        }
        // 中间块搬运, 按BSH为一块的长度，循环搬运,循环次数H*BSH- Ops::Base::CeilDiv(cropHtop,BSH)-Ops::Base::CeilDiv(cropHbottom,BSH)/ubAxisInCopyNum ，注意更新H轴 outIndex[rank - 3]？  idx += H*BSH- Ops::Base::CeilDiv(cropHtop,BSH)-Ops::Base::CeilDiv(cropHbottom,BSH)/ubAxisInCopyNum
        if ( H*BSH- Ops::Base::CeilDiv(cropHtop,BSH)-Ops::Base::CeilDiv(cropHbottom,BSH) > 0) {
            DoCopyInAxisHNoCrop(
                src, outIndex, inIndex,
                H * BSH - Ops::Base::CeilDiv(cropHtop, BSH) - Ops::Base::CeilDiv(cropHbottom, BSH), ubAxisInCopyNum);
        }

        //如果尾部有crop，尾块单独搬运,至此。
        if (cropHbottom!=0) {
            //  CopyTail 和CopyHead 应该是调一样的方法 idx = endIdx;
            CopyTail(src, outIndex, inIndex, BSH-cropHbottom % BSH, ubAxisInCopyNum);
        }
    }

    __aicore__ inline void DoCopyInAxisHNoCrop(const LocalTensor<T>& src, const uint64_t* outIndex, uint64_t* inIndex, uint32_t ubAxisInCopyNum) {

        Conver2InIndex(outIndex, inIndex);
        //w方向有crop
        int cropLeft = tdPtr_->input.crops[blockShapeSize_ - 1][0];
        int cropRight = tdPtr_->input.crops[blockShapeSize_ - 1][1];
        if(cropLeft!=0) {
            //处理左边边界 类似H方向计算 调用datacopyPad api接口
            DoCopyInAxisHWithWCrop();
        }
        DoCopyInAxisHWithWNoCrop();
        if(cropRight!=0) {
            //处理右边边界 类似H方向计算 调用datacopyPad api接口
            DoCopyInAxisHWithWCrop();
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
    __aicore__ inline void SetEvent(HardEvent evt)
    {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
        SetFlag<EVENT>(eventId);
        WaitFlag<EVENT>(eventId);
    }
};
} // namespace B2SND

#endif // BATCH_TO_SPACE_LARGEC_H
