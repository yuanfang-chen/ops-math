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
 * \file reduce_tensor_move.h
 * \brief reduce tensor move kernel
 */

#ifndef REDUCE_TENSOR_MOVE_H
#define REDUCE_TENSOR_MOVE_H

namespace ReduceOpTmpl
{
using namespace AscendC;

template <typename T>
class ReduceTensorMove
{
public:
    __aicore__ inline ReduceTensorMove(const ReduceOpTilingData* tilingData, GlobalTensor<uint8_t>* input,
                                       GlobalTensor<uint8_t>* output, TPipe* pipeIn)
    {
        tiling_ = tilingData;
        input_ = input;
        output_ = output;
        pipeIn->InitBuffer(vecQue_, BUFFER_NUM, tiling_->basicBlock);
    };

    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessPerCore();

private:
    GlobalTensor<uint8_t>* input_;
    GlobalTensor<uint8_t>* output_;
    constexpr static int32_t BUFFER_NUM = 2;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM> vecQue_;

    const ReduceOpTilingData* tiling_;
    int64_t tailLoopLen_ = 0;
    int64_t addrOffset_ = 0;

    uint64_t loopStartIdx_ = 0;
    uint64_t loopEndIdx_ = 0;

    DataCopyPadExtParams<T> padParams_{false, 0, 0, 0};
    DataCopyExtParams copyOutParams_{1, 0, 0, 0, 0};
};

template <typename T>
__aicore__ inline void ReduceTensorMove<T>::Process()
{
    int64_t blockIdx = GetBlockIdx();
    loopStartIdx_ = blockIdx * tiling_->factorACntPerCore;
    loopEndIdx_ = loopStartIdx_ + tiling_->factorACntPerCore;
    if (unlikely(loopEndIdx_ > tiling_->factorATotalCnt)) {
        loopEndIdx_ = tiling_->factorATotalCnt;
    }

    tailLoopLen_ = tiling_->outSize % tiling_->ubFactorA;
    ProcessPerCore();
}

template <typename T>
__aicore__ inline void ReduceTensorMove<T>::ProcessPerCore()
{
    GlobalTensor<T> inputGM;
    inputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input_[0].GetPhyAddr(0)));
    GlobalTensor<T> outputGM;
    outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output_[0].GetPhyAddr(0)));
    int64_t copyElementNum = tiling_->ubFactorA;
    for (int64_t loopIdx = loopStartIdx_; loopIdx < loopEndIdx_; loopIdx++) {
        if (loopIdx == tiling_->factorATotalCnt - 1 && tailLoopLen_ != 0) {
            copyElementNum = tailLoopLen_;
        }

        auto bindLocalIn = vecQue_.AllocTensor<T>();
        copyOutParams_.blockLen = copyElementNum * sizeof(T);
        DataCopyPad(bindLocalIn, inputGM[loopIdx * tiling_->ubFactorA], copyOutParams_, padParams_);
        vecQue_.EnQue(bindLocalIn);

        auto bindLocalOut = vecQue_.DeQue<T>();
        DataCopyPad(outputGM[loopIdx * tiling_->ubFactorA], bindLocalOut, copyOutParams_);

        vecQue_.FreeTensor(bindLocalOut);
    }
}

}  // namespace ReduceOpTmpl
 
#endif  // REDUCE_TENSOR_MOVE_H