#ifndef KERNEL_TRANSPOSE_TRANSDATA_5HD_H_
#define KERNEL_TRANSPOSE_TRANSDATA_5HD_H_

#include <type_traits>

#include "op_kernel/platform_util.h"
#include "transpose_base.h"
#include "transpose_transdata_5hd.h"


//kernel 测需要的tiling参数

// 核数usedCoreNum
// availableUbSize
// 主核
//转置r方向的长度 主块ub rMainCoreUbFactor，尾块ub rMainCoreTailUbFactor
//转置c方向的长度，主块ub cMainCoreUbFactor， 尾块ub cMainCoreTailUbFactor
//compte 次数mainCoreComputeLoopCount, ub分几块compte次数就是多少
//尾核
//转置r方向的长度 主块ub rTailCoreUbFactor，尾块ub rTailCoreTailUbFactor
//转置c方向的长度 主块ub cTailCoreUbFactor 尾块ub, cTailCoreTailUbFactor
//compte 次数tailCoreComputeLoopCount

namespace Transpose {
using namespace AscendC;

template <typename T>
class KernelTransDataTo5HDNRC {
public:
    __aicore__ inline KernelTransDataTo5HDNRC(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TransposeVCONVTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();
private:
    __aicore__ inline void CopyIn(int process, int nIdx);
    __aicore__ inline void Compute(int process, int nIdx);
    __aicore__ inline void CopyOut(int process, int nIdx);
private:
    const TransposeVCONVTilingData* tiling_ = nullptr;
    TQue<TPosition::VECIN, 1> inQueueSrc;
    TQue<TPosition::VECOUT, 1> outQueueDst;
    GlobalTensor<T> srcGlobal, dstGlobal;
    int64_t loopCount = 0;
    int64_t nLoopCount = 0;
};

template <typename T>
__aicore__ inline void KernelTransDataTo5HDNRC<T>::Init(GM_ADDR x, GM_ADDR y, const TransposeVCONVTilingData* tilingData, TPipe* pipe)
{   
    tiling_ = tilingData;
    blockIdx_ = GetBlockIdx();
    srcGlobal.SetGlobalBuffer((__gm__ T*)x);
    dstGlobal.SetGlobalBuffer((__gm__ T*)y);pipe->InitBuffer(inQueueSrc, BUFFER_NUM, tiling_->availableUbSize);//db
    pipe->InitBuffer(outQueueDst, BUFFER_NUM, tiling_->availableUbSize);
    loopCount = (blockIdx_ < tiling_->wholeBlockDim) ? tiling_->mainCoreComputeLoopCount : tiling_->tailCoreComputeLoopCount;
    nLoopCount = (blockIdx_ < tiling_->wholeBlockDim) ? tiling_->nBlockFactor : nBlockTailFactor;
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HDNRC<T>::CopyIn(int process, int nIdx)
{
    //local Tensor
    LocalTensor<T> srcLocal = inQueueSrc.AllocTensor<T>();
    //copy in gm --> ub
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams Params;

    if (tiling_->moveFlag) {
        // c全载，可以连续搬运
        Params.blockCount = 1;
        Params.srcStride = 0;
        Params.dstStride = 0;
        if (isNSplit) { //n分核
            if (blockIdx_ < tiling_->wholeBlockDim) {
                if (process < loopCount -1) {
                    params.blockLen = tiling_->rMainCoreUbFactor * tiling_->cLen * sizeof(T);
                } else {
                    params.blockLen = (tiling_->rLen - process * tiling_->rMainCoreUbFactor) * tiling_->cLen * sizeof(T);
                }
            } else {
                if (process < loopCount - 1) {
                    params.blockLen = tiling_->rTailCoreUbFactor * tiling_->cLen * sizeof(T);
                } else {
                    params.blockLen = (tiling_->rLen - process * tiling_->rMainCoreUbFactor) * tiling_->cLen * sizeof(T);
                }
            }
        }
        
    }

    uint64_t coreOffset = tiling_->rLen * tiling_->cLen * tiling_->nBlockFactor * blockIdx_;
    uint64_t gmoffset = (loopCount * nIdx + process) * tiling_->rLen * tiling_->cLen;
    DataCopyPad(srcLocal, srcGlobal[gmOffset + coreOffset], Params, padParams);
    inQueueSrc.EnQue(srcLocal);
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HDNRC<T>::Compute(int process, int nIdx)
{
    if (blockIdx_ < tiling_->wholeBlockDim) {
        //主核
        if (process < loopCount - 1) {
            //主ub
            if (tiling_->rMainCoreUbFactor >= tiling_->tiling_->cMainCoreUbFactor) {
                KernelTransDataTo5HD::ComputeRConv(tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->cMainCoreUbAlignFactor);
            } else {
                KernelTransDataTo5HD::ComputeCConv(tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->rMainCoreUbAlignFactor);
            }    
        } else {
            //尾ub
            if (tiling_->rMainCoreTailUbFactor >= tiling_->cMainCoreTailUbFactor) {
                ////printf("111");
                KernelTransDataTo5HD::ComputeRConv(tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor, tiling_->cMainCoreTailUbAlignFactor);
            } else {
                //printf("222");
                KernelTransDataTo5HD::ComputeCConv(tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor, tiling_->rMainCoreTailUbAlignFactor);
            }
        }
    } else {
        //尾核
        if (process < loopCount - 1) {
            //主ub
            if (tiling_->rTailCoreUbFactor >= tiling_->cTailCoreUbFactor) {
                KernelTransDataTo5HD::ComputeRConv(tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->cTailCoreUbAlignFactor);
            } else {
                KernelTransDataTo5HD::ComputeCConv(tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->rTailCoreUbAlignFactor);
            }
        } else {
            //尾ub
            if (tiling_->rTailCoreTailUbFactor >= tiling_->cTailCoreTailUbFactor) {
                KernelTransDataTo5HD::ComputeRConv(tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor, tiling_->cTailCoreTailUbAlignFactor);
            } else {
                KernelTransDataTo5HD::ComputeCConv(tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor, tiling_->rTailCoreTailUbAlignFactor);
            }
        }
    }
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HDNRC<T>::CopyOut(int process, int nIdx)
{
    LocalTensor<T> dstLocal = outQueueDst.DeQue<T>();
    DataCopyExtParams params;
    if (tiling_->moveFlag) {
        // c全载 // r 16对齐的话才可以连续搬出
        if (tiling->rLen % tiling_->rTransElem == 0 && !tiling_->isRCSplit) {
            //对齐，连续搬出
            if (blockIdx_ < tiling_->wholeBlockDim) {
                //主核
                if (process < loopCount - 1) {
                    // 主ub
                    params.blockCount = 1;
                    params.blockLen =  tiling_->cLen * tiling_->rMainCoreUbFactor * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = 0;

                } else {
                    //尾 ub
                    params.blockCount = 1;
                    params.blockLen =  tiling_->cLen * tiling_->rMainCoreTailUbFactor * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = 0;
                }
            } else {
                //尾核
                if (process < loopCount - 1) {
                    // 主ub
                    params.blockCount = 1;
                    params.blockLen =  tiling_->cLen * tiling_->rTailCoreUbFactor * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = 0;

                } else {
                    //尾 ub
                    params.blockCount = 1;
                    params.blockLen =  tiling_->cLen * tiling_->rTailCoreTailUbFactor * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = 0;
                }
            }
        }
    }
    
    int64_t coreOffset = blockIdx_ * tiling_.nBlockFactor * tiling_->rLen * tiling_->cLen;
    int64_t gmOffset = (loopCount * nIdx + process) * tiling_->rMainCoreUbFactor * tiling_->cLen;
    DataCopyPad(dstGlobal[coreOffset + gmOffset], dstLocal, params);
    outQueueDst.FreeTensor(dstLocal);
}


template <typename T>
__aicore__ inline void KernelTransDataTo5HDNRC<T>::Process()
{
    
    for (int nIdx = 0; nIdx < nLoopCount; nIdx++) {
        for (int i = 0; i < loopCount; i++) {
            CopyIn(i, nIdx);
            Compute(i, nIdx);
            CopyOut(i, nIdx);
        }
    }  
}
}
#endif
