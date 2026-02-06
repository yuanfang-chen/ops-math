#ifndef KERNEL_TRANSPOSE_TRANSDATA_5HD_NRC_H_
#define KERNEL_TRANSPOSE_TRANSDATA_5HD_NRC_H_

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
    __aicore__ inline void ComputeRConv(int r, int c, int cAlign);
    __aicore__ inline void ComputeCConv(int r, int c, int rAlign);
    __aicore__ inline void CopyOut(int process, int nIdx);
private:
    const TransposeVCONVTilingData* tiling_ = nullptr;
    TQue<TPosition::VECIN, 1> inQueueSrc;
    TQue<TPosition::VECOUT, 1> outQueueDst;
    GlobalTensor<T> srcGlobal, dstGlobal;
    int64_t blockIdx_ = 0;
    int64_t loopCount = 0;
    int64_t nLoopCount = 0;
};

template <typename T>
__aicore__ inline void KernelTransDataTo5HDNRC<T>::Init(GM_ADDR x, GM_ADDR y, const TransposeVCONVTilingData* tilingData, TPipe* pipe)
{   
    tiling_ = tilingData;
    blockIdx_ = GetBlockIdx();
    srcGlobal.SetGlobalBuffer((__gm__ T*)x);
    dstGlobal.SetGlobalBuffer((__gm__ T*)y);
    pipe->InitBuffer(inQueueSrc, BUFFER_NUM, tiling_->availableUbSize);//db
    pipe->InitBuffer(outQueueDst, BUFFER_NUM, tiling_->availableUbSize);
    loopCount = (blockIdx_ < tiling_->wholeBlockDim) ? tiling_->mainCoreComputeLoopCount : tiling_->tailCoreComputeLoopCount;
    nLoopCount = (blockIdx_ < tiling_->wholeBlockDim) ? tiling_->nBlockFactor : tiling_->nBlockTailFactor;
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
        if (tiling_->isNSplit) { //n分核
            if (blockIdx_ < tiling_->wholeBlockDim) {
                if (process < loopCount -1) {
                    Params.blockLen = tiling_->rMainCoreUbFactor * tiling_->cLen * sizeof(T);
                } else {
                    Params.blockLen = (tiling_->rLen - process * tiling_->rMainCoreUbFactor) * tiling_->cLen * sizeof(T);
                }
            } else {
                if (process < loopCount - 1) {
                    Params.blockLen = tiling_->rTailCoreUbFactor * tiling_->cLen * sizeof(T);
                } else {
                    Params.blockLen = (tiling_->rLen - process * tiling_->rMainCoreUbFactor) * tiling_->cLen * sizeof(T);
                }
            }
            uint64_t coreOffset = tiling_->rLen * tiling_->cLen * tiling_->nBlockFactor * blockIdx_;
            uint64_t gmOffset = (loopCount * nIdx + process) * tiling_->rLen * tiling_->cLen;
            DataCopyPad(srcLocal, srcGlobal[gmOffset + coreOffset], Params, padParams);
        } else if (tiling_->isRSplit) {
            // c ub全载，n小，r用来分核
            if (blockIdx_ < tiling_->wholeBlockDim) {
                if (process < loopCount - 1) {
                    Params.blockLen = tiling_->rMainCoreUbFactor * tiling_->cLen * sizeof(T);
                } else {
                    Params.blockLen = (tiling_->rBlockFactor - process * tiling_->rMainCoreUbFactor) * tiling_->cLen * sizeof(T);
                }
            // } else if (blockIdx_ < tiling_->tailBlockDim - 1) {
                } else if (blockIdx_ < tiling_->usedCoreNum - 1) {
                if (process < loopCount - 1) {
                    Params.blockLen = tiling_->rTailCoreUbFactor * tiling_->cLen * sizeof(T);
                } else {
                    Params.blockLen = (tiling_->rBlockTailFactor - process * tiling_->rTailCoreUbFactor) * tiling_->cLen * sizeof(T);
                }
            } else {
                //last core
                if (process < loopCount - 1){
                    Params.blockLen = tiling_->rTailCoreUbFactor * tiling_->cLen * sizeof(T);
                } else {
                    //最后一个核最后一个ub
                    Params.blockLen = (tiling_->rLen - tiling_->wholeBlockDim * tiling_->rMainCoreUbFactor - (tiling_->tailBlockDim - 1) * tiling_->rTailCoreUbFactor) * tiling_->cLen * sizeof(T);
                }
            }
            // uint64_t coreOffset = ((blockIdx_ < tiling_->wholeBlockDim) ? tiling_->rBlockFactor : tiling_->rBlockTailFactor) * tiling_->cLen * blockIdx_ + process * tiling_->rMainCoreUbFactor;
            uint64_t coreOffset = 0;
            if (blockIdx_ < tiling_->wholeBlockDim) {
                coreOffset = blockIdx_ * tiling_->rBlockFactor * tiling_->cLen + process * tiling_->rMainCoreUbFactor * tiling_->cLen;
            } else{
                coreOffset = tiling_->wholeBlockDim * tiling_->rBlockFactor * tiling_->cLen + (blockIdx_ - tiling_->wholeBlockDim) * tiling_->rBlockTailFactor * tiling_->cLen + process * tiling_->rTailCoreUbFactor * tiling_->cLen;
            }
            uint64_t gmOffset = nIdx * tiling_->rLen * tiling_->cLen;
            DataCopyPad(srcLocal, srcGlobal[gmOffset + coreOffset], Params, padParams);
        } else if (tiling_->isNRSplit) {
            //nr分核, c全载
            if (blockIdx_ < tiling_->usedCoreNum) {
                if (process < loopCount - 1) {
                    Params.blockLen = tiling_->rMainCoreUbFactor * tiling_->cLen * sizeof(T);
                } else {
                    Params.blockLen = (tiling_->nrBlockFactor - process * tiling_->rMainCoreUbFactor) * tiling_->cLen * sizeof(T);
                }
            } else {
                if (process < loopCount - 1) {
                    Params.blockLen = tiling_->rTailCoreUbFactor * tiling_->cLen * sizeof(T);
                } else {
                    Params.blockLen = ((tiling_->nLen * tiling_->cLen - blockIdx_ * tiling_->nrBlockFactor) - process * tiling_->rTailCoreUbFactor) * sizeof(T);
                }
            }
            uint64_t coreOffset = blockIdx_ * tiling_->nrBlockFactor * tiling_->cLen;
            uint64_t gmOffset = process * (blockIdx_ < tiling_->usedCoreNum ? tiling_->rMainCoreUbFactor : tiling_->rTailCoreUbFactor);
            DataCopyPad(srcLocal, srcGlobal[gmOffset + coreOffset], Params, padParams);
        }
    }
    inQueueSrc.EnQue(srcLocal);
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HDNRC<T>::ComputeRConv(int r, int c, int cAlign)
{
    //r >= c
    //printf("ComputeRconv, r is %d, c is %d, cAlign is %d", r, c, cAlign);
    LocalTensor<T> srcLocal = inQueueSrc.DeQue<T>();
    LocalTensor<T> dstLocal = outQueueDst.AllocTensor<T>();

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    transDataParams.repeatTimes = r / tiling_->rTransElem;
    transDataParams.dstRepStride = 1; //单位是 block
    transDataParams.srcRepStride = cAlign * tiling_->cTransElem;

    
    // TransDataTo5HD times
    for (int j = 0; j < cAlign; j++) {
        LocalTensor<T> srcLocalList[16];
        for (int i = 0; i < 16; i++) {
            srcLocalList[i] = srcLocal[i * c + j * tiling_->cTransElem];
        }
        
        LocalTensor<T> dstLocalList[16];
        for (int i = 0; i < 16; i++) {
            dstLocalList[i] = dstLocal[i * r + j * tiling_->cTransElem * r];
        }
        TransDataTo5HD(dstLocalList, srcLocalList, transDataParams);
    }
    outQueueDst.EnQue<T>(dstLocal);
    inQueueSrc.FreeTensor(srcLocal);
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HDNRC<T>::ComputeCConv(int r, int c, int rAlign)
{
    //printf("ComputeCConv r is %d, c is %d, rAlign is %d", r, c, rAlign);
    LocalTensor<T> srcLocal = inQueueSrc.DeQue<T>();
    LocalTensor<T> dstLocal = outQueueDst.AllocTensor<T>();

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    transDataParams.repeatTimes = c / tiling_->cTransElem;
    transDataParams.dstRepStride = rAlign * tiling_->rTransElem;
    transDataParams.srcRepStride = 1;

    
    // TransDataTo5HD times
    for (int j = 0; j < rAlign; j++) {
        LocalTensor<T> srcLocalList[16];
        for (int i = 0; i < 16; i++) {
            srcLocalList[i] = srcLocal[i * c + j * tiling_->rTransElem * c];
        }
        
        LocalTensor<T> dstLocalList[16];
        for (int i = 0; i < 16; i++) {
            dstLocalList[i] = dstLocal[rAlign * 16 * i + j * 16];
        }
        TransDataTo5HD(dstLocalList, srcLocalList, transDataParams);
    }
    outQueueDst.EnQue<T>(dstLocal);
    inQueueSrc.FreeTensor(srcLocal);
}


template <typename T>
__aicore__ inline void KernelTransDataTo5HDNRC<T>::Compute(int process, int nIdx)
{
    if (blockIdx_ < tiling_->wholeBlockDim) {
        //主核
        if (process < loopCount - 1) {
            //主ub
            if (tiling_->rMainCoreUbFactor >= tiling_->cMainCoreUbFactor) {
                KernelTransDataTo5HDNRC::ComputeRConv(tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->cMainCoreUbAlignFactor);
            } else {
                KernelTransDataTo5HDNRC::ComputeCConv(tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->rMainCoreUbAlignFactor);
            }    
        } else {
            //尾ub
            if (tiling_->rMainCoreTailUbFactor >= tiling_->cMainCoreTailUbFactor) {
                ////printf("111");
                KernelTransDataTo5HDNRC::ComputeRConv(tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor, tiling_->cMainCoreTailUbAlignFactor);
            } else {
                //printf("222");
                KernelTransDataTo5HDNRC::ComputeCConv(tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor, tiling_->rMainCoreTailUbAlignFactor);
            }
        }
    } else {
        //尾核
        if (process < loopCount - 1) {
            //主ub
            if (tiling_->rTailCoreUbFactor >= tiling_->cTailCoreUbFactor) {
                KernelTransDataTo5HDNRC::ComputeRConv(tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->cTailCoreUbAlignFactor);
            } else {
                KernelTransDataTo5HDNRC::ComputeCConv(tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->rTailCoreUbAlignFactor);
            }
        } else {
            //尾ub
            if (tiling_->rTailCoreTailUbFactor >= tiling_->cTailCoreTailUbFactor) {
                KernelTransDataTo5HDNRC::ComputeRConv(tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor, tiling_->cTailCoreTailUbAlignFactor);
            } else {
                KernelTransDataTo5HDNRC::ComputeCConv(tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor, tiling_->rTailCoreTailUbAlignFactor);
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
        if (tiling_->rLen % tiling_->rTransElem == 0 && !tiling_->isRSplit) {
            // c全载 // r全载并且 16对齐的话才可以连续搬出
            //对齐，连续搬出
            params.blockCount = 1;
            params.srcStride = 0;
            params.dstStride = 0;
            if (blockIdx_ < tiling_->wholeBlockDim) {
                //主核
                if (process < loopCount - 1) {
                    // 主ub
                    params.blockLen =  tiling_->cLen * tiling_->rMainCoreUbFactor * sizeof(T);

                } else {
                    //尾 ub
                    params.blockLen =  tiling_->cLen * tiling_->rMainCoreTailUbFactor * sizeof(T);
                }
            } else {
                //尾核
                if (process < loopCount - 1) {
                    // 主ub
                    params.blockLen =  tiling_->cLen * tiling_->rTailCoreUbFactor * sizeof(T);

                } else {
                    //尾 ub
                    params.blockLen =  tiling_->cLen * tiling_->rTailCoreTailUbFactor * sizeof(T);
                    
                }
            }
            int64_t coreOffset = blockIdx_ * tiling_->nBlockFactor * tiling_->rLen * tiling_->cLen;
            int64_t gmOffset = (loopCount * nIdx + process) * tiling_->rMainCoreUbFactor * tiling_->cLen;
            DataCopyPad(dstGlobal[coreOffset + gmOffset], dstLocal, params);
        } else if (tiling_->isRSplit) {
            //r分核，cub 全载
            params.blockCount = tiling_->cLen;
            params.srcStride = 0;
            if (blockIdx_ < tiling_->wholeBlockDim) {
                if (process < loopCount - 1) {
                    params.blockLen = tiling_->rMainCoreUbFactor * sizeof(T);
                    params.dstStride = (tiling_->rLen - tiling_->rMainCoreUbFactor) * sizeof(T);
                } else {
                    params.blockLen = tiling_->rMainCoreTailUbFactor * sizeof(T);
                    params.dstStride = (tiling_->rLen - tiling_->rMainCoreTailUbFactor) * sizeof(T);
                } 
            } else {
                if (process < loopCount - 1) {
                    params.blockLen = tiling_->rTailCoreUbFactor * sizeof(T);
                    params.dstStride = (tiling_->rLen - tiling_->rTailCoreUbFactor) * sizeof(T);
                } else {
                    params.blockLen = tiling_->rTailCoreTailUbFactor * sizeof(T);
                    params.dstStride = (tiling_->rLen - tiling_->rTailCoreTailUbFactor) * sizeof(T);
                }
            }
            uint64_t coreOffset = 0;
            if (blockIdx_ < tiling_->wholeBlockDim) {
                coreOffset = blockIdx_ * tiling_->rBlockFactor + process * tiling_->rMainCoreUbFactor;
            } else{
                coreOffset = tiling_->wholeBlockDim * tiling_->rBlockFactor + (blockIdx_ - tiling_->wholeBlockDim) * tiling_->rBlockTailFactor + process * tiling_->rTailCoreUbFactor;
            }
            int64_t gmOffset = nIdx * tiling_->rLen * tiling_->cLen;
            DataCopyPad(dstGlobal[coreOffset + gmOffset], dstLocal, params);
        } else if (tiling_->isNRSplit) {
            //nn分核
            uint64_t init_num = 
        }
        
    }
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
