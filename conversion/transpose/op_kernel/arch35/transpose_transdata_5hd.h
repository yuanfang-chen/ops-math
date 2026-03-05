#ifndef KERNEL_TRANSPOSE_TRANSDATA_5HD_H_
#define KERNEL_TRANSPOSE_TRANSDATA_5HD_H_

#include <type_traits>

#include "op_kernel/platform_util.h"
#include "transpose_base.h"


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
class KernelTransDataTo5HD {
public:
    __aicore__ inline KernelTransDataTo5HD(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TransposeVCONVTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();
private:
    __aicore__ inline void SetCopyInParams(uint32_t process);
    __aicore__ inline void BaseCopyIn(uint32_t process);
    __aicore__ inline void UbProcess(uint32_t ubCount, uint32_t ubRFactor, uint32_t ubCFactor, uint32_t ubTailRFactor, uint32_t ubTailCFactor);
    __aicore__ inline void SetBasePocessData(uint32_t i, bool rSplit, bool rcSplit, uint32_t r, uint32_t c);
    __aicore__ inline void BaseProcess(uint32_t i, uint32_t r, uint32_t c, uint32_t rAlign, uint32_t cAlign);
    __aicore__ inline void BaseCompute(uint32_t r, uint32_t c, uint32_t rAlign, uint32_t cAlign);
    __aicore__ inline void ComputeRConv(int r, int c, int cAlign);
    __aicore__ inline void ComputeCConv(int r, int c, int rAlign);
    __aicore__ inline void SetCopyOutParams(uint32_t process);
    __aicore__ inline void BaseCopyOut(uint32_t process);
private:
    const TransposeVCONVTilingData* tiling_ = nullptr;
    TQue<TPosition::VECIN, 1> inQueueSrc;
    TQue<TPosition::VECOUT, 1> outQueueDst;
    GlobalTensor<T> srcGlobal, dstGlobal;
    int64_t fullCoreNum = 0;
    int64_t blockIdx_ = 0;
    uint64_t loopCount = 0;// 单核三步需要执行次数
    int64_t CopyInCoreOffset = 0;
    int64_t CopyOutCoreOffset = 0;
    int64_t gmOffset = 0;
    int64_t ubOffset = 0;
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams Params;
};

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::Init(GM_ADDR x, GM_ADDR y, const TransposeVCONVTilingData* tilingData, TPipe* pipe)
{   
    tiling_ = tilingData;
    blockIdx_ = GetBlockIdx();
    srcGlobal.SetGlobalBuffer((__gm__ T*)x);
    dstGlobal.SetGlobalBuffer((__gm__ T*)y);
    fullCoreNum = (tiling_->usedCoreNum - 1 <= 0) ? 1 : tiling_->usedCoreNum - 1;
    loopCount = (blockIdx_ <= fullCoreNum - 1) ? tiling_->mainCoreComputeLoopCount : tiling_->tailCoreComputeLoopCount;
    pipe->InitBuffer(inQueueSrc, BUFFER_NUM, tiling_->availableUbSize);//db
    pipe->InitBuffer(outQueueDst, BUFFER_NUM, tiling_->availableUbSize);
}


template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::ComputeRConv(int r, int c, int cAlign)
{
    //r >= c
    // printf("r is %d , c is %d , cAlign is %d", r, c, cAlign);
    LocalTensor<T> srcLocal = inQueueSrc.DeQue<T>();
    LocalTensor<T> dstLocal = outQueueDst.AllocTensor<T>();

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    transDataParams.repeatTimes = r / tiling_->rTransElem;
    transDataParams.dstRepStride = transDataParams.repeatTimes == 1 ? 0 : 1; //单位是 block
    transDataParams.srcRepStride = transDataParams.repeatTimes == 1 ? 0 : cAlign * tiling_->cTransElem;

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
__aicore__ inline void KernelTransDataTo5HD<T>::ComputeCConv(int r, int c, int rAlign)
{
    LocalTensor<T> srcLocal = inQueueSrc.DeQue<T>();
    LocalTensor<T> dstLocal = outQueueDst.AllocTensor<T>();

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    transDataParams.repeatTimes = c / tiling_->cTransElem;
    transDataParams.dstRepStride = transDataParams.repeatTimes == 1 ? 0 : rAlign * tiling_->rTransElem;
    transDataParams.srcRepStride = transDataParams.repeatTimes == 1 ? 0 : 1;

    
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
__aicore__ inline void KernelTransDataTo5HD<T>::Process()
{
    if (blockIdx_ >= tiling_->usedCoreNum) {
        return;
    }
    if (blockIdx_ < fullCoreNum) { // 主核
        if (tiling_->isRSplit) {
            if (tiling_->isRCSplit) {
                // r 分核，c分ub
                UbProcess(loopCount, tiling_->rUbSplitPara.MainCoreUbFactor, tiling_->cUbSplitPara.MainCoreUbFactor,
                          tiling_->rUbSplitPara.MainCoreTailUbFactor, tiling_->cUbSplitPara.MainCoreTailUbFactor);
            } else {
                // r分核，r分ub
                UbProcess(loopCount, tiling_->rUbSplitPara.MainCoreUbFactor, tiling_->cUbSplitPara.MainCoreUbFactor, tiling_->rUbSplitPara.MainCoreTailUbFactor, tiling_->cUbSplitPara.MainCoreTailUbFactor);
            }
        } else {
            // c 分核，c分ub
            UbProcess(loopCount, tiling_->rUbSplitPara.MainCoreUbFactor, tiling_->cUbSplitPara.MainCoreUbFactor, tiling_->rUbSplitPara.MainCoreTailUbFactor, tiling_->cUbSplitPara.MainCoreTailUbFactor); 
        }
    } else { // 尾核
        if (tiling_->isRSplit) {
            if (tiling_->isRCSplit) {
                // r 分核，c分ub
                UbProcess(loopCount, tiling_->rUbSplitPara.TailCoreUbFactor, tiling_->cUbSplitPara.TailCoreUbFactor, tiling_->rUbSplitPara.TailCoreTailUbFactor, tiling_->cUbSplitPara.TailCoreTailUbFactor);
            } else {
                // r分核，r分ub
                UbProcess(loopCount, tiling_->rUbSplitPara.TailCoreUbFactor, tiling_->cUbSplitPara.TailCoreUbFactor, tiling_->rUbSplitPara.TailCoreTailUbFactor, tiling_->cUbSplitPara.TailCoreTailUbFactor);
            }
        } else {
            // c 分核，c分ub
            UbProcess(loopCount, tiling_->rUbSplitPara.TailCoreUbFactor, tiling_->cUbSplitPara.TailCoreUbFactor, tiling_->rUbSplitPara.TailCoreTailUbFactor, tiling_->cUbSplitPara.TailCoreTailUbFactor); 
        }
    }
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::UbProcess(uint32_t ubCount, uint32_t ubRFactor, uint32_t ubCFactor, uint32_t ubTailRFactor, uint32_t ubTailCFactor) 
{
    if (blockIdx_ < fullCoreNum) {
        for (int i = 0; i < ubCount; i++) {
            if (i < ubCount - 1) {
                SetBasePocessData(i, tiling_->isRSplit, tiling_->isRCSplit, ubRFactor, ubCFactor);
                BaseProcess(i, ubRFactor, ubCFactor, tiling_->rUbSplitPara.MainCoreUbAlignFactor, tiling_->cUbSplitPara.MainCoreUbAlignFactor);
            } else {
                SetBasePocessData(i, tiling_->isRSplit, tiling_->isRCSplit, ubTailRFactor, ubTailCFactor);
                BaseProcess(i, ubTailRFactor, ubTailCFactor, tiling_->rUbSplitPara.MainCoreTailUbAlignFactor, tiling_->cUbSplitPara.MainCoreTailUbAlignFactor);
            }
        }
    } else {
        for (int i = 0; i < ubCount; i++) {
            if (i < ubCount - 1) {
                SetBasePocessData(i, tiling_->isRSplit, tiling_->isRCSplit, ubRFactor, ubCFactor);
                BaseProcess(i, ubRFactor, ubCFactor, tiling_->rUbSplitPara.TailCoreUbAlignFactor, tiling_->cUbSplitPara.TailCoreUbAlignFactor);
            } else {
                SetBasePocessData(i, tiling_->isRSplit, tiling_->isRCSplit, ubTailRFactor, ubTailCFactor);
                BaseProcess(i, ubTailRFactor, ubTailCFactor, tiling_->rUbSplitPara.TailCoreTailUbAlignFactor, tiling_->cUbSplitPara.TailCoreTailUbAlignFactor);
            }
        }
    }
    
}


template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::SetBasePocessData(uint32_t i, bool rSplit, bool rcSplit, uint32_t r, uint32_t c) 
{
    // i 和 j 用来计算startOffest的, 需要知道自己在第几个R和第几个C
    // 计算本次转置所需的相关参数
    if (rSplit) {
        if (rcSplit) {
            CopyInCoreOffset = blockIdx_ * tiling_->cLen * tiling_->rSplitPara.BlockFactor;
            gmOffset = i * tiling_->cUbSplitPara.MainCoreUbFactor;
            CopyOutCoreOffset = blockIdx_ * tiling_->rUbSplitPara.MainCoreUbFactor;
            ubOffset = i * tiling_->rLen * tiling_->cUbSplitPara.MainCoreUbFactor;
        } else {
            CopyInCoreOffset = blockIdx_ * tiling_->cLen * tiling_->rSplitPara.BlockFactor;
            gmOffset = i * tiling_->rUbSplitPara.MainCoreUbFactor * tiling_->cLen;
            CopyOutCoreOffset = blockIdx_ * tiling_->rSplitPara.BlockFactor;
            ubOffset = i * tiling_->rUbSplitPara.MainCoreUbFactor;
        }
    } else {
        // c分核
        CopyInCoreOffset = blockIdx_ * tiling_->cSplitPara.BlockFactor;
        gmOffset = i * tiling_->cUbSplitPara.MainCoreUbFactor;
        CopyOutCoreOffset = blockIdx_ * tiling_->rLen * tiling_->cSplitPara.BlockFactor;
        ubOffset = i * tiling_->rLen * tiling_->cUbSplitPara.MainCoreUbFactor;
    }
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::BaseCopyIn(uint32_t i)
{
    //local Tensor
    LocalTensor<T> srcLocal = inQueueSrc.AllocTensor<T>();
    //copy in gm --> ub
    SetCopyInParams(i);
    DataCopyPad(srcLocal, srcGlobal[gmOffset + CopyInCoreOffset], Params, padParams);
    // if (blockIdx_ == 53) {
    //     for (int i = 0; i < 256; i++) {
    //         printf(" value is %f", srcLocal.GetValue(i));
    //     }
    // }
    
    inQueueSrc.EnQue(srcLocal);
} 

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::BaseCompute(uint32_t r, uint32_t c, uint32_t rAlign, uint32_t cAlign) {
    if (r >= c) {
        ComputeRConv(r, c, cAlign);
    } else {
        ComputeCConv(r, c, rAlign);
    }
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::BaseCopyOut(uint32_t process)
{
    LocalTensor<T> dstLocal = outQueueDst.DeQue<T>();
    // input_shape_size > availableUbSize 不可能是单核
    //r 分核，c ub全载对齐，可以连续搬入
    //c 分核，r ub全载，可以连续搬出
    // 连续搬出，只有单核可以连续搬出
    SetCopyOutParams(process);
    DataCopyPad(dstGlobal[CopyOutCoreOffset + ubOffset], dstLocal, Params);
    
    outQueueDst.FreeTensor(dstLocal);
}


template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::SetCopyInParams(uint32_t i)
{
    //copy in gm --> ub
    if (tiling_->isRSplit && !tiling_->isRCSplit) {
        if (tiling_->cLen % tiling_->cTransElem == 0) {//c对齐
            //一次搬入
            Params.blockCount = 1;
            Params.srcStride = 0;
            Params.dstStride = 0;
            if (blockIdx_ < fullCoreNum) {
                //主核
                if (i < loopCount - 1) {
                    // 主ub
                    Params.blockLen = tiling_->rUbSplitPara.MainCoreUbFactor * tiling_->cUbSplitPara.MainCoreUbFactor * sizeof(T);
                } else {
                    //尾ub
                    Params.blockLen = tiling_->rUbSplitPara.MainCoreTailUbFactor * tiling_->cUbSplitPara.MainCoreTailUbFactor * sizeof(T);
                }
            } else {
                // 尾核
                if (i < loopCount - 1) {
                    //主ub
                    Params.blockLen = tiling_->rUbSplitPara.TailCoreUbFactor * tiling_->cUbSplitPara.TailCoreUbFactor * sizeof(T);
                } else {
                    //尾ub
                    Params.blockLen = tiling_->rUbSplitPara.TailCoreTailUbFactor * tiling_->cUbSplitPara.TailCoreTailUbFactor * sizeof(T);
                }
            }
        } else { //c非对齐
            //需要多次搬入
            if (blockIdx_ < fullCoreNum) {
                // 主核
                if (i < loopCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rUbSplitPara.MainCoreUbFactor;
                } else {
                    //尾ub
                    Params.blockCount = tiling_->rUbSplitPara.MainCoreTailUbFactor;
                }
            } else {
                // 尾核
                if (i < loopCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rUbSplitPara.TailCoreUbFactor;
                } else {
                    //尾ub
                    Params.blockCount = tiling_->rUbSplitPara.TailCoreTailUbFactor;
                }
            }
            Params.blockLen = tiling_->cLen * sizeof(T);
            Params.srcStride = 0;
            Params.dstStride = 0;
        }
    } else {
        if (tiling_->isRCSplit) {
            //isRCSplit = true
            if (blockIdx_ < fullCoreNum) {
                // 主核
                if (i < loopCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rUbSplitPara.MainCoreUbFactor;
                    Params.blockLen = tiling_->cUbSplitPara.MainCoreUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cUbSplitPara.MainCoreUbFactor) * sizeof(T);
                } else {
                    //尾ub
                    Params.blockCount = tiling_->rUbSplitPara.MainCoreTailUbFactor;
                    Params.blockLen = (tiling_->cLen - i * tiling_->cUbSplitPara.MainCoreUbFactor) * sizeof(T);
                    Params.srcStride = (i * tiling_->cUbSplitPara.MainCoreUbFactor) * sizeof(T);
                }
            } else {
                //尾核
                if (i < loopCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rLen - blockIdx_ * tiling_->rSplitPara.BlockFactor;
                    Params.blockLen = tiling_->cUbSplitPara.TailCoreUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cUbSplitPara.TailCoreUbFactor) * sizeof(T);
                } else {
                    //尾ub
                    Params.blockCount = tiling_->rLen - blockIdx_ * tiling_->rSplitPara.BlockFactor;
                    Params.blockLen = (tiling_->cLen - i * tiling_->cUbSplitPara.TailCoreUbFactor) * sizeof(T);
                    Params.srcStride = (i * tiling_->cUbSplitPara.TailCoreUbFactor) * sizeof(T);
                }
            }
            Params.dstStride = 0;
        } else {
            ////非连续搬入
            if (blockIdx_ < fullCoreNum) {
                //主核
                if (i < loopCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rUbSplitPara.MainCoreUbFactor;
                    Params.blockLen = tiling_->cUbSplitPara.MainCoreUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cUbSplitPara.MainCoreUbFactor) * sizeof(T);
                } else {
                    //尾ub
                    Params.blockCount = tiling_->rUbSplitPara.MainCoreTailUbFactor;
                    Params.blockLen = tiling_->cUbSplitPara.MainCoreTailUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cUbSplitPara.MainCoreTailUbFactor) * sizeof(T);
                }
            } else {
                //尾核
                if (i < loopCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rUbSplitPara.TailCoreUbFactor;
                    Params.blockLen = tiling_->cUbSplitPara.TailCoreUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cUbSplitPara.TailCoreUbFactor) * sizeof(T);
                } else {
                    Params.blockCount = tiling_->rUbSplitPara.TailCoreTailUbFactor;
                    Params.blockLen = (tiling_->cLen - blockIdx_ * tiling_->cSplitPara.BlockFactor - i * tiling_->cUbSplitPara.TailCoreUbFactor) * sizeof(T);
                    // printf("Params.blockLen is %d", Params.blockLen);
                    Params.srcStride = (blockIdx_ * tiling_->cSplitPara.BlockFactor + i * tiling_->cUbSplitPara.TailCoreUbFactor) * sizeof(T);
                }
            }
            Params.dstStride = 0;
        }
    }
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::SetCopyOutParams(uint32_t process)
{
    if (tiling_->isRSplit && !tiling_->isRCSplit) {
        // r分核，c全载
        if (blockIdx_ < fullCoreNum) {
            //主核
            // 主ub
            // 循环次数 loopCount
            if (process < loopCount - 1) {
                //主ub
                Params.blockCount = tiling_->cLen;
                Params.blockLen =  tiling_->rUbSplitPara.MainCoreUbFactor * sizeof(T);
                Params.srcStride = 0;
                Params.dstStride = (tiling_->rLen - tiling_->rUbSplitPara.MainCoreUbFactor) * sizeof(T);
            } else {
                //尾ub
                Params.blockCount = tiling_->cLen;
                Params.blockLen =  tiling_->rUbSplitPara.MainCoreTailUbFactor * sizeof(T);
                Params.srcStride = 0;
                Params.dstStride = (tiling_->rLen - tiling_->rUbSplitPara.MainCoreTailUbFactor) * sizeof(T);
            }
        } else {
            //尾核
            //主ub
            // 循环次数 loopCount
            if (process < loopCount - 1) {
                //主ub
                Params.blockCount = tiling_->cLen;
                Params.blockLen =  tiling_->rUbSplitPara.TailCoreUbFactor * sizeof(T);
                Params.srcStride = 0;
                Params.dstStride = (tiling_->rLen - tiling_->rUbSplitPara.TailCoreUbFactor) * sizeof(T);
            } else {
                //尾ub
                Params.blockCount = tiling_->cLen;
                Params.blockLen = (tiling_->rLen - blockIdx_ * tiling_->rSplitPara.BlockFactor - process * tiling_->rUbSplitPara.TailCoreUbFactor) * sizeof(T);
                Params.srcStride = 0;
                Params.dstStride = (blockIdx_ * tiling_->rSplitPara.BlockFactor + process * tiling_->rUbSplitPara.TailCoreUbFactor) * sizeof(T);
            }
        }
    } else {
        if (tiling_->isRCSplit) {
            if (blockIdx_ < fullCoreNum) {
                //主核
                if (process < loopCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->cUbSplitPara.MainCoreUbFactor;
                    Params.blockLen = tiling_->rUbSplitPara.MainCoreUbFactor * sizeof(T);
                    Params.srcStride = 0;
                    Params.dstStride = (tiling_->rLen - tiling_->rUbSplitPara.MainCoreUbFactor) * sizeof(T);
                } else {
                    //尾ub
                    Params.blockCount = (tiling_->cLen - process * tiling_->cUbSplitPara.MainCoreUbFactor);
                    Params.blockLen = tiling_->rUbSplitPara.MainCoreTailUbFactor * sizeof(T);
                    Params.srcStride = 0;
                    Params.dstStride = (tiling_->rLen - tiling_->rUbSplitPara.MainCoreTailUbFactor) * sizeof(T);
                }
            } else {
                //尾核
                if (process < loopCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->cUbSplitPara.TailCoreUbFactor;
                    Params.blockLen = (tiling_->rLen - blockIdx_ * tiling_->rSplitPara.BlockFactor) * sizeof(T);
                    Params.srcStride = 0;
                    Params.dstStride = (blockIdx_ * tiling_->rSplitPara.BlockFactor) * sizeof(T);
                } else {
                    //尾ub
                    Params.blockCount = (tiling_->cLen - process * tiling_->cUbSplitPara.TailCoreUbFactor);
                    Params.blockLen = (tiling_->rLen - blockIdx_ * tiling_->rSplitPara.BlockFactor) * sizeof(T);
                    Params.srcStride = 0;
                    Params.dstStride = (blockIdx_ * tiling_->rSplitPara.BlockFactor) * sizeof(T);
                }
            }
        } else {
            // isCSplit =true
            if (blockIdx_ < fullCoreNum) {
                //主核
                // 主ub
                // 循环次数 loopCount
                if (process < loopCount - 1) {
                    //主ub
                    Params.blockCount = (tiling_->rLen % tiling_->rTransElem == 0) ? 1 : tiling_->cUbSplitPara.MainCoreUbFactor;
                    Params.blockLen =  (tiling_->rLen % tiling_->rTransElem == 0) ? tiling_->rUbSplitPara.MainCoreUbFactor * tiling_->cUbSplitPara.MainCoreUbFactor * sizeof(T) : tiling_->rLen * sizeof(T);

                    Params.srcStride = 0;
                    Params.dstStride = 0;//(tiling_->rLen - tiling_->rUbSplitPara.MainCoreUbFactor) * sizeof(T);
                } else {
                    //尾ub
                    Params.blockCount = (tiling_->rLen % tiling_->rTransElem == 0) ? 1 :tiling_->cUbSplitPara.MainCoreTailUbFactor;
                    Params.blockLen =  (tiling_->rLen % tiling_->rTransElem == 0) ? tiling_->rUbSplitPara.MainCoreTailUbFactor * tiling_->cUbSplitPara.MainCoreTailUbFactor * sizeof(T) : \
                                                            tiling_->rLen * sizeof(T);
                    Params.srcStride = 0;
                    Params.dstStride = 0;//(tiling_->rLen - tiling_->rUbSplitPara.MainCoreTailUbFactor) * sizeof(T);
                }
            } else {
                //尾核
                //主ub
                // 循环次数 loopCount
                if (process < loopCount - 1) {
                    //主ub
                    Params.blockCount = (tiling_->rLen % tiling_->rTransElem == 0) ? 1 : tiling_->cUbSplitPara.TailCoreUbFactor;
                    Params.blockLen =  (tiling_->rLen % tiling_->rTransElem == 0) ? tiling_->rUbSplitPara.TailCoreUbFactor * tiling_->cUbSplitPara.TailCoreUbFactor * sizeof(T) : tiling_->rLen * sizeof(T);
                    Params.srcStride = 0;
                    Params.dstStride = 0;//(tiling_->rLen - tiling_->rUbSplitPara.TailCoreUbFactor) * sizeof(T);
                } else {
                    //尾ub
                    Params.blockCount = (tiling_->rLen % tiling_->rTransElem == 0) ? 1 : (tiling_->cLen - blockIdx_ * tiling_->cSplitPara.BlockFactor - process * tiling_->cUbSplitPara.TailCoreUbFactor);
                    Params.blockLen =  (tiling_->rLen % tiling_->rTransElem == 0) ? tiling_->rUbSplitPara.TailCoreTailUbFactor * (tiling_->cLen - blockIdx_ * tiling_->cSplitPara.BlockFactor - process * tiling_->cUbSplitPara.TailCoreUbFactor ) * sizeof(T) : tiling_->rLen * sizeof(T);
                    Params.srcStride = 0;
                    Params.dstStride = 0;//(tiling_->rLen - tiling_->rUbSplitPara.TailCoreTailUbFactor) * sizeof(T);
                }
	        }
        }
    }
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::BaseProcess(uint32_t i, uint32_t r, uint32_t c, uint32_t rAlign, uint32_t cAlign) 
{
    
    BaseCopyIn(i); // 两种，C全载和C不全载
    BaseCompute(r, c, rAlign, cAlign); // 两种 
    BaseCopyOut(i);
}
}
#endif
