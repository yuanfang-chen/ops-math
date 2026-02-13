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
    __aicore__ inline void CopyIn(int process);
    __aicore__ inline void Compute(int process);
    __aicore__ inline void ComputeRConv(int r, int c, int cAlign);
    __aicore__ inline void ComputeCConv(int r, int c, int rAlign);
    __aicore__ inline void CopyOut(int process);
private:
    const TransposeVCONVTilingData* tiling_ = nullptr;
    TQue<TPosition::VECIN, 1> inQueueSrc;
    TQue<TPosition::VECOUT, 1> outQueueDst;
    GlobalTensor<T> srcGlobal, dstGlobal;
    int64_t inputOffset = 0;
    int64_t outputOffset = 0;
    int64_t fullCoreNum = 0;
    // SimpleTilingInfo tiling_;
    int64_t blockIdx_ = 0;
    uint64_t loopCount = 0;// 单核三步需要执行次数
};

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::Init(GM_ADDR x, GM_ADDR y, const TransposeVCONVTilingData* tilingData, TPipe* pipe)
{   
    tiling_ = tilingData;
    blockIdx_ = GetBlockIdx();
    srcGlobal.SetGlobalBuffer((__gm__ T*)x);
    dstGlobal.SetGlobalBuffer((__gm__ T*)y);
    // inputOffset = blockIdx_ * tiling_->cAlignBlockElem * tiling_->rBlockFactor;// 每个核偏移
    inputOffset = blockIdx_ * tiling_->rBlockFactor * tiling_->cBlockFactor; //
    // outputOffset = tiling_->moveFlag ? blockIdx_ * tiling_->rBlockFactor : blockIdx_ * tiling_->cBlockFactor;
    outputOffset = tiling_->moveFlag ? blockIdx_ * tiling_->rBlockFactor : blockIdx_ * tiling_->rBlockFactor * tiling_->cBlockFactor; //TODO: r分核，c 分ub是，outputOffset = blockIdx_ * tiling_->rBlockFactor
    fullCoreNum = (tiling_->usedCoreNum - 1 <= 0) ? 1 : tiling_->usedCoreNum - 1;
    loopCount = (blockIdx_ <= fullCoreNum - 1) ? tiling_->mainCoreComputeLoopCount : tiling_->tailCoreComputeLoopCount;
    pipe->InitBuffer(inQueueSrc, BUFFER_NUM, tiling_->availableUbSize);//db
    pipe->InitBuffer(outQueueDst, BUFFER_NUM, tiling_->availableUbSize);
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::CopyIn(int process)
{
    //local Tensor
    LocalTensor<T> srcLocal = inQueueSrc.AllocTensor<T>();
    //copy in gm --> ub
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams Params;
    // Params.blockCount = tiling_->moveFlag ? 1 : tiling_->rMainCoreUbFactor;
    if (tiling_->moveFlag) {
        if (tiling_->cLen % tiling_->cTransElem == 0) {//c对齐
            //一次搬入
            Params.blockCount = 1;
            Params.srcStride = 0;
            Params.dstStride = 0;
            
            if (blockIdx_ < fullCoreNum) {
                //主核
                if (process < tiling_->rMainCoreUbCount - 1) {
                    // 主ub
                    Params.blockLen = tiling_->rMainCoreUbFactor * tiling_->cMainCoreUbFactor * sizeof(T);
                } else {
                    //尾ub
                    Params.blockLen = tiling_->rMainCoreTailUbFactor * tiling_->cMainCoreTailUbFactor * sizeof(T);
                }
            } else {
                // 尾核
                if (process < tiling_->rTailCoreUbCount - 1) {
                    //主ub
                    Params.blockLen = tiling_->rTailCoreUbFactor * tiling_->cTailCoreUbFactor * sizeof(T);
                } else {
                    //尾ub
                    Params.blockLen = tiling_->rTailCoreTailUbFactor * tiling_->cTailCoreTailUbFactor * sizeof(T);
                }
            }
            uint64_t ubOffset = tiling_->rMainCoreUbFactor * tiling_->cLen * process;
            DataCopyPad(srcLocal, srcGlobal[inputOffset + ubOffset], Params, padParams);
        } else { //c非对齐
            //printf("no align");
            //需要多次搬入
            if (blockIdx_ < fullCoreNum) {
                // 主核
                if (process < tiling_->rMainCoreUbCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rMainCoreUbFactor;
                } else {
                    //尾ub
                    Params.blockCount = tiling_->rMainCoreTailUbFactor;
                }
            } else {
                // 尾核
                if (process < tiling_->rTailCoreUbCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rTailCoreUbFactor;
                } else {
                    //尾ub
                    Params.blockCount = tiling_->rTailCoreTailUbFactor;
                }
            }
            // DataCopyPadExtParams<T> padParams{true, 0, 1, 0};
            Params.blockLen = tiling_->cLen * sizeof(T);
            Params.srcStride = 0;
            Params.dstStride = 0;
            uint64_t ubOffset = tiling_->rMainCoreUbFactor * tiling_->cLen * process;
            uint64_t coreOffset = blockIdx_ * tiling_->rBlockFactor * tiling_->cLen;
            DataCopyPad(srcLocal, srcGlobal[coreOffset + ubOffset], Params, padParams);
        }
        
    } else {
        //================
        //printf("non continus copy in %d ", blockIdx_);
        if (!tiling_->isRCSplit) {
            ////非连续搬入
            if (blockIdx_ < fullCoreNum) {
                //主核
                if (process < tiling_->cMainCoreUbCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rMainCoreUbFactor;
                    Params.blockLen = tiling_->cMainCoreUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cMainCoreUbFactor) * sizeof(T);
                } else {
                    //尾ub
                    Params.blockCount = tiling_->rMainCoreTailUbFactor;
                    Params.blockLen = tiling_->cMainCoreTailUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cMainCoreTailUbFactor) * sizeof(T);
                }
            } else {
                //尾核
                if (process < tiling_->cTailCoreUbCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rTailCoreUbFactor;
                    Params.blockLen = tiling_->cTailCoreUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cTailCoreUbFactor) * sizeof(T);
                } else {
                    Params.blockCount = tiling_->rTailCoreTailUbFactor;
                    //Params.blockLen = tiling_->cTailCoreTailUbFactor * sizeof(T);
                    Params.blockLen = (tiling_->cLen - blockIdx_ * tiling_->cBlockFactor - process * tiling_->cTailCoreUbFactor) * sizeof(T);
                    //Params.srcStride = (tiling_->cLen - tiling_->cTailCoreTailUbFactor) * sizeof(T);
                    Params.srcStride = (blockIdx_ * tiling_->cBlockFactor + process * tiling_->cTailCoreUbFactor) * sizeof(T);
                }
            }
            Params.dstStride = 0;
            //uint64_t ubOffset = process * tiling_->cMainCoreUbFactor + \
            //                    tiling_->isSplitBlockR ? tiling_->rBlockFactor * tiling_->cBlockFactor * blockIdx_ : tiling_->cBlockFactor * blockIdx_;
            //DataCopyPad(srcLocal, srcGlobal[ubOffset], Params, padParams);
            uint64_t ubOffset = process * tiling_->cMainCoreUbFactor; 	
            uint64_t coreOffset = tiling_->isSplitBlockR ? tiling_->rBlockFactor * tiling_->cBlockFactor * blockIdx_ : tiling_->cBlockFactor * blockIdx_;
            DataCopyPad(srcLocal, srcGlobal[ubOffset + coreOffset], Params, padParams);
        } else {
            //isRCSplit = true
            if (blockIdx_ < fullCoreNum) {
                // 主核
                if (process < tiling_->cMainCoreUbCount - 1) {
                    //主ub
                    Params.blockCount = tiling_->rMainCoreUbFactor;
                    Params.blockLen = tiling_->cMainCoreUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cMainCoreUbFactor) * sizeof(T);
                } else {
                    //尾ub
                    Params.blockCount = tiling_->rMainCoreTailUbFactor;
                    Params.blockLen = (tiling_->cLen - process * tiling_->cMainCoreUbFactor) * sizeof(T);
                    Params.srcStride = (process * tiling_->cMainCoreUbFactor) * sizeof(T);
                }
            } else {
                //尾核
                if (process < tiling_->cTailCoreUbCount - 1) {
                    //主ub
                    // Params.blockCount = tiling_->rTailCoreUbFactor;
                    Params.blockCount = tiling_->rLen - blockIdx_ * tiling_->rBlockFactor;
                    Params.blockLen = tiling_->cTailCoreUbFactor * sizeof(T);
                    Params.srcStride = (tiling_->cLen - tiling_->cTailCoreUbFactor) * sizeof(T);
                } else {
                    //尾ub
                    // Params.blockCount = tiling_->rTailCoreTailUbFactor;
                    Params.blockCount = tiling_->rLen - blockIdx_ * tiling_->rBlockFactor;
                    Params.blockLen = (tiling_->cLen - process * tiling_->cTailCoreUbFactor) * sizeof(T);
                    Params.srcStride = (process * tiling_->cTailCoreUbFactor) * sizeof(T);
                }
            }
            Params.dstStride = 0;
            uint64_t gmOffset = process * tiling_->cMainCoreUbFactor; 	
            uint64_t coreOffset = tiling_->rBlockFactor *  tiling_->cLen * blockIdx_;
            DataCopyPad(srcLocal, srcGlobal[gmOffset + coreOffset], Params, padParams);
        }
    }
    
    //DataCopy(srcLocal, srcGlobal[inputOffset], loopFactor * tiling_->cLen * tiling_->rTransElem);
    inQueueSrc.EnQue(srcLocal);
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::ComputeRConv(int r, int c, int cAlign)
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
__aicore__ inline void KernelTransDataTo5HD<T>::ComputeCConv(int r, int c, int rAlign)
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
__aicore__ inline void KernelTransDataTo5HD<T>::Compute(int process)
{
    //printf("compute in ");
    // 计算转置需要的参数
    if (tiling_->moveFlag) {
        //printf("moveFlag is %d", tiling_->moveFlag);
        // 连续搬入的
        if (blockIdx_ < fullCoreNum) {
        //主核
            // int64_t r = (process < tiling_->rMainCoreUbCount - 1) ? tiling_->rMainCoreUbFactor : tiling_->rMainCoreTailUbFactor;
            // int64_t c = (process < tiling_->rMainCoreUbCount - 1) ? tiling_->cMainCoreUbFactor : tiling_->cMainCoreTailUbFactor;
            if (process < tiling_->rMainCoreUbCount - 1) {
                // 主ub
                // 一次ub内转置的r = tiling_->rMainCoreUbFactor; c = cMainCoreUbFactor, 要看哪个长，r长c方向转置，c长r方向转置
                if (tiling_->rMainCoreUbFactor >= tiling_->cMainCoreUbFactor) {
                    ComputeRConv(tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->cMainCoreUbAlignFactor);
                } else {
                    ComputeCConv(tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->rMainCoreUbAlignFactor);
                }
            } else {
                //尾ub
                if (tiling_->rMainCoreTailUbFactor >= tiling_->cMainCoreTailUbFactor) {
                    ////printf("111");
                    ComputeRConv(tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor, tiling_->cMainCoreTailUbAlignFactor);
                } else {
                    //printf("222");
                    ComputeCConv(tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor, tiling_->rMainCoreTailUbAlignFactor);
                }
            }
        } else {
            //尾核
            if (process < tiling_->rTailCoreUbCount - 1) {
                //主ub
                if (tiling_->rTailCoreUbFactor >= tiling_->cTailCoreUbFactor) {
                    ComputeRConv(tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->cTailCoreUbAlignFactor);
                } else {
                    ComputeCConv(tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->rTailCoreUbAlignFactor);
                }
            } else {
                //尾ub
                if (tiling_->rTailCoreTailUbFactor >= tiling_->cTailCoreTailUbFactor) {
                    ComputeRConv(tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor, tiling_->cTailCoreTailUbAlignFactor);
                } else {
                    ComputeCConv(tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor, tiling_->rTailCoreTailUbAlignFactor);
                }
            }
        }
    } else {
	//printf("compute noncontinuous");
        //非连续搬入
        if (blockIdx_ < fullCoreNum) {
            // 主核
            if (process < tiling_->cMainCoreUbCount - 1) {
                //主ub
                if (tiling_->rMainCoreUbFactor >= tiling_->cMainCoreUbFactor) {
                    ComputeRConv(tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->cMainCoreUbAlignFactor);
                } else {
                    ComputeCConv(tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->rMainCoreUbAlignFactor);
                }
            } else {
                //尾ub
                if (tiling_->rMainCoreTailUbFactor >= tiling_->cMainCoreTailUbFactor) {
                    ComputeRConv(tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor, tiling_->cMainCoreTailUbAlignFactor);
                } else {
                    ComputeCConv(tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor, tiling_->rMainCoreTailUbAlignFactor);
                }
            }
        } else {
	        if (process < tiling_->cTailCoreUbCount - 1) {
                //主ub
                if (tiling_->rTailCoreUbFactor >= tiling_->cTailCoreUbFactor) {
                    ComputeRConv(tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->cTailCoreUbAlignFactor);
                } else {
                    ComputeCConv(tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->rTailCoreUbAlignFactor);
                }
            } else {
                //尾ub
                if (tiling_->rTailCoreTailUbFactor >= tiling_->cTailCoreTailUbFactor) {
                    ComputeRConv(tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor, tiling_->cTailCoreTailUbAlignFactor);
                } else {
                    ComputeCConv(tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor, tiling_->rTailCoreTailUbAlignFactor);
                }
            }
        }
    }
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::CopyOut(int process)
{
    LocalTensor<T> dstLocal = outQueueDst.DeQue<T>();
    // input_shape_size > availableUbSize 不可能是单核
    //r 分核，c ub全载，可以连续搬入
    //c 分核，r ub全载，可以连续搬出
    // 连续搬出，只有单核可以连续搬出
    if (tiling_->moveFlag) { //只有c全载才是连续搬运
        if (blockIdx_ < fullCoreNum) {
        //主核
        // 主ub
        // 循环次数 loopCount
            if (process < loopCount - 1) {
                //主ub
                DataCopyExtParams params;
                // params.blockCount = tiling_->cMainCoreUbFactor; //非对齐，这种会多搬运脏数据
                params.blockCount = tiling_->cLen;
                params.blockLen =  tiling_->rMainCoreUbFactor * sizeof(T);
                params.srcStride = 0;
                params.dstStride = (tiling_->rLen - tiling_->rMainCoreUbFactor) * sizeof(T);
                int64_t gmOffset = process * tiling_->rMainCoreUbFactor;
                DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                outQueueDst.FreeTensor(dstLocal);
            } else {
                //尾ub
                DataCopyExtParams params;
                // params.blockCount = tiling_->cMainCoreTailUbFactor;
                params.blockCount = tiling_->cLen;
                params.blockLen =  tiling_->rMainCoreTailUbFactor * sizeof(T);
                params.srcStride = 0;
                params.dstStride = (tiling_->rLen - tiling_->rMainCoreTailUbFactor) * sizeof(T);
                int64_t gmOffset = process * tiling_->rMainCoreUbFactor;
                DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                outQueueDst.FreeTensor(dstLocal);
            }
        } else {
        //尾核
        //主ub
        // 循环次数 loopCount
            if (process < loopCount - 1) {
                //主ub
                DataCopyExtParams params;
                // params.blockCount = tiling_->cTailCoreUbFactor;
                params.blockCount = tiling_->cLen;
                params.blockLen =  tiling_->rTailCoreUbFactor * sizeof(T);
                params.srcStride = 0;
                params.dstStride = (tiling_->rLen - tiling_->rTailCoreUbFactor) * sizeof(T);
                int64_t gmOffset = process * tiling_->rTailCoreUbFactor;
                DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                outQueueDst.FreeTensor(dstLocal);
            } else {
                //尾ub
                DataCopyExtParams params;
                params.blockCount = tiling_->cLen;
                // params.blockLen =  tiling_->rTailCoreTailUbFactor * sizeof(T); //TODO
                params.blockLen = (tiling_->rLen - blockIdx_ * tiling_->rBlockFactor - process * tiling_->rTailCoreUbFactor) * sizeof(T);
                ////printf("blockLen %d", params.blockLen);
                params.srcStride = 0;
                //params.srcStride = tiling_->cLen - blockIdx_ * ;
                // params.dstStride = (tiling_->rLen - tiling_->rTailCoreTailUbFactor) * sizeof(T); 对齐ok
                params.dstStride = (blockIdx_ * tiling_->rBlockFactor + process * tiling_->rTailCoreUbFactor) * sizeof(T);
                int64_t gmOffset = process * tiling_->rTailCoreUbFactor;
                ////printf("offset: %d", outputOffset + gmOffset);
                DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                outQueueDst.FreeTensor(dstLocal);
            }
        }
    } else {
        if (!tiling_->isRCSplit) {
            if (blockIdx_ < fullCoreNum) {
                //主核
                // 主ub
                // 循环次数 loopCount
                //printf("core num is %d", blockIdx_);
                if (process < loopCount - 1) {
                    //printf("main core before last ub process");
                    //主ub
                    DataCopyExtParams params;
                    params.blockCount = (tiling_->isCSplit && tiling_->rLen % tiling_->rTransElem == 0) ? 1 : tiling_->cMainCoreUbFactor;
                    params.blockLen =  (tiling_->isCSplit && tiling_->rLen % tiling_->rTransElem == 0) ? tiling_->rMainCoreUbFactor * tiling_->cMainCoreUbFactor * sizeof(T) : tiling_->rLen * sizeof(T);

                    params.srcStride = 0;
                    params.dstStride = tiling_->isCSplit ? 0 : (tiling_->rLen - tiling_->rMainCoreUbFactor) * sizeof(T);
                    int64_t gmOffset = tiling_->isCSplit ? process * tiling_->rLen * tiling_->cMainCoreUbFactor : \
                                                            process * tiling_->rMainCoreUbFactor;
                    uint64_t outputOffset = blockIdx_ * tiling_->rLen * tiling_->cBlockFactor;
                    DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                    outQueueDst.FreeTensor(dstLocal);
                } else {
                    //尾ub
                    //printf("main core last ub process");
                    DataCopyExtParams params;
                    params.blockCount = (tiling_->isCSplit && tiling_->rLen % tiling_->rTransElem == 0) ? 1 :tiling_->cMainCoreTailUbFactor;
                    params.blockLen =  (tiling_->isCSplit && tiling_->rLen % tiling_->rTransElem == 0) ? tiling_->rMainCoreTailUbFactor * tiling_->cMainCoreTailUbFactor * sizeof(T) : \
                                                            tiling_->rLen * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = tiling_->isCSplit ? 0 : (tiling_->rLen - tiling_->rMainCoreTailUbFactor) * sizeof(T);
                    int64_t gmOffset = tiling_->isCSplit ? process * tiling_->rLen * tiling_->cMainCoreUbFactor :\
                                                            process * tiling_->rMainCoreUbFactor;
                    //printf("count is %d ", params.blockCount);
                    //printf("params.blockLen is %d ", params.blockLen);
                    //printf("params.dstStride is %d ", params.dstStride);
                    //printf("gmoffset is %d ", gmOffset);
                    //printf("outputOffset is %d ", outputOffset);
                    uint64_t outputOffset = blockIdx_ * tiling_->rLen * tiling_->cBlockFactor;
                    DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                    outQueueDst.FreeTensor(dstLocal);
                }
            } else {
                //尾核
                //主ub
                // 循环次数 loopCount
                //printf("last core process");
                if (process < loopCount - 1) {
                    //printf("tail core before last ub process");
                    //主ub
                    DataCopyExtParams params;
                    params.blockCount = (tiling_->isCSplit  && tiling_->rLen % tiling_->rTransElem == 0) ? 1 : tiling_->cTailCoreUbFactor;
                    params.blockLen =  (tiling_->isCSplit  && tiling_->rLen % tiling_->rTransElem == 0) ? tiling_->rTailCoreUbFactor * tiling_->cTailCoreUbFactor * sizeof(T) : tiling_->rLen * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = tiling_->isCSplit ? 0 : (tiling_->rLen - tiling_->rTailCoreUbFactor) * sizeof(T);
                    int64_t gmOffset = tiling_->isCSplit ? process * tiling_->rLen * tiling_->cTailCoreUbFactor :\
                                                            process * tiling_->rTailCoreUbFactor;
                    uint64_t outputOffset = blockIdx_ * tiling_->rLen * tiling_->cBlockFactor;
                    DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                    outQueueDst.FreeTensor(dstLocal);
                } else {
                    //尾ub
                    //printf("tail core last ub process");
                    DataCopyExtParams params;
                    //params.blockCount = (tiling_->isCSplit && tiling_->rLen % tiling_->rTransElem == 0) ? 1 : tiling_->cTailCoreTailUbFactor;
                    params.blockCount = (tiling_->isCSplit && tiling_->rLen % tiling_->rTransElem == 0) ? 1 : (tiling_->cLen - blockIdx_ * tiling_->cBlockFactor - process * tiling_->cTailCoreUbFactor);
                    //params.blockLen =  tiling_->isCSplit ? tiling_->rTailCoreTailUbFactor * tiling_->cTailCoreTailUbFactor * sizeof(T):
                    params.blockLen =  (tiling_->isCSplit && tiling_->rLen % tiling_->rTransElem == 0) ? tiling_->rTailCoreTailUbFactor * (tiling_->cLen - blockIdx_ * tiling_->cBlockFactor - process * tiling_->cTailCoreUbFactor ) * sizeof(T) : tiling_->rLen * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = tiling_->isCSplit ? 0 : (tiling_->rLen - tiling_->rTailCoreTailUbFactor) * sizeof(T);
                    int64_t gmOffset = tiling_->isCSplit ? process * tiling_->rLen * tiling_->cTailCoreUbFactor:\
                                                            process * tiling_->rTailCoreUbFactor;
                    uint64_t outputOffset = blockIdx_ * tiling_->rLen * tiling_->cBlockFactor;
                    DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                    outQueueDst.FreeTensor(dstLocal);
                }
	        }
        } else {
            // isRCSplit =true
            if (blockIdx_ < fullCoreNum) {
                //主核
                if (process < loopCount - 1) {
                    //主ub
                    DataCopyExtParams params;
                    params.blockCount = tiling_->cMainCoreUbFactor;
                    params.blockLen = tiling_->rMainCoreUbFactor * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = (tiling_->rLen - tiling_->rMainCoreUbFactor) * sizeof(T);
                    uint64_t gmOffset = process * tiling_->rLen * tiling_->cMainCoreUbFactor;
                    uint64_t outputOffset = blockIdx_ * tiling_->rMainCoreUbFactor;
                    DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                    outQueueDst.FreeTensor(dstLocal);
                } else {
                    //尾ub
                    DataCopyExtParams params;
                    params.blockCount = (tiling_->cLen - process * tiling_->cMainCoreUbFactor);
                    params.blockLen = tiling_->rMainCoreTailUbFactor * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = (tiling_->rLen - tiling_->rMainCoreTailUbFactor) * sizeof(T);
                    uint64_t gmOffset = process * tiling_->rLen * tiling_->cMainCoreUbFactor;
                    uint64_t outputOffset = blockIdx_ * tiling_->rMainCoreTailUbFactor;
                    DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                    outQueueDst.FreeTensor(dstLocal);
                }
            } else {
                //尾核
                if (process < loopCount - 1) {
                    //主ub
                    DataCopyExtParams params;
                    params.blockCount = tiling_->cTailCoreUbFactor;
                    params.blockLen = (tiling_->rLen - blockIdx_ * tiling_->rBlockFactor) * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = (blockIdx_ * tiling_->rBlockFactor) * sizeof(T);
                    uint64_t gmOffset = process * tiling_->rLen * tiling_->cTailCoreUbFactor;
                    uint64_t outputOffset = blockIdx_ * tiling_->rMainCoreUbFactor;
                    DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                    outQueueDst.FreeTensor(dstLocal);
                } else {
                    //尾ub
                    DataCopyExtParams params;
                    params.blockCount = (tiling_->cLen - process * tiling_->cTailCoreUbFactor);
                    params.blockLen = (tiling_->rLen - blockIdx_ * tiling_->rBlockFactor) * sizeof(T);
                    params.srcStride = 0;
                    params.dstStride = (blockIdx_ * tiling_->rBlockFactor) * sizeof(T);
                    uint64_t gmOffset = process * tiling_->rLen * tiling_->cTailCoreUbFactor;
                    uint64_t outputOffset = blockIdx_ * tiling_->rMainCoreUbFactor;
                    DataCopyPad(dstGlobal[outputOffset + gmOffset], dstLocal, params);
                    outQueueDst.FreeTensor(dstLocal);
                }
            }
        }
    }
}


template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::Process()
{
    for (int i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}
}
#endif


template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::Process()
{
    if (blockIdx_ >= tiling_->usedCoreNum) {
        return;
    }
    uint32_t fullCoreNum = tiling_->isSplitBlockR ? tiling_->rBlockCount - 1 : tiling_->cBlockCount - 1;
    if (this->blockIdx_ < fullCoreNum) { // 主核
        // if (tiling_->isSplitBlockR) {
        if (tiling_->isRSplit) {
            // if (!isSplitUbR) {
            if (tiling_->isRCSplit) {
                // r 分核，c分ub
                // ub循环次数，处理的r 和c, tail, 每次处理的r的长度都是一样的
                UbProcess(loopCount, tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor);
            } else {
                // r分核，r分ub
                // ub循环次数，处理的r 和c, tail, 每次处理的c的长度都是一样的
                UbProcess(loopCount, tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor);
            }
        } else (
            // c 分核，c分ub
            UbProcess(loopCount, tiling_->rMainCoreUbFactor, tiling_->cMainCoreUbFactor, tiling_->rMainCoreTailUbFactor, tiling_->cMainCoreTailUbFactor); 
        )
    } else { // 尾核
        if (tiling_->isRSplit) {
            // if (!isSplitUbR) {
            if (tiling_->isRCSplit) {
                // r 分核，c分ub
                // ub循环次数，处理的r 和c, tail, 每次处理的r的长度都是一样的
                UbProcess(loopCount, tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor);
            } else {
                // r分核，r分ub
                // ub循环次数，处理的r 和c, tail, 每次处理的c的长度都是一样的
                UbProcess(loopCount, tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor);
            }
        } else (
            // c 分核，c分ub
            UbProcess(loopCount, tiling_->rTailCoreUbFactor, tiling_->cTailCoreUbFactor, tiling_->rTailCoreTailUbFactor, tiling_->cTailCoreTailUbFactor); 
        )
    }
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::UbProcess(uint32_t ubCount, uint32_t ubRFactor, uint32_t ubCFactor, uint32_t ubTailRFactor, uint32_t ubTailCFactor) 
{   
//    if (blockIdx_ < fullCoreNum) { // 主核
//         if (tiling_->isRSplit) {
//             if (tiling_->isRCSplit) {
//                 for (int i = 0; i < ubCount; i++) {
//                     // 计算偏移
//                     if (i < ubCount - 1) {
//                         SetBasePocessData(i);
//                         BaseProcess(ubRFactor, ubCFactor);
//                     } else {
//                         SetBasePocessData(i);
//                         BaseProcess(ubTailRFactor, ubTailCFactor);
//                     }
                    
//                 }
//             }
//         } else {
//             for (int32_t j = 0; j < tiling_->cMainCoreUbAlignFactor; i++) {
//                 SetBasePocessData(i);
//                 BaseProcess();
//             }
//         }
//     } else { // 尾核
//         if (isSplitUbR) {
//             for (int32_t j = 0; j < tiling_->rTailCoreUbAlignFactor; i++) {
//                 SetBasePocessData(i);
//                 BaseProcess();
//             }
//         } else {
//             for (int32_t j = 0; j < tiling_->cTailCoreUbAlignFactor; i++) {
//                 SetBasePocessData(i);
//                 BaseProcess();
//             }
//         }
//     }
    // //ub process
    for (int i = 0; i < ubCount; i++) {
        if (i < ubCount - 1) {
            SetBasePocessData(i, tiling_->isRSplit, tiling_->isRCSplit, ubRFactor, ubCFactor);
            BaseProcess(ubRFactor, ubCFactor);
        } else {
            SetBasePocessData(i, tiling_->isRSplit, tiling_->isRCSplit, ubTailRFactor, ubTailCFactor);
            BaseProcess(ubTailRFactor, ubTailCFactor);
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
            coreOffset = blockIdx_ * tiling_->cLen;
            gmOffset = i * r
        }
    }
}

template <typename T>
__aicore__ inline void KernelTransDataTo5HD<T>::BaseProcess() 
{
    BaseCopyIn(); // 两种，C全载和C不全载
    BaseCompute(); // 两种
    BaseCopyOut();
}