#ifndef SMOOTH_L1_LOSS_GRAD_V2_H
#define SMOOTH_L1_LOSS_GRAD_V2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "smooth_l1_loss_grad_v2_tiling_data.h"
#include "smooth_l1_loss_grad_v2_tiling_key.h"

namespace MySmoothL1LossGradV2 {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr float EPSILON = 1e-6f;
constexpr uint32_t ALIGN_SIZE = 32;

template <typename T>
class KernelSmoothL1LossGradV2 {
public:
    __aicore__ inline KernelSmoothL1LossGradV2() {}
    
    __aicore__ inline void Init(
        GM_ADDR predict, GM_ADDR label, GM_ADDR dout, GM_ADDR output,
        const SmoothL1LossGradV2TilingData* tilingData);
    
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    
    __aicore__ inline void ApplyBroadcast(
        AscendC::LocalTensor<T>& dst, AscendC::LocalTensor<T>& src, 
        const uint32_t dstShape[2], const uint32_t srcShape[2], 
        int32_t axis);
    __aicore__ inline uint32_t AlignSize(uint32_t size) {
        return (size + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE;
    }
private:
    AscendC::TPipe pipe;
    
    // 输入队列
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueuePredict;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueLabel;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueDout;
    
    // 输出队列
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueOutput;
    
    // 全局张量
    AscendC::GlobalTensor<T> predictGm;
    AscendC::GlobalTensor<T> labelGm;
    AscendC::GlobalTensor<T> doutGm;
    AscendC::GlobalTensor<T> outputGm;
    
    // Tiling数据
    const SmoothL1LossGradV2TilingData* tilingDataPtr;
    
    // 核参数
    uint32_t tileNum;
    uint32_t tileLength;
    uint32_t lastTileLength;
    uint32_t processDataNum;
    
    // 广播参数
    uint32_t predictCoef;
    uint32_t labelCoef;
    uint32_t doutCoef;
    int32_t predictAxis;
    int32_t labelAxis;
    int32_t doutAxis;
    
    uint32_t broadcastShape2D[2];
    uint32_t predictShape2D[2];
    uint32_t labelShape2D[2];
    uint32_t doutShape2D[2];

    uint32_t coreDataNum;     // 当前核处理的总数据量
    uint32_t startOffset;     // 当前核的全局起始偏移
    AscendC::TBuf<AscendC::QuePosition::VECCALC> predictBroadcastBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> labelBroadcastBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> doutBroadcastBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> predictFloatBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> labelFloatBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> doutFloatBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> diffBuffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> absBuffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> isNanBuffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> zeroBuffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> constNegOneBuffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> constOneBuffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> sigmaTensorBuffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> smooth1Buffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> smooth2Buffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> smooth3Buffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> resultBuffer;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tempBuffer;
    
};

template <typename T>
__aicore__ inline void KernelSmoothL1LossGradV2<T>::ApplyBroadcast(
    AscendC::LocalTensor<T>& dst, AscendC::LocalTensor<T>& src, 
    const uint32_t dstShape[2], const uint32_t srcShape[2], 
    int32_t axis)
{
    if (axis == 0) {
        AscendC::Broadcast<T, 2, 0>(dst, src, dstShape, srcShape);
    } else {
        AscendC::Broadcast<T, 2, 1>(dst, src, dstShape, srcShape);
    }
}

template <typename T>
__aicore__ inline void KernelSmoothL1LossGradV2<T>::Init(
    GM_ADDR predict, GM_ADDR label, GM_ADDR dout, GM_ADDR output,
    const SmoothL1LossGradV2TilingData* tilingData)
{
    tilingDataPtr = tilingData;
    // 获取当前核的ID
    uint16_t coreId = AscendC::GetBlockIdx();

    // 根据当前核ID判断是大核还是小核
    if (coreId < tilingData->tailBlockNum) {
        // 大核
        tileNum = tilingData->finalBigTileNum;
        lastTileLength = tilingData->bigTailDataNum;
        coreDataNum = tilingData->bigCoreDataNum;
        startOffset = coreId * tilingData->bigCoreDataNum;
    } else {
        // 小核
        tileNum = tilingData->finalSmallTileNum;
        lastTileLength = tilingData->smallTailDataNum;
        coreDataNum = tilingData->smallCoreDataNum;
        uint32_t bigCoresData = tilingData->tailBlockNum * tilingData->bigCoreDataNum;
        uint32_t smallCoreIdx = coreId - tilingData->tailBlockNum;
        startOffset = bigCoresData + smallCoreIdx * tilingData->smallCoreDataNum;
    }
    
    // 所有核使用相同的tileDataNum
    tileLength = tilingData->tileDataNum;
    if (tileNum > 1) {
        // 前tileNum-1个tile都是满的，最后一个tile可能不满
        ASSERT((tileNum - 1) * tileLength + lastTileLength == coreDataNum);
    } else {
        ASSERT(lastTileLength == coreDataNum);
    }
    // 设置广播参数
    predictCoef = tilingData->predictCoef;
    labelCoef = tilingData->labelCoef;
    doutCoef = tilingData->doutCoef;
    
    predictAxis = tilingData->predictAxis;
    labelAxis = tilingData->labelAxis;
    doutAxis = tilingData->doutAxis;
    
    for (int i = 0; i < 2; ++i) {
        broadcastShape2D[i] = tilingData->broadcastShape2D[i];
        predictShape2D[i] = tilingData->predictShape2D[i];
        labelShape2D[i] = tilingData->labelShape2D[i];
        doutShape2D[i] = tilingData->doutShape2D[i];
    }    
    
    // 计算每个核需要处理的广播后数据量
    uint32_t elementsPerCore = coreDataNum;
    
    // 设置全局张量（使用原始数据长度）
    predictGm.SetGlobalBuffer((__gm__ T*)predict, tilingData->totalElements / predictCoef);
    labelGm.SetGlobalBuffer((__gm__ T*)label, tilingData->totalElements / labelCoef);
    doutGm.SetGlobalBuffer((__gm__ T*)dout, tilingData->totalElements / doutCoef);
    outputGm.SetGlobalBuffer((__gm__ T*)output, tilingData->totalElements);
    
    // 计算每个输入队列的大小（基于原始数据长度）
    uint32_t predictTileLength = tileLength / predictCoef;
    uint32_t labelTileLength = tileLength / labelCoef;
    uint32_t doutTileLength = tileLength / doutCoef;
    
    // 计算尾块大小
    uint32_t predictLastTileLength = lastTileLength / predictCoef;
    uint32_t labelLastTileLength = lastTileLength / labelCoef;
    uint32_t doutLastTileLength = lastTileLength / doutCoef;
    
    // 初始化队列（使用最大可能的大小）
    uint32_t predictBufLen = AlignSize((predictTileLength > predictLastTileLength) ? 
                                      predictTileLength : predictLastTileLength);
    uint32_t labelBufLen = AlignSize((labelTileLength > labelLastTileLength) ? 
                                    labelTileLength : labelLastTileLength);
    uint32_t doutBufLen = AlignSize((doutTileLength > doutLastTileLength) ? 
                                   doutTileLength : doutLastTileLength);


    pipe.InitBuffer(inQueuePredict, BUFFER_NUM, predictBufLen * sizeof(T));
    pipe.InitBuffer(inQueueLabel, BUFFER_NUM, labelBufLen * sizeof(T));
    pipe.InitBuffer(inQueueDout, BUFFER_NUM, doutBufLen * sizeof(T));
    pipe.InitBuffer(outQueueOutput, BUFFER_NUM, tileLength * sizeof(T));
    
    // 初始化三个独立的广播缓冲区
    pipe.InitBuffer(predictBroadcastBuf, AlignSize(tileLength) * sizeof(T));
    pipe.InitBuffer(labelBroadcastBuf, AlignSize(tileLength) * sizeof(T));
    pipe.InitBuffer(doutBroadcastBuf, AlignSize(tileLength) * sizeof(T));
    
    // 初始化计算缓冲区
    uint32_t alignedTileLength = AlignSize(tileLength);
    pipe.InitBuffer(predictFloatBuf, alignedTileLength * sizeof(float));
    pipe.InitBuffer(labelFloatBuf, alignedTileLength * sizeof(float));
    pipe.InitBuffer(doutFloatBuf, alignedTileLength * sizeof(float));
    pipe.InitBuffer(diffBuffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(absBuffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(isNanBuffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(zeroBuffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(constNegOneBuffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(constOneBuffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(sigmaTensorBuffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(smooth1Buffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(smooth2Buffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(smooth3Buffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(resultBuffer, alignedTileLength * sizeof(float));
    pipe.InitBuffer(tempBuffer, alignedTileLength * sizeof(float));
}


template <typename T>
__aicore__ inline void KernelSmoothL1LossGradV2<T>::CopyIn(int32_t progress)
{
    // 计算当前tile处理的原始数据长度（考虑广播系数）
    uint32_t currentTileLength = tileLength;
    if (progress == tileNum - 1) {
        currentTileLength = lastTileLength;
    }
    
    uint32_t predictCopyLength = currentTileLength / predictCoef;
    uint32_t labelCopyLength = currentTileLength / labelCoef;
    uint32_t doutCopyLength = currentTileLength / doutCoef;
    
    // 分配本地张量
    AscendC::LocalTensor<T> predictLocal = inQueuePredict.AllocTensor<T>();
    AscendC::LocalTensor<T> labelLocal = inQueueLabel.AllocTensor<T>();
    AscendC::LocalTensor<T> doutLocal = inQueueDout.AllocTensor<T>();
    
    // 计算当前tile在核内的偏移
    uint32_t coreOffset = progress * tileLength;
    
    // 计算全局偏移（考虑核的起始偏移）
    uint32_t predictGlobalOffset = (startOffset + coreOffset) / predictCoef;
    uint32_t labelGlobalOffset   = (startOffset + coreOffset) / labelCoef;
    uint32_t doutGlobalOffset    = (startOffset + coreOffset) / doutCoef;
    ASSERT(predictGlobalOffset + predictCopyLength <= predictGm.GetSize());
    ASSERT(labelGlobalOffset + labelCopyLength <= labelGm.GetSize());
    ASSERT(doutGlobalOffset + doutCopyLength <= doutGm.GetSize());

    // 拷贝数据
    AscendC::DataCopy(predictLocal, predictGm[predictGlobalOffset], predictCopyLength);
    AscendC::DataCopy(labelLocal, labelGm[labelGlobalOffset], labelCopyLength);
    AscendC::DataCopy(doutLocal, doutGm[doutGlobalOffset], doutCopyLength);
    
    inQueuePredict.EnQue(predictLocal);
    inQueueLabel.EnQue(labelLocal);
    inQueueDout.EnQue(doutLocal);
}

template <typename T>
__aicore__ inline void KernelSmoothL1LossGradV2<T>::Compute(int32_t progress)
{
    processDataNum = (progress == tileNum - 1) ? lastTileLength : tileLength;
    
    // 从队列中取出输入数据
    AscendC::LocalTensor<T> predictLocal = inQueuePredict.DeQue<T>();
    AscendC::LocalTensor<T> labelLocal = inQueueLabel.DeQue<T>();
    AscendC::LocalTensor<T> doutLocal = inQueueDout.DeQue<T>();
    
    // 分配输出张量
    AscendC::LocalTensor<T> outputLocal = outQueueOutput.AllocTensor<T>();
    
    // 应用广播（如果需要）
    AscendC::LocalTensor<T> predictBroadcast = predictBroadcastBuf.Get<T>();
    AscendC::LocalTensor<T> labelBroadcast = labelBroadcastBuf.Get<T>();
    AscendC::LocalTensor<T> doutBroadcast = doutBroadcastBuf.Get<T>();
    
    if (predictCoef > 1) {
        ApplyBroadcast(predictBroadcast, predictLocal, broadcastShape2D, predictShape2D, predictAxis);
    } else {
        AscendC::DataCopy(predictBroadcast, predictLocal, processDataNum);
    }
    
    if (labelCoef > 1) {
        ApplyBroadcast(labelBroadcast, labelLocal, broadcastShape2D, labelShape2D, labelAxis);
    } else {
        AscendC::DataCopy(labelBroadcast, labelLocal, processDataNum);
    }
    
    if (doutCoef > 1) {
        ApplyBroadcast(doutBroadcast, doutLocal, broadcastShape2D, doutShape2D, doutAxis);
    } else {
        AscendC::DataCopy(doutBroadcast, doutLocal, processDataNum);
    }
    
    // 转换为float进行计算
    AscendC::LocalTensor<float> predictFloat = predictFloatBuf.Get<float>();
    AscendC::LocalTensor<float> labelFloat = labelFloatBuf.Get<float>();
    AscendC::LocalTensor<float> doutFloat = doutFloatBuf.Get<float>();
    
    AscendC::Cast(predictFloat, predictBroadcast, AscendC::RoundMode::CAST_NONE, processDataNum);
    AscendC::Cast(labelFloat, labelBroadcast, AscendC::RoundMode::CAST_NONE, processDataNum);
    AscendC::Cast(doutFloat, doutBroadcast, AscendC::RoundMode::CAST_NONE, processDataNum);
    
    // 计算预测值和标签的差值
    AscendC::LocalTensor<float> diff = diffBuffer.Get<float>();
    AscendC::Sub(diff, predictFloat, labelFloat, processDataNum);
    
    // 处理NaN值：将NaN替换为0
    // 注意：在AscendC中，可以使用IsNan函数来检测NaN，这里使用比较方法作为替代
    AscendC::LocalTensor<float> isNan = isNanBuffer.Get<float>();
    AscendC::LocalTensor<float> zeroTensor = zeroBuffer.Get<float>();
    
    // 初始化zeroTensor
    for (uint32_t i = 0; i < processDataNum; ++i) {
        zeroTensor.SetValue(i, 0.0f);
    }
    
    // 检测NaN：比较 diff != diff，NaN != NaN 返回 true
    AscendC::Compare(isNan, diff, diff, AscendC::CmpMode::NE, processDataNum);
    
    // 将NaN替换为0
    AscendC::Select(diff, isNan, zeroTensor, diff, processDataNum);
    
    // 计算绝对差值
    AscendC::LocalTensor<float> absDiff = absBuffer.Get<float>();
    AscendC::Abs(absDiff, diff, processDataNum);
    
    // 获取sigma参数
    float sigma = tilingDataPtr->sigma;
    float negSigma = -sigma;
    
    // 条件1: diff <= -sigma
    AscendC::LocalTensor<float> cond1 = tempBuffer.Get<float>();
    AscendC::Compare(cond1, diff, negSigma, AscendC::CmpMode::LE, processDataNum);
    
    // 创建-1常量张量
    AscendC::LocalTensor<float> constNegOne = constNegOneBuffer.Get<float>();
    for (uint32_t i = 0; i < processDataNum; ++i) {
        constNegOne.SetValue(i, -1.0f);
    }
    
    // 计算smooth1: 如果条件1成立则为-1，否则为0
    AscendC::LocalTensor<float> smooth1 = smooth1Buffer.Get<float>();
    AscendC::Select(smooth1, cond1, constNegOne, zeroTensor, processDataNum);
    
    // 条件2: diff >= sigma
    AscendC::LocalTensor<float> cond2 = tempBuffer.Get<float>();
    AscendC::Compare(cond2, diff, sigma, AscendC::CmpMode::GE, processDataNum);
    
    // 创建1常量张量
    AscendC::LocalTensor<float> constOne = constOneBuffer.Get<float>();
    for (uint32_t i = 0; i < processDataNum; ++i) {
        constOne.SetValue(i, 1.0f);
    }
    
    // 计算smooth2: 如果条件2成立则为1，否则为0
    AscendC::LocalTensor<float> smooth2 = smooth2Buffer.Get<float>();
    AscendC::Select(smooth2, cond2, constOne, zeroTensor, processDataNum);
    
    // 条件3: |diff| < sigma
    AscendC::LocalTensor<float> cond3 = tempBuffer.Get<float>();
    AscendC::Compare(cond3, absDiff, sigma, AscendC::CmpMode::LT, processDataNum);
    
    // 创建sigma+EPSILON张量
    AscendC::LocalTensor<float> sigmaTensor = sigmaTensorBuffer.Get<float>();
    for (uint32_t i = 0; i < processDataNum; ++i) {
        sigmaTensor.SetValue(i, sigma + EPSILON);
    }
    
    // 计算diff/sigma
    AscendC::LocalTensor<float> diffDivSigma = diffBuffer.Get<float>();
    AscendC::Div(diffDivSigma, diff, sigmaTensor, processDataNum);
    
    // 计算smooth3: 如果条件3成立则为diff/sigma，否则为0
    AscendC::LocalTensor<float> smooth3 = smooth3Buffer.Get<float>();
    AscendC::Select(smooth3, cond3, diffDivSigma, zeroTensor, processDataNum);
    
    // 合并三个smooth分量
    AscendC::LocalTensor<float> smooth = resultBuffer.Get<float>();
    AscendC::Add(smooth, smooth1, smooth2, processDataNum);
    AscendC::Add(smooth, smooth, smooth3, processDataNum);
    
    // 计算最终结果: result = smooth * dout
    AscendC::LocalTensor<float> result = diffBuffer.Get<float>();
    AscendC::Mul(result, smooth, doutFloat, processDataNum);
    
    // 如果使用reduction='mean'，乘以系数
    if (tilingDataPtr->reduction == 1) {
        float cof = tilingDataPtr->cof;
        AscendC::Muls(result, result, cof, processDataNum);
    }
    
    // 将结果转换回原始数据类型
    AscendC::Cast(outputLocal, result, AscendC::RoundMode::CAST_NONE, processDataNum);
    
    // 将结果放入输出队列
    outQueueOutput.EnQue<T>(outputLocal);
    
    // 释放输入张量
    inQueuePredict.FreeTensor(predictLocal);
    inQueueLabel.FreeTensor(labelLocal);
    inQueueDout.FreeTensor(doutLocal);
}

template <typename T>
__aicore__ inline void KernelSmoothL1LossGradV2<T>::CopyOut(int32_t progress)
{
    // 从队列中取出结果
    AscendC::LocalTensor<T> outputLocal = outQueueOutput.DeQue<T>();
    
    // 计算当前tile在核内的偏移
    uint32_t coreOffset = progress * tileLength;
    
    // 计算全局偏移
    uint32_t globalOffset = startOffset + coreOffset;
    
    // 确定当前tile处理的数据量
    uint32_t currentProcessDataNum = (progress == tileNum - 1) ? lastTileLength : tileLength;
    
    // 边界检查
    ASSERT(globalOffset + currentProcessDataNum <= outputGm.GetSize());
    
    AscendC::DataCopy(outputGm[globalOffset], outputLocal, currentProcessDataNum);
    outQueueOutput.FreeTensor(outputLocal);
}
template <typename T>
__aicore__ inline void KernelSmoothL1LossGradV2<T>::Process()
{
    // 处理所有完整的tile
    for (int32_t i = 0; i < tileNum - 1; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    
    // 处理最后一个tile（可能是尾块）
    CopyIn(tileNum - 1);
    Compute(tileNum - 1);
    CopyOut(tileNum - 1);
}

} // namespace MySmoothL1LossGradV2

#endif // SMOOTH_L1_LOSS_GRAD_V2_H