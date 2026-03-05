/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#ifndef APPLY_ADAM_W_V2_KERNEL_H
#define APPLY_ADAM_W_V2_KERNEL_H

#include "kernel_operator.h"
#include "apply_adam_w_v2_tiling_data.h"

constexpr int32_t BUFFER_NUM = 2;  // Double buffer

template <typename T>
class KernelApplyAdamWV2 {
public:
    __aicore__ inline KernelApplyAdamWV2() {}
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
                                 GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
                                 GM_ADDR eps, GM_ADDR weight_decay,
                                 GM_ADDR beta1_power, GM_ADDR beta2_power,
                                 GM_ADDR workspace, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t loopIdx);
    __aicore__ inline void Compute(int32_t loopIdx);
    __aicore__ inline void CopyOut(int32_t loopIdx);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueVar;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueM;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueV;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueGrad;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueVarOut;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueMOut;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueVOut;
    
    TBuf<QuePosition::VECCALC> bufTemp1;
    TBuf<QuePosition::VECCALC> bufTemp2;
    TBuf<QuePosition::VECCALC> bufTemp3;
    TBuf<QuePosition::VECCALC> bufTemp4;
    TBuf<QuePosition::VECCALC> bufTemp5;
    TBuf<QuePosition::VECCALC> bufTemp6;
    TBuf<QuePosition::VECCALC> bufTemp7;
    TBuf<QuePosition::VECCALC> bufTemp8;

    GlobalTensor<T> gmVar;
    GlobalTensor<T> gmM;
    GlobalTensor<T> gmV;
    GlobalTensor<T> gmGrad;

    int64_t totalLength = 0;
    int64_t tileNum = 0;
    int64_t tileLength = 0;
    int64_t blockLength = 0;
    
    // Scalar parameters
    float lr = 0.0f;
    float beta1 = 0.0f;
    float beta2 = 0.0f;
    float eps = 0.0f;
    float weight_decay = 0.0f;
    float beta1_power = 0.0f;
    float beta2_power = 0.0f;
};

template <typename T>
__aicore__ inline void KernelApplyAdamWV2<T>::Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
                                                     GM_ADDR lr_gm, GM_ADDR beta1_gm, GM_ADDR beta2_gm,
                                                     GM_ADDR eps_gm, GM_ADDR weight_decay_gm,
                                                     GM_ADDR beta1_power_gm, GM_ADDR beta2_power_gm,
                                                     GM_ADDR workspace, GM_ADDR tiling_gm)
{
    // 获取 TilingData
    GET_TILING_DATA(tilingData, tiling_gm);
    
    totalLength = tilingData.totalLength;
    tileNum = tilingData.tileNum;
    lr = tilingData.lr;
    beta1 = tilingData.beta1;
    beta2 = tilingData.beta2;
    eps = tilingData.eps;
    weight_decay = tilingData.weight_decay;
    beta1_power = tilingData.beta1_power;
    beta2_power = tilingData.beta2_power;

    // 计算每个核处理的数据量和 tile 大小
    uint32_t blockIdx = GetBlockIdx();
    uint32_t blockDim = GetBlockDim();
    blockLength = totalLength / blockDim;
    tileLength = blockLength / tileNum;

    // 计算 GM 偏移量
    uint64_t offset = blockIdx * blockLength;

    // 初始化 GM 地址
    gmVar.SetGlobalBuffer((__gm__ T*)var + offset, blockLength);
    gmM.SetGlobalBuffer((__gm__ T*)m + offset, blockLength);
    gmV.SetGlobalBuffer((__gm__ T*)v + offset, blockLength);
    gmGrad.SetGlobalBuffer((__gm__ T*)grad + offset, blockLength);

    // 初始化输入队列（Double Buffer）
    pipe.InitBuffer(queueVar, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueM, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueV, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueGrad, BUFFER_NUM, tileLength * sizeof(T));

    // 初始化输出队列（Double Buffer）
    pipe.InitBuffer(queueVarOut, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueMOut, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueVOut, BUFFER_NUM, tileLength * sizeof(T));

    // 初始化临时缓冲区
    pipe.InitBuffer(bufTemp1, 1, tileLength * sizeof(T));
    pipe.InitBuffer(bufTemp2, 1, tileLength * sizeof(T));
    pipe.InitBuffer(bufTemp3, 1, tileLength * sizeof(T));
    pipe.InitBuffer(bufTemp4, 1, tileLength * sizeof(T));
    pipe.InitBuffer(bufTemp5, 1, tileLength * sizeof(T));
    pipe.InitBuffer(bufTemp6, 1, tileLength * sizeof(T));
    pipe.InitBuffer(bufTemp7, 1, tileLength * sizeof(T));
    pipe.InitBuffer(bufTemp8, 1, tileLength * sizeof(T));
}

template <typename T>
__aicore__ inline void KernelApplyAdamWV2<T>::Process()
{
    int32_t loopCount = tileNum;

    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

template <typename T>
__aicore__ inline void KernelApplyAdamWV2<T>::CopyIn(int32_t loopIdx)
{
    // 从队列中分配输入张量
    LocalTensor<T> varLocal = queueVar.AllocTensor<T>();
    LocalTensor<T> mLocal = queueM.AllocTensor<T>();
    LocalTensor<T> vLocal = queueV.AllocTensor<T>();
    LocalTensor<T> gradLocal = queueGrad.AllocTensor<T>();

    // 从 GM 搬运到 UB
    uint64_t gmOffset = loopIdx * tileLength;
    DataCopy(varLocal, gmVar[gmOffset], tileLength);
    DataCopy(mLocal, gmM[gmOffset], tileLength);
    DataCopy(vLocal, gmV[gmOffset], tileLength);
    DataCopy(gradLocal, gmGrad[gmOffset], tileLength);

    // 入队
    queueVar.EnQue(varLocal);
    queueM.EnQue(mLocal);
    queueV.EnQue(vLocal);
    queueGrad.EnQue(gradLocal);
}

template <typename T>
__aicore__ inline void KernelApplyAdamWV2<T>::Compute(int32_t loopIdx)
{
    // 从队列中取出输入
    LocalTensor<T> varLocal = queueVar.DeQue<T>();
    LocalTensor<T> mLocal = queueM.DeQue<T>();
    LocalTensor<T> vLocal = queueV.DeQue<T>();
    LocalTensor<T> gradLocal = queueGrad.DeQue<T>();

    // 分配临时缓冲区
    LocalTensor<T> temp1 = bufTemp1.Get<T>();
    LocalTensor<T> temp2 = bufTemp2.Get<T>();
    LocalTensor<T> temp3 = bufTemp3.Get<T>();
    LocalTensor<T> temp4 = bufTemp4.Get<T>();
    LocalTensor<T> temp5 = bufTemp5.Get<T>();
    LocalTensor<T> temp6 = bufTemp6.Get<T>();
    LocalTensor<T> temp7 = bufTemp7.Get<T>();
    LocalTensor<T> temp8 = bufTemp8.Get<T>();

    // 分配输出张量
    LocalTensor<T> varOutLocal = queueVarOut.AllocTensor<T>();
    LocalTensor<T> mOutLocal = queueMOut.AllocTensor<T>();
    LocalTensor<T> vOutLocal = queueVOut.AllocTensor<T>();

    // 步骤1: 更新一阶动量 m
    // m_new = beta1 * m + (1 - beta1) * grad
    Muls(mOutLocal, mLocal, beta1, tileLength);  // m_new = beta1 * m
    Muls(temp1, gradLocal, (1.0f - beta1), tileLength);  // temp1 = (1-beta1) * grad
    Adds(mOutLocal, mOutLocal, temp1, tileLength);  // m_new = beta1*m + (1-beta1)*grad

    // 步骤2: 更新二阶动量 v
    // v_new = beta2 * v + (1 - beta2) * grad^2
    Muls(vOutLocal, vLocal, beta2, tileLength);  // v_new = beta2 * v
    Mul(temp2, gradLocal, gradLocal, tileLength);  // temp2 = grad^2
    Muls(temp3, temp2, (1.0f - beta2), tileLength);  // temp3 = (1-beta2) * grad^2
    Adds(vOutLocal, vOutLocal, temp3, tileLength);  // v_new = beta2*v + (1-beta2)*grad^2

    // 步骤3: 偏差修正
    // m_hat = m_new / (1 - beta1^t)
    // v_hat = v_new / (1 - beta2^t)
    Divs(temp4, mOutLocal, (1.0f - beta1_power), tileLength);  // temp4 = m_hat
    Divs(temp5, vOutLocal, (1.0f - beta2_power), tileLength);  // temp5 = v_hat

    // 步骤4: 计算更新量
    // update = lr / (sqrt(v_hat) + eps) * m_hat
    Sqrt(temp6, temp5, tileLength);  // temp6 = sqrt(v_hat)
    Adds(temp6, temp6, eps, tileLength);  // temp6 = sqrt(v_hat) + eps
    Div(temp7, temp4, temp6, tileLength);  // temp7 = m_hat / (sqrt(v_hat) + eps)
    Muls(temp8, temp7, lr, tileLength);  // temp8 = lr * m_hat / (sqrt(v_hat) + eps) = update

    // 步骤5: 应用权重衰减
    // var_new = var - update - lr * weight_decay * var
    Muls(temp1, varLocal, lr * weight_decay, tileLength);  // temp1 = lr * weight_decay * var
    Sub(varOutLocal, varLocal, temp8, tileLength);  // var_new = var - update
    Sub(varOutLocal, varOutLocal, temp1, tileLength);  // var_new = var - update - lr*weight_decay*var

    // 输出入队
    queueVarOut.EnQue<T>(varOutLocal);
    queueMOut.EnQue<T>(mOutLocal);
    queueVOut.EnQue<T>(vOutLocal);

    // 释放输入队列
    queueVar.FreeTensor(varLocal);
    queueM.FreeTensor(mLocal);
    queueV.FreeTensor(vLocal);
    queueGrad.FreeTensor(gradLocal);
}

template <typename T>
__aicore__ inline void KernelApplyAdamWV2<T>::CopyOut(int32_t loopIdx)
{
    // 从输出队列中取出数据
    LocalTensor<T> varOutLocal = queueVarOut.DeQue<T>();
    LocalTensor<T> mOutLocal = queueMOut.DeQue<T>();
    LocalTensor<T> vOutLocal = queueVOut.DeQue<T>();

    // 从 UB 搬运到 GM
    uint64_t gmOffset = loopIdx * tileLength;
    DataCopy(gmVar[gmOffset], varOutLocal, tileLength);
    DataCopy(gmM[gmOffset], mOutLocal, tileLength);
    DataCopy(gmV[gmOffset], vOutLocal, tileLength);

    // 释放输出队列
    queueVarOut.FreeTensor(varOutLocal);
    queueMOut.FreeTensor(mOutLocal);
    queueVOut.FreeTensor(vOutLocal);
}

#endif // APPLY_ADAM_W_V2_KERNEL_H
