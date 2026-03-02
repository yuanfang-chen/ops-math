/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_apt.cpp
 * \brief MyApplyAdamW kernel implementation
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/my_apply_adam_w_struct.h"
#include "arch35/my_apply_adam_w_dag.h"
#include <type_traits>

using namespace AscendC;
using namespace Ops::Base;

namespace MyApplyAdamWKernel {

// TilingKey 枚举定义，用于支持不同的 Tiling 场景
enum class MyApplyAdamWTilingKey : uint32_t {
    TILING_KEY_SMALL = 0,  // 小数据量场景
    TILING_KEY_MEDIUM = 1, // 中数据量场景
    TILING_KEY_LARGE = 2,  // 大数据量场景
};

// 数据类型转换和处理专用的宏定义（fp32 累积以提升精度）
#define CAST_TO_FP32(dst, src, len) \
    if constexpr (std::is_same_v<T, half>) { \
        Cast(dst, src, RoundMode::CAST_NONE, (len)); \
    } else if constexpr (std::is_same_v<T, bfloat16_t>) { \
        Cast(dst, src, RoundMode::CAST_NONE, (len)); \
    } else { /* T is float */ \
        DataCopy(dst, src, (len) * sizeof(T)); \
    }

#define CAST_FROM_FP32(dst, src, len) \
    if constexpr (std::is_same_v<T, half>) { \
        Cast(dst, src, RoundMode::CAST_ROUND, (len)); \
    } else if constexpr (std::is_same_v<T, bfloat16_t>) { \
        Cast(dst, src, RoundMode::CAST_ROUND, (len)); \
    } else { /* T is float */ \
        DataCopy(dst, src, (len) * sizeof(T)); \
    }

// Tiling 数据结构
struct MyApplyAdamWTilingData {
    int64_t totalNum;        // 总元素数
    int64_t blockFactor;     // 每个核处理的元素数
    int64_t ubFactor;        // 每次 UB 处理的元素数
    float lr;                // 学习率
    float beta1;             // 一阶矩衰减率
    float beta2;             // 二阶矩衰减率
    float epsilon;           // 数值稳定性常数
    float weightDecay;       // 权重衰减系数
};

constexpr int64_t UB_SIZE = 128 * 1024;  // 128KB
constexpr int64_t BUFFER_NUM = 2;         // 双缓冲

template <typename T>
class MyApplyAdamWKernel {
public:
    __aicore__ inline MyApplyAdamWKernel() {}
    
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
                                 GM_ADDR workspace, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t length);
    __aicore__ inline void ProcessCompute(const LocalTensor<T> &varIn, 
                                          const LocalTensor<T> &mIn, 
                                          const LocalTensor<T> &vIn, 
                                          const LocalTensor<T> &gradIn,
                                          LocalTensor<T> &varOut, 
                                          LocalTensor<T> &mOut, 
                                          LocalTensor<T> &vOut, 
                                          int64_t length);
    __aicore__ inline void CopyOut(int64_t offset, int64_t length);

private:
    TPipe pipe;
    
    // 输入队列（双缓冲）
    TQue<TPosition::VECIN, BUFFER_NUM> varInQueue;
    TQue<TPosition::VECIN, BUFFER_NUM> mInQueue;
    TQue<TPosition::VECIN, BUFFER_NUM> vInQueue;
    TQue<TPosition::VECIN, BUFFER_NUM> gradInQueue;
    
    // 输出队列（双缓冲）
    TQue<TPosition::VECOUT, BUFFER_NUM> varOutQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> mOutQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> vOutQueue;
    
    // 临时缓冲区（用于内部 fp32 计算提升精度）
    TBuf<TPosition::VECCALC> varFp32Tmp;
    TBuf<TPosition::VECCALC> mFp32Tmp;
    TBuf<TPosition::VECCALC> vFp32Tmp;
    TBuf<TPosition::VECCALC> gradFp32Tmp;
    TBuf<TPosition::VECCALC> mOutFp32Tmp;
    TBuf<TPosition::VECCALC> vOutFp32Tmp;
    TBuf<TPosition::VECCALC> varOutFp32Tmp;
    
    // 临时计算缓冲区
    TBuf<TPosition::VECCALC> tmpBuf1, tmpBuf2, tmpBuf3;
    TBuf<TPosition::VECCALC> gradSqFp32Buf, vSqrtFp32Buf;
    
    // 全局内存地址
    GlobalTensor<T> varGm;
    GlobalTensor<T> mGm;
    GlobalTensor<T> vGm;
    GlobalTensor<T> gradGm;
    
    // Tiling 参数
    int64_t blockIdx = 0;
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    int64_t blockOffset = 0;
    int64_t numPerCore = 0;
    int64_t tailNum = 0;
    
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1e-8f;
    float weightDecay = 0.01f;
};

template <typename T>
__aicore__ inline void MyApplyAdamWKernel<T>::Init(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // 解析 Tiling 数据
    MyApplyAdamWTilingData* tilingData = reinterpret_cast<MyApplyAdamWTilingData*>(tiling);
    totalNum = tilingData->totalNum;
    blockFactor = tilingData->blockFactor;
    ubFactor = tilingData->ubFactor;
    lr = tilingData->lr;
    beta1 = tilingData->beta1;
    beta2 = tilingData->beta2;
    epsilon = tilingData->epsilon;
    weightDecay = tilingData->weightDecay;
    
    // 获取当前核 ID 和计算范围
    blockIdx = GetBlockIdx();
    int64_t coreNum = GetBlockDim();
    
    // 计算每个核处理的数据范围
    numPerCore = totalNum / coreNum;
    int64_t remainder = totalNum % coreNum;
    
    if (blockIdx < remainder) {
        numPerCore += 1;
        blockOffset = blockIdx * numPerCore;
    } else {
        blockOffset = blockIdx * numPerCore + remainder;
    }
    
    // 限制当前核实际处理的数量
    if (blockOffset + numPerCore > totalNum) {
        numPerCore = totalNum - blockOffset;
    }
    
    // 确保当前核有数据处理
    if (blockOffset >= totalNum) {
        numPerCore = 0;
    }
    
    // 计算当前块的尾部元素数
    tailNum = numPerCore % ubFactor;
    
    // 初始化全局内存
    varGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(var), totalNum);
    mGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(m), totalNum);
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(v), totalNum);
    gradGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grad), totalNum);
    
    // 初始化队列（为双缓冲优化调整大小）
    pipe.InitBuffer(varInQueue, BUFFER_NUM, ubFactor * sizeof(T));
    pipe.InitBuffer(mInQueue, BUFFER_NUM, ubFactor * sizeof(T));
    pipe.InitBuffer(vInQueue, BUFFER_NUM, ubFactor * sizeof(T));
    pipe.InitBuffer(gradInQueue, BUFFER_NUM, ubFactor * sizeof(T));
    pipe.InitBuffer(varOutQueue, BUFFER_NUM, ubFactor * sizeof(T));
    pipe.InitBuffer(mOutQueue, BUFFER_NUM, ubFactor * sizeof(T));
    pipe.InitBuffer(vOutQueue, BUFFER_NUM, ubFactor * sizeof(T));
    
    // 初始化临时缓冲区（fp32精度内部计算）
    pipe.InitBuffer(varFp32Tmp, ubFactor * sizeof(float));
    pipe.InitBuffer(mFp32Tmp, ubFactor * sizeof(float));
    pipe.InitBuffer(vFp32Tmp, ubFactor * sizeof(float));
    pipe.InitBuffer(gradFp32Tmp, ubFactor * sizeof(float));
    pipe.InitBuffer(mOutFp32Tmp, ubFactor * sizeof(float));
    pipe.InitBuffer(vOutFp32Tmp, ubFactor * sizeof(float));
    pipe.InitBuffer(varOutFp32Tmp, ubFactor * sizeof(float));
    
    // 初始化计算缓冲区
    pipe.InitBuffer(tmpBuf1, ubFactor * sizeof(float));
    pipe.InitBuffer(tmpBuf2, ubFactor * sizeof(float));
    pipe.InitBuffer(tmpBuf3, ubFactor * sizeof(float));
    pipe.InitBuffer(gradSqFp32Buf, ubFactor * sizeof(float));
    pipe.InitBuffer(vSqrtFp32Buf, ubFactor * sizeof(float));
}

template <typename T>
__aicore__ inline void MyApplyAdamWKernel<T>::CopyIn(int64_t offset, int64_t length)
{
    // 分配输入缓冲区
    LocalTensor<T> varIn = varInQueue.AllocTensor<T>();
    LocalTensor<T> mIn = mInQueue.AllocTensor<T>();
    LocalTensor<T> vIn = vInQueue.AllocTensor<T>();
    LocalTensor<T> gradIn = gradInQueue.AllocTensor<T>();
    
    // 从 GM 拷贝数据到 UB
    DataCopy(varIn, varGm[offset], length);
    DataCopy(mIn, mGm[offset], length);
    DataCopy(vIn, vGm[offset], length);
    DataCopy(gradIn, gradGm[offset], length);
    
    // 将数据放入队列
    varInQueue.EnQue(varIn);
    mInQueue.EnQue(mIn);
    vInQueue.EnQue(vIn);
    gradInQueue.EnQue(gradIn);
}

template <typename T>
__aicore__ inline void MyApplyAdamWKernel<T>::ProcessCompute(
    const LocalTensor<T> &varIn, 
    const LocalTensor<T> &mIn, 
    const LocalTensor<T> &vIn, 
    const LocalTensor<T> &gradIn,
    LocalTensor<T> &varOut, 
    LocalTensor<T> &mOut, 
    LocalTensor<T> &vOut, 
    int64_t length)
{
    // 获取临时缓冲区（用于高精度内部计算，同时优化内存模式）
    LocalTensor<float> varFp32 = varFp32Tmp.Get<float>();
    LocalTensor<float> mFp32 = mFp32Tmp.Get<float>();
    LocalTensor<float> vFp32 = vFp32Tmp.Get<float>();
    LocalTensor<float> gradFp32 = gradFp32Tmp.Get<float>();
    LocalTensor<float> mOutFp32 = mOutFp32Tmp.Get<float>();
    LocalTensor<float> vOutFp32 = vOutFp32Tmp.Get<float>();
    LocalTensor<float> varOutFp32 = varOutFp32Tmp.Get<float>();
    
    // 获取计算缓冲区
    LocalTensor<float> tmp1 = tmpBuf1.Get<float>();
    LocalTensor<float> tmp2 = tmpBuf2.Get<float>();
    LocalTensor<float> tmp3 = tmpBuf3.Get<float>();
    LocalTensor<float> gradSqFp32 = gradSqFp32Buf.Get<float>();
    LocalTensor<float> vSqrtFp32 = vSqrtFp32Buf.Get<float>();
    
    // 将输入数据转换为 fp32 进行精确计算，优化数据访问模式
    CAST_TO_FP32(varFp32, varIn, length);
    CAST_TO_FP32(mFp32, mIn, length);
    CAST_TO_FP32(vFp32, vIn, length);
    CAST_TO_FP32(gradFp32, gradIn, length);
    
    // 计算常量
    float oneMinusBeta1 = 1.0f - beta1;
    float oneMinusBeta2 = 1.0f - beta2;
    
    // Step 1: m_new = beta1 * m + (1 - beta1) * grad
    // 向量化加速计算 - 并行处理多个元素
    Muls(mOutFp32, mFp32, beta1, length);
    Muls(tmp1, gradFp32, oneMinusBeta1, length);
    Add(mOutFp32, mOutFp32, tmp1, length);
    
    // Step 2: v_new = beta2 * v + (1 - beta2) * grad^2
    // 优化乘法序列 - 提高ALU利用
    Mul(gradSqFp32, gradFp32, gradFp32, length);
    Muls(vOutFp32, vFp32, beta2, length);
    Muls(tmp1, gradSqFp32, oneMinusBeta2, length);
    Add(vOutFp32, vOutFp32, tmp1, length);
    
    // Step 3: var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
    // 使用流水线式操作 - 减少内存依赖
    Sqrt(vSqrtFp32, vOutFp32, length);
    Adds(vSqrtFp32, vSqrtFp32, epsilon, length);
    Div(tmp1, mOutFp32, vSqrtFp32, length);
    Muls(tmp2, varFp32, weightDecay, length);
    Add(tmp3, tmp1, tmp2, length);
    Muls(tmp1, tmp3, lr, length);
    Sub(varOutFp32, varFp32, tmp1, length);

    // 将计算结果转换回原数据类型，优化对齐方式
    CAST_FROM_FP32(varOut, varOutFp32, length);
    CAST_FROM_FP32(mOut, mOutFp32, length);
    CAST_FROM_FP32(vOut, vOutFp32, length);
}

template <typename T>
__aicore__ inline void MyApplyAdamWKernel<T>::CopyOut(int64_t offset, int64_t length)
{
    // 从队列获取输出数据
    LocalTensor<T> varOut = varOutQueue.DeQue<T>();
    LocalTensor<T> mOut = mOutQueue.DeQue<T>();
    LocalTensor<T> vOut = vOutQueue.DeQue<T>();
    
    // 从 UB 拷贝数据到 GM
    DataCopy(varGm[offset], varOut, length);
    DataCopy(mGm[offset], mOut, length);
    DataCopy(vGm[offset], vOut, length);
    
    // 释放输出缓冲区
    varOutQueue.FreeTensor(varOut);
    mOutQueue.FreeTensor(mOut);
    vOutQueue.FreeTensor(vOut);
}

template <typename T>
__aicore__ inline void MyApplyAdamWKernel<T>::Process()
{
    if (numPerCore <= 0) {
        return;
    }
    
    int64_t processedCount = 0;
    int64_t remainingCount = numPerCore;
    
    // 初始化第一个数据块的加载
    int64_t currentBlockSize = (remainingCount > ubFactor) ? ubFactor : remainingCount;
    int64_t currentOffset = blockOffset + processedCount;
    
    // 预加载第一个块数据（第一阶段）
    CopyIn(currentOffset, currentBlockSize);
    
    // 更新处理状态
    processedCount += currentBlockSize;
    remainingCount -= currentBlockSize;
    
    // 初始化缓冲区索引来跟踪流水线状态
    TQue<QuePosition::VECIN, BUFFER_NUM> prevVarInQue, prevMInQue, prevVInQue, prevGradInQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> prevVarOutQue, prevMOutQue, prevVOutQue;

    while (remainingCount > 0) {
        // 计算下一个要处理的数据块
        int64_t nextBlockSize = (remainingCount > ubFactor) ? ubFactor : remainingCount;
        int64_t nextOffset = blockOffset + processedCount;
        
        // 准备当前预加载的数据块进行处理（第二阶段）
        LocalTensor<T> varIn = varInQueue.DeQue<T>();
        LocalTensor<T> mIn = mInQueue.DeQue<T>();
        LocalTensor<T> vIn = vInQueue.DeQue<T>();
        LocalTensor<T> gradIn = gradInQueue.DeQue<T>();
        
        // 分配输出缓冲区
        LocalTensor<T> varOut = varOutQueue.AllocTensor<T>();
        LocalTensor<T> mOut = mOutQueue.AllocTensor<T>();
        LocalTensor<T> vOut = vOutQueue.AllocTensor<T>();
        
        // 管道等待以使当前计算与内存访问并行 -- 同步机制
        pipe_barrier(PIPE_V);
        
        // 执行计算（第三阶段）
        ProcessCompute(varIn, mIn, vIn, gradIn, varOut, mOut, vOut, currentBlockSize);
        
        // 将计算好的结果加入输出队列
        varOutQueue.EnQue<T>(varOut);
        mOutQueue.EnQue<T>(mOut);
        vOutQueue.EnQue<T>(vOut);
        
        // 预加载下一阶段的输入数据（第一阶段）
        CopyIn(nextOffset, nextBlockSize);
        
        // 执行输出拷贝（从上一次循环的结果）
        if (!prevVarInQue.IsEmpty()) {
            LocalTensor<T> prevVarIn = prevVarInQue.DeQue<T>();
            LocalTensor<T> prevMIn = prevMInQue.DeQue<T>();
            LocalTensor<T> prevVIn = prevVInQue.DeQue<T>();
            LocalTensor<T> prevGradIn = prevGradInQue.DeQue<T>();
            
            LocalTensor<T> prevVarOut = prevVarOutQue.DeQue<T>();
            LocalTensor<T> prevMOut = prevMOutQue.DeQue<T>();
            LocalTensor<T> prevVOut = prevVOutQue.DeQue<T>();
            
            int64_t prevOffset = nextOffset - currentBlockSize;  // 之前的offset
            
            // 确保在拷贝之前完成计算
            pipe_barrier(PIPE_V);
            CopyOut(prevOffset, currentBlockSize);
            
            prevVarInQue.FreeTensor(prevVarIn);
            prevMInQue.FreeTensor(prevMIn);
            prevVInQue.FreeTensor(prevVIn);
            prevGradInQue.FreeTensor(prevGradIn);
            
            prevVarOutQue.FreeTensor(prevVarOut);
            prevMOutQue.FreeTensor(prevMOut);
            prevVOutQue.FreeTensor(prevVOut);
        }
        
        // 缓存当前的输入队列以用于后续的输出处理
        prevVarInQue = varInQueue;
        prevMInQue = mInQueue;
        prevVInQue = vInQueue;
        prevGradInQue = gradInQueue;
        prevVarOutQue = varOutQueue;
        prevMOutQue = mOutQueue;
        prevVOutQue = vOutQueue;
        
        // 更新当前块大小以用于下一轮的输出操作
        currentBlockSize = nextBlockSize;
        processedCount += nextBlockSize;
        remainingCount -= nextBlockSize;
    }
    
    // 处理最后一个（当前）块的输出
    if (!prevVarInQue.IsEmpty()) {
        LocalTensor<T> prevVarIn = prevVarInQue.DeQue<T>();
        LocalTensor<T> prevMIn = prevMInQue.DeQue<T>();
        LocalTensor<T> prevVIn = prevVInQue.DeQue<T>();
        LocalTensor<T> prevGradIn = prevGradInQue.DeQue<T>();
        
        LocalTensor<T> prevVarOut = prevVarOutQue.DeQue<T>();
        LocalTensor<T> prevMOut = prevMOutQue.DeQue<T>();
        LocalTensor<T> prevVOut = prevVOutQue.DeQue<T>();
        
        int64_t finalOffset = blockOffset + processedCount - currentBlockSize;
        
        pipe_barrier(PIPE_V);   // 确保最后一次计算已完成
        CopyOut(finalOffset, currentBlockSize);
        
        prevVarInQue.FreeTensor(prevVarIn);
        prevMInQue.FreeTensor(prevMIn);
        prevVInQue.FreeTensor(prevVIn);
        prevGradInQue.FreeTensor(prevGradIn);
        
        prevVarOutQue.FreeTensor(prevVarOut);
        prevMOutQue.FreeTensor(prevMOut);
        prevVOutQue.FreeTensor(prevVOut);
    }
    
    // 处理尾块（如果有），使用单缓冲处理
    int64_t tailElements = numPerCore % ubFactor;
    int64_t coreTotalProcessed = (numPerCore / ubFactor) * ubFactor;  // 完整块处理的总数
    
    if (tailElements > 0 && coreTotalProcessed < numPerCore) {
        int64_t tailOffset = blockOffset + coreTotalProcessed;
        CopyIn(tailOffset, tailElements);
        pipe_barrier(PIPE_V);
        
        LocalTensor<T> varIn = varInQueue.DeQue<T>();
        LocalTensor<T> mIn = mInQueue.DeQue<T>();
        LocalTensor<T> vIn = vInQueue.DeQue<T>();
        LocalTensor<T> gradIn = gradInQueue.DeQue<T>();
        
        LocalTensor<T> varOut = varOutQueue.AllocTensor<T>();
        LocalTensor<T> mOut = mOutQueue.AllocTensor<T>();
        LocalTensor<T> vOut = vOutQueue.AllocTensor<T>();
        
        ProcessCompute(varIn, mIn, vIn, gradIn, varOut, mOut, vOut, tailElements);
        
        varOutQueue.EnQue<T>(varOut);
        mOutQueue.EnQue<T>(mOut);
        vOutQueue.EnQue<T>(vOut);
        
        CopyOut(tailOffset, tailElements);
        
        // 释放所有使用的tensor
        varInQueue.FreeTensor(varIn);
        mInQueue.FreeTensor(mIn);
        vInQueue.FreeTensor(vIn);
        gradInQueue.FreeTensor(gradIn);
        
        varOutQueue.FreeTensor(varOut);
        mOutQueue.FreeTensor(mOut);
        vOutQueue.FreeTensor(vOut);
    }
}

} // namespace MyApplyAdamWKernel

// 针对不同 TilingKey 和数据类型的特化实现
extern "C" __global__ __aicore__ void my_apply_adam_w_small_f16(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DATA_WITH_STRUCT_SIZE(MyApplyAdamWKernel::MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWKernel::MyApplyAdamWTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // 使用编译时特化 fp16 数据类型
    MyApplyAdamWKernel::MyApplyAdamWKernel<half> op;
    op.Init(var, m, v, grad, workspace, tiling);
    op.Process();
}

extern "C" __global__ __aicore__ void my_apply_adam_w_small_f32(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DATA_WITH_STRUCT_SIZE(MyApplyAdamWKernel::MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWKernel::MyApplyAdamWTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // 使用编译时特化 fp32 数据类型
    MyApplyAdamWKernel::MyApplyAdamWKernel<float> op;
    op.Init(var, m, v, grad, workspace, tiling);
    op.Process();
}

extern "C" __global__ __aicore__ void my_apply_adam_w_small_b16(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DATA_WITH_STRUCT_SIZE(MyApplyAdamWKernel::MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWKernel::MyApplyAdamWTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // 使用编译时特化 bf16 数据类型
    MyApplyAdamWKernel::MyApplyAdamWKernel<bfloat16_t> op;
    op.Init(var, m, v, grad, workspace, tiling);
    op.Process();
}

extern "C" __global__ __aicore__ void my_apply_adam_w_medium_f16(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DATA_WITH_STRUCT_SIZE(MyApplyAdamWKernel::MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWKernel::MyApplyAdamWTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // 使用编译时特化 fp16 数据类型
    MyApplyAdamWKernel::MyApplyAdamWKernel<half> op;
    op.Init(var, m, v, grad, workspace, tiling);
    op.Process();
}

extern "C" __global__ __aicore__ void my_apply_adam_w_medium_f32(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DATA_WITH_STRUCT_SIZE(MyApplyAdamWKernel::MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWKernel::MyApplyAdamWTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // 使用编译时特化 fp32 数据类型
    MyApplyAdamWKernel::MyApplyAdamWKernel<float> op;
    op.Init(var, m, v, grad, workspace, tiling);
    op.Process();
}

extern "C" __global__ __aicore__ void my_apply_adam_w_medium_b16(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DATA_WITH_STRUCT_SIZE(MyApplyAdamWKernel::MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWKernel::MyApplyAdamWTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // 使用编译时特化 bf16 数据类型
    MyApplyAdamWKernel::MyApplyAdamWKernel<bfloat16_t> op;
    op.Init(var, m, v, grad, workspace, tiling);
    op.Process();
}

extern "C" __global__ __aicore__ void my_apply_adam_w_large_f16(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DATA_WITH_STRUCT_SIZE(MyApplyAdamWKernel::MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWKernel::MyApplyAdamWTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // 使用编译时特化 fp16 数据类型
    MyApplyAdamWKernel::MyApplyAdamWKernel<half> op;
    op.Init(var, m, v, grad, workspace, tiling);
    op.Process();
}

extern "C" __global__ __aicore__ void my_apply_adam_w_large_f32(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DATA_WITH_STRUCT_SIZE(MyApplyAdamWKernel::MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWKernel::MyApplyAdamWTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // 使用编译时特化 fp32 数据类型
    MyApplyAdamWKernel::MyApplyAdamWKernel<float> op;
    op.Init(var, m, v, grad, workspace, tiling);
    op.Process();
}

extern "C" __global__ __aicore__ void my_apply_adam_w_large_b16(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DATA_WITH_STRUCT_SIZE(MyApplyAdamWKernel::MyApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamWKernel::MyApplyAdamWTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // 使用编译时特化 bf16 数据类型
    MyApplyAdamWKernel::MyApplyAdamWKernel<bfloat16_t> op;
    op.Init(var, m, v, grad, workspace, tiling);
    op.Process();
}