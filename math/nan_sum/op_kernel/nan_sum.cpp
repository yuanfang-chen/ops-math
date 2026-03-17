/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nan_sum.cpp
 * \brief nan_sum kernel 入口（arch32 架构）
 * 
 * 模板参数说明：
 *   - D_T: 数据类型 (float)
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "nan_sum_tiling_data.h"
#include "nan_sum_tiling_key.h"

using namespace AscendC;

/**
 * @brief NaN 检测与替换
 * 
 * 实现原理：
 * - NaN 的特性：NaN != NaN 永远为 true
 * - 使用 Compare 生成 NaN mask
 * - 使用 Select 进行替换
 */
template<typename T>
__aicore__ inline void ReplaceNaN(LocalTensor<T>& dst, const LocalTensor<T>& src, 
                                   uint32_t count, LocalTensor<uint8_t>& maskBuf) {
    // 1. 检测 NaN: NaN != NaN 为 true
    Compare(maskBuf, src, src, AscendC::CMPMODE::NE, count);
    
    // 2. Select 替换 NaN: mask=1(NaN)→选择scalar 0, mask=0(正常值)→选择src
    Select(dst, maskBuf, src, static_cast<T>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
}

/**
 * @brief 向量归约求和
 */
template<typename T>
__aicore__ inline void VectorReduceSum(LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    // 简单的串行归约
    T result = static_cast<T>(0);
    for (uint32_t i = 0; i < count; ++i) {
        T val = src.GetValue(i);
        result = result + val;
    }
    dst.SetValue(0, result);
}

/**
 * @brief AR 模板 - 全载 Kernel 实现
 */
template<typename T>
class NanSumKernel {
public:
    __aicore__ inline NanSumKernel() {}
    
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, const NanSumTilingData* tilingData);
    __aicore__ inline void Process();

private:
    GlobalTensor<T> inputGm;
    GlobalTensor<T> outputGm;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TQue<QuePosition::VECCALC, 1> tmpQueue;
    TQue<QuePosition::VECCALC, 1> maskQueue;
    
    const NanSumTilingData* tilingData;
};

template<typename T>
__aicore__ inline void NanSumKernel<T>::Init(GM_ADDR input, GM_ADDR output, const NanSumTilingData* tiling)
{
    tilingData = tiling;
    
    // 设置 GM buffer
    inputGm.SetGlobalBuffer((__gm__ T*)input, tilingData->totalLength);
    outputGm.SetGlobalBuffer((__gm__ T*)output, tilingData->a1Length);
    
    // 初始化 Buffer
    pipe.InitBuffer(inputQueue, 1, tilingData->rLength * sizeof(T));
    pipe.InitBuffer(outputQueue, 1, sizeof(T));
    pipe.InitBuffer(tmpQueue, 1, tilingData->rLength * sizeof(T));
    pipe.InitBuffer(maskQueue, 1, tilingData->maskBufSize);
    
    // Debug: 打印 tiling 参数
    printf("[kernel] NanSumKernel Init: totalLength=%u, a1Length=%u, rLength=%u, blockDim=%u, tilesPerCore=%u, maskBufSize=%u\r\n",
           tilingData->totalLength, tilingData->a1Length, tilingData->rLength, 
           tilingData->blockDim, tilingData->tilesPerCore, tilingData->maskBufSize);
}

template<typename T>
__aicore__ inline void NanSumKernel<T>::Process()
{
    printf("[kernel] Process: start, a1Length=%u\r\n", tilingData->a1Length);
    
    // 多核循环
    uint32_t coreId = AscendC::GetBlockIdx();
    uint32_t startRow = coreId * tilingData->tilesPerCore;
    uint32_t endRow = (coreId == tilingData->blockDim - 1) ?
                      tilingData->a1Length : startRow + tilingData->tilesPerCore;

    printf("[kernel] Process: coreId=%u, startRow=%u, endRow=%u\r\n", coreId, startRow, endRow);

    for (uint32_t a1 = startRow; a1 < endRow; ++a1) {
        printf("[kernel] Process: processing a1=%u, rLength=%u\r\n", a1, tilingData->rLength);
        
        // 1. 分配 LocalTensor
        LocalTensor<T> xLocal = inputQueue.AllocTensor<T>();
        LocalTensor<T> resultLocal = outputQueue.AllocTensor<T>();
        LocalTensor<T> tmpLocal = tmpQueue.AllocTensor<T>();
        LocalTensor<uint8_t> maskLocal = maskQueue.AllocTensor<uint8_t>();
        
        printf("[kernel] Process: allocated tensors\r\n");
        
        // 2. 数据搬运 GM → UB
        uint16_t srcSize = static_cast<uint16_t>(tilingData->rLength * sizeof(T));
        DataCopyPad(xLocal, inputGm[a1 * tilingData->rLength], 
                    {1, srcSize, 0, 0}, {false, 0, 0, 0});
        
        printf("[kernel] Process: data copied GM to UB\r\n");
        
        // 3. NaN 替换
        ReplaceNaN<T>(xLocal, xLocal, tilingData->rLength, maskLocal);
        
        printf("[kernel] Process: NaN replaced\r\n");
        
        // 4. 归约求和
        VectorReduceSum<T>(resultLocal, xLocal, tilingData->rLength);
        
        printf("[kernel] Process: reduce sum done\r\n");
        
        // 5. 数据搬运 UB → GM
        DataCopyPad(outputGm[a1], resultLocal, {1, static_cast<uint16_t>(sizeof(T)), 0, 0});
        
        printf("[kernel] Process: data copied UB to GM\r\n");
        
        // 6. 释放 buffer
        inputQueue.FreeTensor(xLocal);
        outputQueue.FreeTensor(resultLocal);
        tmpQueue.FreeTensor(tmpLocal);
        maskQueue.FreeTensor(maskLocal);
        
        printf("[kernel] Process: freed tensors, a1 done\r\n");
    }
    
    printf("[kernel] Process: done\r\n");
}

// Kernel 入口 - 迭代一只支持 float
// 注意：需要接受 dims 参数（与 reduce_sum 一致）
template <typename D_T>
__global__ __aicore__ void nan_sum(GM_ADDR input, GM_ADDR dims, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    printf("[kernel] nan_sum: entry, input=%p, dims=%p, output=%p, workspace=%p, tiling=%p\r\n", 
           input, dims, output, workspace, tiling);
    
    // 算子在 AICORE 上执行，无需检查 core type
    
    // 检查 workspace 是否有效
    if (workspace == nullptr) {
        printf("[kernel] nan_sum: workspace is nullptr\r\n");
    }
    
    // 设置系统 workspace
    printf("[kernel] nan_sum: calling SetSysWorkspace\r\n");
    SetSysWorkspace(workspace);
    printf("[kernel] nan_sum: SetSysWorkspace done\r\n");
    
    printf("[kernel] nan_sum: calling GET_TILING_DATA_WITH_STRUCT\r\n");
    
    // 方式1：使用 REGISTER_TILING_DEFAULT + GET_TILING_DATA 获取
    // 注意：这种方式需要在编译时固定 tiling data 大小
    NanSumTilingData tilingDataLocal;
    
    // 从tiling buffer中读取数据
    // 注意：需要使用正确的偏移来读取
    printf("[kernel] nan_sum: reading tiling data from address %p\r\n", tiling);
    
    // 打印前16个字节的原始数据用于调试
    uint32_t* tilingPtr = (uint32_t*)tiling;
    printf("[kernel] nan_sum: raw tiling data[0]=%u, [1]=%u, [2]=%u, [3]=%u\r\n",
           tilingPtr[0], tilingPtr[1], tilingPtr[2], tilingPtr[3]);
    
    // 使用 GET_TILING_DATA 宏获取
    GET_TILING_DATA(NanSumTilingData, tilingDataLocal, tiling);
    
    printf("[kernel] nan_sum: tiling data loaded, totalLength=%u, a1Length=%u, rLength=%u, blockDim=%u, dtype=%u\r\n", 
           tilingDataLocal.totalLength, tilingDataLocal.a1Length, tilingDataLocal.rLength, 
           tilingDataLocal.blockDim, tilingDataLocal.dtype);
    
    // 检查 dtype 是否匹配
    if (tilingDataLocal.dtype != 1) {  // 1 = FP32
        printf("[kernel] ERROR: dtype mismatch! expected FP32(1), got %u\r\n", tilingDataLocal.dtype);
    }
    
    NanSumKernel<D_T> op;
    printf("[kernel] nan_sum: creating NanSumKernel instance\r\n");
    op.Init(input, output, &tilingDataLocal);
    printf("[kernel] nan_sum: calling Process\r\n");
    op.Process();
    printf("[kernel] nan_sum: Process done\r\n");
}
