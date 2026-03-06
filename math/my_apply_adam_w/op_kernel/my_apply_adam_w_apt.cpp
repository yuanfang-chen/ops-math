/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_apt.cpp
 * \brief my_apply_adam_w kernel
 */

#include "kernel_operator.h"
#include "arch35/my_apply_adam_w_dag.h"
#include "arch35/my_apply_adam_w_struct.h"

using namespace AscendC;
using namespace Ops::Base;

template <uint64_t schMode>
__global__ __aicore__ void my_apply_adam_w(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // Get tiling data
    auto tilingData = reinterpret_cast<MyApplyAdamWTilingData*>(tiling);
    
    if (tilingData->totalLength == 0) {
        return;
    }

    // Get scalar parameters
    float lrVal = tilingData->lr;
    float beta1Val = tilingData->beta1;
    float beta2Val = tilingData->beta2;
    float epsVal = tilingData->eps;
    float weightDecayVal = tilingData->weight_decay;
    float beta1PowerVal = tilingData->beta1_power;
    float beta2PowerVal = tilingData->beta2_power;

    // Calculate block offset
    uint32_t blockIdx = GetBlockIdx();
    uint32_t blockDim = GetBlockDim();
    int64_t totalLength = tilingData->totalLength;
    int64_t blockLength = totalLength / blockDim;
    int64_t offset = blockIdx * blockLength;
    
    // Handle last block
    if (blockIdx == blockDim - 1) {
        blockLength = totalLength - offset;
    }
    
    if (blockLength <= 0) {
        return;
    }

    // Get local tensors
    LocalTensor<float> varLocal = reinterpret_cast<float*>(workspace);
    LocalTensor<float> mLocal = varLocal + blockLength;
    LocalTensor<float> vLocal = mLocal + blockLength;
    LocalTensor<float> gradLocal = vLocal + blockLength;
    LocalTensor<float> varOutLocal = gradLocal + blockLength;
    LocalTensor<float> mOutLocal = varOutLocal + blockLength;
    LocalTensor<float> vOutLocal = mOutLocal + blockLength;

    // Copy input data from GM to UB
    DataCopy(varLocal, reinterpret_cast<float*>(var) + offset, blockLength);
    DataCopy(mLocal, reinterpret_cast<float*>(m) + offset, blockLength);
    DataCopy(vLocal, reinterpret_cast<float*>(v) + offset, blockLength);
    DataCopy(gradLocal, reinterpret_cast<float*>(grad) + offset, blockLength);

    // Compute using DAG
    MyApplyAdamWDag::MyApplyAdamWOp<float> op;
    op.Process(varLocal, mLocal, vLocal, gradLocal, 
               varOutLocal, mOutLocal, vOutLocal,
               lrVal, beta1Val, beta2Val, epsVal, weightDecayVal,
               beta1PowerVal, beta2PowerVal, blockLength);

    // Copy output data back to GM
    DataCopy(reinterpret_cast<float*>(var) + offset, varOutLocal, blockLength);
    DataCopy(reinterpret_cast<float*>(m) + offset, mOutLocal, blockLength);
    DataCopy(reinterpret_cast<float*>(v) + offset, vOutLocal, blockLength);
}

// FP16 kernel
template <uint64_t schMode>
__global__ __aicore__ void my_apply_adam_w_half(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // Get tiling data
    auto tilingData = reinterpret_cast<MyApplyAdamWTilingData*>(tiling);
    
    if (tilingData->totalLength == 0) {
        return;
    }

    // Get scalar parameters
    float lrVal = tilingData->lr;
    float beta1Val = tilingData->beta1;
    float beta2Val = tilingData->beta2;
    float epsVal = tilingData->eps;
    float weightDecayVal = tilingData->weight_decay;
    float beta1PowerVal = tilingData->beta1_power;
    float beta2PowerVal = tilingData->beta2_power;

    // Calculate block offset
    uint32_t blockIdx = GetBlockIdx();
    uint32_t blockDim = GetBlockDim();
    int64_t totalLength = tilingData->totalLength;
    int64_t blockLength = totalLength / blockDim;
    int64_t offset = blockIdx * blockLength;
    
    // Handle last block
    if (blockIdx == blockDim - 1) {
        blockLength = totalLength - offset;
    }
    
    if (blockLength <= 0) {
        return;
    }

    // Get FP16 local tensors
    LocalTensor<half> varLocal = reinterpret_cast<half*>(workspace);
    LocalTensor<half> mLocal = varLocal + blockLength;
    LocalTensor<half> vLocal = mLocal + blockLength;
    LocalTensor<half> gradLocal = vLocal + blockLength;
    LocalTensor<half> varOutLocal = gradLocal + blockLength;
    LocalTensor<half> mOutLocal = varOutLocal + blockLength;
    LocalTensor<half> vOutLocal = mOutLocal + blockLength;

    // Copy input data from GM to UB
    DataCopy(varLocal, reinterpret_cast<half*>(var) + offset, blockLength);
    DataCopy(mLocal, reinterpret_cast<half*>(m) + offset, blockLength);
    DataCopy(vLocal, reinterpret_cast<half*>(v) + offset, blockLength);
    DataCopy(gradLocal, reinterpret_cast<half*>(grad) + offset, blockLength);

    // Compute using DAG
    MyApplyAdamWDag::MyApplyAdamWOp<half> op;
    op.Process(varLocal, mLocal, vLocal, gradLocal, 
               varOutLocal, mOutLocal, vOutLocal,
               lrVal, beta1Val, beta2Val, epsVal, weightDecayVal,
               beta1PowerVal, beta2PowerVal, blockLength);

    // Copy output data back to GM
    DataCopy(reinterpret_cast<half*>(var) + offset, varOutLocal, blockLength);
    DataCopy(reinterpret_cast<half*>(m) + offset, mOutLocal, blockLength);
    DataCopy(reinterpret_cast<half*>(v) + offset, vOutLocal, blockLength);
}
