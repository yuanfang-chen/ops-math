/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_test.h"
#include "kernel_tiling/kernel_tiling.h"
#include "common/shapedef.h"
#include "op_register/attr崧.h"
#include "ops_ascend/kernel/acl_op_compute_define.h"

namespace OpApiTest {
OP_PROTO_DEFINE("MyApplyAdamW")
    .NumInputs(4)
    .NumOutputs(3)
    .AttrTensorDesc({{0, ACL_TENSOR_ATTR_INDEX_INPUT_DESC},
                     {1, ACL_TENSOR_ATTR_INDEX_INPUT_DESC},
                     {2, ACL_TENSOR_ATTR_INDEX_INPUT_DESC},
                     {3, ACL_TENSOR_ATTR_INDEX_INPUT_DESC}})
    .AttrTensorName({"var", "m", "v", "grad"})
    .AttrNameValue({
        {"lr", ACL_ATTR_ATTR_DEF},
        {"beta1", ACL_ATTR_ATTR_DEF},
        {"beta2", ACL_ATTR_ATTR_DEF},
        {"epsilon", ACL_ATTR_ATTR_DEF},
        {"weight_decay", ACL_ATTR_ATTR_DEF}});
}  // namespace OpApiTest

bool GetMyApplyAdamWTiling(const std::vector<DomPtr> &ops,
                            const std::vector<GraphDesc> &inputDescs,
                            const std::vector<GraphDesc> &outputDescs,
                            const NamedArgList &attrs,
                            std::vector<TilingInfo> &tilingResult)
{
    // 获取输入输出张量参数
    int64_t totalNum = GetTensorLength(inputDescs[0].desc);  // 从var获取长度
    int64_t dataTypeInt = GetDataType(inputDescs[0].desc);
    
    // 确定数据类型：0=fp16, 1=fp32, 2=bf16
    int64_t dtypeIndicator = 0;
    if (dataTypeInt == 0) { // DT_FLOAT16
        dtypeIndicator = 0;
    } else if (dataTypeInt == 1) { // DT_FLOAT
        dtypeIndicator = 1;
    } else if (dataTypeInt == 17) { // DT_BF16
        dtypeIndicator = 2;
    } else {
        dtypeIndicator = 1; // 默认使用fp32
    }
    
    // 从属性获取参数
    float lr = attrs.at("lr").get().float32();
    float beta1 = attrs.count("beta1") > 0 ? attrs.at("beta1").get().float32() : 0.9f;
    float beta2 = attrs.count("beta2") > 0 ? attrs.at("beta2").get().float32() : 0.999f;
    float epsilon = attrs.count("epsilon") > 0 ? attrs.at("epsilon").get().float32() : 1e-8f;
    float weight_decay = attrs.count("weight_decay") > 0 ? attrs.at("weight_decay").get().float32() : 0.01f;
    
    // Tiling策略设计
    int64_t usedCoreNum = 24;  // max cores for A100
    int64_t blockLen = totalNum / usedCoreNum;
    
    if (blockLen < 1024) blockLen = 1024;  // 确保最小区块大小
    blockLen = (blockLen + 31) & ~31;      // 对齐到32字节边界，便于向量化
    
    int64_t blockFactor = blockLen;
    
    // 根据数据规模确定TilingKey (小、中、大场景)
    // 计算最优UB块大小
    int64_t typeSize = (dtypeIndicator == 0 || dtypeIndicator == 2) ? 2 : 4;  // 2B for fp16/bf16, 4B for fp32
    int64_t ubAvailableBytes = 128 * 1024 - 8192;  // 留8KB额外开销
    int64_t bufferCount = 6;  // var, m, v, grad 和其对应的out
    int64_t ubTotalSizeSingleTensor = ubAvailableBytes / bufferCount;  // 每个tensor可以分配的空间
    int64_t maxElementsSingleBuffer = (ubTotalSizeSingleTensor / typeSize) & ~63; // 多64对齐
    int64_t ubFactor = maxElementsSingleBuffer;

    if (ubFactor < 128) ubFactor = 128;  // 最小UB因子
    
    struct MyApplyAdamWTilingData tilingData;
    tilingData.totalNum = static_cast<int64_t>(totalNum);
    tilingData.blockFactor = static_cast<int64_t>(blockFactor);
    tilingData.ubFactor = static_cast<int64_t>(ubFactor);
    tilingData.lr = static_cast<float>(lr);
    tilingData.beta1 = static_cast<float>(beta1);
    tilingData.beta2 = static_cast<float>(beta2);
    tilingData.epsilon = static_cast<float>(epsilon);
    tilingData.weightDecay = static_cast<float>(weight_decay);
    tilingData.dataType = static_cast<int64_t>(dtypeIndicator);
    
    // 选择具体的TilingKey (根据数据规模和数据类型)
    int64_t tilingKey = 0; // 默认key
    if (totalNum < 1024) {
        // 小规模 - 倾向使用特定数据类型优化的kernel
        tilingKey = dtypeIndicator;  // 0, 1, 2 => small f16, f32, b16
    } else if (totalNum < 1048576) {
        // 中等规模
        tilingKey = dtypeIndicator + 3;  // 3, 4, 5 => medium f16, f32, b16
    } else {
        // 大规模
        tilingKey = dtypeIndicator + 6;  // 6, 7, 8 => large f16, f32, b16
    }
    tilingData.tilingKey = tilingKey;
    
    tilingResult.resize(1);
    tilingResult[0].data = std::make_shared<TilingDataImpl<struct MyApplyAdamWTilingData>>(tilingData);
    tilingResult[0].workspaceSize = 0;
    
    return true;
}

REGISTER_TILING_FUNC_FOR_DYNAMIC_OP("MyApplyAdamW", GetMyApplyAdamWTiling);