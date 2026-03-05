/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#include "apply_adam_w_v2_tiling.h"

using namespace ge;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    GetPlatformInfo(context, ubSize, coreNum);

    // 2. 获取输入信息
    auto varShape = context->GetInputShape(0)->GetStorageShape();
    uint64_t totalLength = varShape.GetShapeSize();

    auto varDesc = context->GetInputDesc(0);
    DataType dtype = varDesc->GetDataType();

    // 3. 计算切分参数
    uint32_t blockDim = CalculateBlockDim(totalLength, coreNum);
    uint32_t elementSize = sizeof(float);  // Phase 1 只支持 FP32
    uint32_t tileNum = CalculateTileNum(totalLength / blockDim, ubSize, elementSize);

    // 4. 获取标量参数（从标量张量中提取值）
    auto lrTensor = context->GetInputTensor(4);
    float lr = *reinterpret_cast<const float*>(lrTensor->GetData());

    auto beta1Tensor = context->GetInputTensor(5);
    float beta1 = *reinterpret_cast<const float*>(beta1Tensor->GetData());

    auto beta2Tensor = context->GetInputTensor(6);
    float beta2 = *reinterpret_cast<const float*>(beta2Tensor->GetData());

    auto epsTensor = context->GetInputTensor(7);
    float eps = *reinterpret_cast<const float*>(epsTensor->GetData());

    auto weightDecayTensor = context->GetInputTensor(8);
    float weight_decay = *reinterpret_cast<const float*>(weightDecayTensor->GetData());

    auto beta1PowerTensor = context->GetInputTensor(9);
    float beta1_power = *reinterpret_cast<const float*>(beta1PowerTensor->GetData());

    auto beta2PowerTensor = context->GetInputTensor(10);
    float beta2_power = *reinterpret_cast<const float*>(beta2PowerTensor->GetData());

    // 5. 设置模板参数（数据类型）
    uint32_t D_T = static_cast<uint32_t>(dtype);

    // 6. 自动生成并设置 TilingKey
    ASCENDC_TPL_SEL_PARAM(context, D_T);

    // 7. 设置 TilingData
    auto tiling = context->GetTilingData<ApplyAdamWV2TilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = tileNum;
    tiling->lr = lr;
    tiling->beta1 = beta1;
    tiling->beta2 = beta2;
    tiling->eps = eps;
    tiling->weight_decay = weight_decay;
    tiling->beta1_power = beta1_power;
    tiling->beta2_power = beta2_power;

    // 8. 设置核数
    context->SetBlockDim(blockDim);

    return ge::GRAPH_SUCCESS;
}
