/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "conversion/batch_to_space_n_d/op_kernel/arch35/batch_to_space_n_d_tiling_data.h"
#include "conversion/batch_to_space_n_d/op_kernel/arch35/batch_to_space_n_d_tiling_key.h"
#include "platform/platform_ascendc.h"
#include "util/platform_util.h"

namespace optiling {
// 属性、索引
static constexpr size_t INPUT_IDX_X = 0;
static constexpr size_t INPUT_IDX_BLOCK_SHAPE = 1;
static constexpr size_t INPUT_IDX_CROPS = 2;

// 公共常量

// 大尾轴模板 常量
// BUFFER分割数量
static constexpr uint32_t LARGE_C_BUFFER_NUM = 2;

// 小尾轴模板 常量
// BUFFER分割数量
static constexpr uint32_t SMALL_C_BUFFER_NUM = 2;

// SIMT 常量
static constexpr int64_t MIN_RANK_FOR_SIMT = 4;
static constexpr int64_t MAX_UINT32_NUM = std::numeric_limits<uint32_t>::max();
static constexpr uint32_t SIMT_BUFFER_NUM = 2;
static constexpr uint32_t SIMT_THREAD_FACTOR = 1;

class BatchToSpaceNDTiling {
private:
    /* data */
    // soc info
    uint64_t ubSize_{0};
    uint64_t ubBlockSize_{0};
    uint32_t coreNum_{0};
    uint64_t cacheLineSize_{0};
    int32_t ubBlockElements_{0};
    int32_t cacheLineElements_{0};
    uint32_t vRegSize_{0};

    // tiling key param
    uint8_t mode_;
    bool isBigShape_{false};

    // 输入参数
    int32_t dSize_{0};
    B2SNDInput input_;

    // 中间计算结果
    // 实际核数
    uint32_t realCoreNum_{0};

    // tiling context
    gert::TilingContext* context_;

public:
    explicit BatchToSpaceNDTiling(gert::TilingContext* context) : context_(context) {};
    ~BatchToSpaceNDTiling();

    ge::graphStatus DoTiling();

private:
    // 参数检查，数据获取
    ge::graphStatus ParamCheck();
    ge::graphStatus GetSocInfo();

    // tiling 计算
    ge::graphStatus DoOpTiling();
    ge::graphStatus Tiling4LargeC();
    ge::graphStatus Tiling4SmallC();
    ge::graphStatus Tiling4SIMT();

    // 辅助函数
    // LargeC
    // SmallC
    // SIMT

    // 打印
    void ShowBaseTilingData();
    void ShowLargeCTilingData();
    void ShowSmallCTilingData();
    void ShowSIMTTilingData();
};

BatchToSpaceNDTiling::~BatchToSpaceNDTiling()
{}

ge::graphStatus BatchToSpaceNDTiling::DoTiling()
{
    // 校验属性
    auto ret = ParamCheck();
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "DoTiling failed"), return ge::GRAPH_FAILED);

    // soc信息获取
    ret = GetSocInfo();
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "DoTiling failed"), return ge::GRAPH_FAILED);

    ret = DoOpTiling();
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "DoTiling failed"), return ge::GRAPH_FAILED);

    const uint64_t tilingKey = GET_TPL_TILING_KEY(mode_, isBigShape_);
    OP_LOGI(context_, "tilingKey is %lu, mode %d, isBigShape %d", tilingKey, mode_, isBigShape_);
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(realCoreNum_);
    size_t* workSpaceSize = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workSpaceSize);
    workSpaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}

void BatchToSpaceNDTiling::ShowBaseTilingData()
{}

void BatchToSpaceNDTiling::ShowLargeCTilingData()
{
    ShowBaseTilingData();
}

void BatchToSpaceNDTiling::ShowSmallCTilingData()
{
    ShowBaseTilingData();
}

void BatchToSpaceNDTiling::ShowSIMTTilingData()
{
    ShowBaseTilingData();
}

ge::graphStatus BatchToSpaceNDTiling::ParamCheck()
{
    auto inputValueDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputValueDesc);

    auto inputDataType = inputValueDesc->GetDataType();
    dSize_ = ge::GetSizeByDataType(inputDataType);
    OP_CHECK_IF(dSize_ <= 0, OP_LOGE(context_, "data size should be positive"), return ge::GRAPH_FAILED);

    // 校验输入shape
    auto inputShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
    [[maybe_unused]] auto storageShape = inputShape->GetStorageShape();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchToSpaceNDTiling::Tiling4LargeC()
{
    // 打印 tiling data
    ShowLargeCTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchToSpaceNDTiling::Tiling4SmallC()
{
    // 打印 tiling data
    ShowSmallCTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchToSpaceNDTiling::Tiling4SIMT()
{
    // 打印 tiling data
    ShowSIMTTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchToSpaceNDTiling::DoOpTiling()
{
    cacheLineElements_ = cacheLineSize_ / dSize_;
    ubBlockElements_ = ubBlockSize_ / dSize_;

    // 维度较多
    if (input_.rank >= MIN_RANK_FOR_SIMT) {
        return Tiling4SIMT();
    }

    // 尾轴 >= cacheline
    if (input_.inShape[input_.rank - 1] >= static_cast<uint64_t>(cacheLineElements_)) {
        return Tiling4LargeC();
    }
    return Tiling4SmallC();
}

ge::graphStatus BatchToSpaceNDTiling::GetSocInfo()
{
    // 获取soc信息, 如ub大小, core数等
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    realCoreNum_ = coreNum_;
    OP_CHECK_IF((coreNum_ == 0U), OP_LOGE(context_, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    OP_CHECK_IF((ubSize_ == 0U), OP_LOGE(context_, "ubSize is 0"), return ge::GRAPH_FAILED);
    cacheLineSize_ = Ops::Base::GetCacheLineSize(context_);
    OP_CHECK_IF((cacheLineSize_ == 0U), OP_LOGE(context_, "Failed to get cache line size."), return ge::GRAPH_FAILED);
    ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
    OP_CHECK_IF((ubBlockSize_ == 0U), OP_LOGE(context_, "Failed to get ub block size."), return ge::GRAPH_FAILED);
    vRegSize_ = Ops::Base::GetVRegSize(context_);
    OP_CHECK_IF((vRegSize_ == 0U), OP_LOGE(context_, "Failed to get vector register size."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4BatchToSpaceND(gert::TilingContext* context)
{
    // DoTiling
    BatchToSpaceNDTiling tiling{context};
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForBatchToSpaceND([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BatchToSpaceND)
    .Tiling(Tiling4BatchToSpaceND)
    .TilingInputsDataDependency({INPUT_IDX_BLOCK_SHAPE, INPUT_IDX_CROPS})
    .TilingParse<B2SNDCompileInfo>(TilingPrepareForBatchToSpaceND);
} // namespace optiling
