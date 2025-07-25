/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file histogram_v2_simt_tiling.cpp
 * \brief
 */
#include "histogram_v2_tiling.h"

namespace optiling
{
static const std::unordered_map<ge::DataType, uint32_t> INPUT_DATA_TYPE_TO_INT{
    {ge::DataType::DT_FLOAT, 1}, {ge::DataType::DT_INT32, 2}, {ge::DataType::DT_INT8, 3},   {ge::DataType::DT_UINT8, 4},
    {ge::DataType::DT_INT16, 5}, {ge::DataType::DT_INT64, 6}, {ge::DataType::DT_FLOAT16, 7}};
constexpr int64_t INPUT_NUM = 3;
constexpr int64_t INPUT_IDX_X = 0;
constexpr int64_t OUTPUT_IDX = 0;
constexpr int64_t BINS_IDX = 0;
constexpr int64_t SIZE_OF_INT32 = 4;
constexpr int64_t GM_ATOMIC_ADD_FACTOR = 100;
constexpr int64_t DEFAULT_BINS = 100;
constexpr int64_t TILING_KEY_UB_FULL = 100;
constexpr int64_t TILING_KEY_UB_NOT_FULL = 200;
constexpr int64_t TILING_KEY_UB_NOT_FULL_SIMT = 300;
constexpr uint64_t SIMT_DCACHE_SIZE = 32 * 1024;

class HistogramV2SimtTiling : public HistogramV2BaseClass
{
public:
    explicit HistogramV2SimtTiling(gert::TilingContext* context) : HistogramV2BaseClass(context){};
    ~HistogramV2SimtTiling() override = default;
    void Reset(gert::TilingContext* context) override
    {
        HistogramV2BaseClass::Reset(context);
    }

protected:
    bool IsCapable() override
    {
        if (socVersion != platform_ascendc::SocVersion::ASCEND910_95){
            return false;
        }
        return true;
    }

    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    uint64_t GetTilingKey() const override;

private:
    ge::graphStatus Init();
    ge::graphStatus SetKernelTiling();
    ge::graphStatus TilingDataForCore();
    void TilingDataPrint() const;
    inline void SetTilingKeyMode(int64_t inputDtypeVal) const;
    inline int64_t CeilDiv(const int64_t a, const int64_t b) const;

    HistogramV2SimtTilingData tilingData;
    int64_t inputDtypeVal_ = 0;
    int64_t coreNum_ = 0;
    int64_t needCoreNum_ = 0;
    int64_t totalLength_ = 0;  // the length of input
    int64_t tailNum_ = 0;

private:
    // kernel needed.
    int64_t bins_ = 0;
    int64_t ubNumCanUse_ = 0;
    int64_t ubLoopNum_ = 0;

    int64_t needXCoreNum_ = 0;
    int64_t formerLength_ = 0;
    int64_t tailLength_ = 0;

    int64_t clearYCoreNum_ = 0;
    int64_t clearYFactor_ = 0;
    int64_t clearYTail_ = 0;
};

ge::graphStatus HistogramV2SimtTiling::DoOpTiling()
{
    aicoreParams_.ubSize = aicoreParams_.ubSize - SIMT_DCACHE_SIZE;
    Init();
    return SetKernelTiling();
}

ge::graphStatus HistogramV2SimtTiling::PostTiling()
{
    context_->SetScheduleMode(1);  // 设置为batch mode模式，所有核同时启动
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HistogramV2SimtTiling::GetShapeAttrsInfo()
{
    auto inputShape = context_->GetInputShape(INPUT_IDX_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
    totalLength_ = inputShape->GetStorageShape().GetShapeSize();

    auto compileInfo = reinterpret_cast<const HistogramV2CompileInfo*>(context_->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    coreNum_ = compileInfo->totalCoreNum;
    OP_TILING_CHECK(
        coreNum_ <= 0,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "coreNum must be > 0, but got %ld.", coreNum_),
        return ge::GRAPH_FAILED);

    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const int64_t* binsPtr = attrs->GetAttrPointer<int64_t>(BINS_IDX);
    bins_ = (binsPtr == nullptr) ? DEFAULT_BINS : *binsPtr;
    OP_TILING_CHECK(bins_ <= 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
                                                    "bins must be > 0, but got %ld for dimension 0.", bins_),
                    return ge::GRAPH_FAILED);

    auto outputShape = context_->GetOutputShape(OUTPUT_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    auto outputDataLength = outputShape->GetStorageShape().GetShapeSize();
    OP_TILING_CHECK(
        outputDataLength != bins_,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "The size of out tensor should be same as bins."),
        return ge::GRAPH_FAILED);

    auto inputDesc = context_->GetInputDesc(INPUT_IDX_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    auto dType = inputDesc->GetDataType();

    for (int64_t i = 1; i < INPUT_NUM; i++) {
        auto inputMinMaxDesc = context_->GetInputDesc(i);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, inputMinMaxDesc);
        auto minMaxDtype = inputMinMaxDesc->GetDataType();
        if (minMaxDtype != dType) {
            OP_LOGE(context_->GetNodeName(), "dtype of input %ld is %s, which should be same as input 0.", i,
                    to_string(minMaxDtype).c_str());
            return ge::GRAPH_FAILED;
        }
        auto minMaxShape = context_->GetInputShape(i);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, minMaxShape);
        auto minMaxLength = minMaxShape->GetStorageShape().GetShapeSize();
        if (minMaxLength != 1) {
            OP_LOGE(context_->GetNodeName(), "element num of input %ld is %ld, which should be 1.", i, minMaxLength);
            return ge::GRAPH_FAILED;
        }
    }

    auto iter = INPUT_DATA_TYPE_TO_INT.find(dType);
    OP_TILING_CHECK(
        (iter == INPUT_DATA_TYPE_TO_INT.end()),
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "input dtype = %s not supported, please check.",
                                        to_string(dType).c_str()),
        return ge::GRAPH_FAILED);
    inputDtypeVal_ = iter->second;

    auto outputDesc = context_->GetOutputDesc(OUTPUT_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    auto outputDType = outputDesc->GetDataType();
    OP_TILING_CHECK(
        outputDType != ge::DataType::DT_INT32,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "output dtype = %s not supported, please check.",
                                        to_string(outputDType).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

uint64_t HistogramV2SimtTiling::GetTilingKey() const
{
    return context_->GetTilingKey();
}

ge::graphStatus HistogramV2SimtTiling::Init()
{
    OP_LOGD(context_->GetNodeName(), "Tiling initing.");
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    size_t* currentWorkSpace = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, currentWorkSpace);
    currentWorkSpace[0] = sysWorkspaceSize;
    ubNumCanUse_ = aicoreParams_.ubSize / SIZE_OF_INT32;
    ubLoopNum_ = CeilDiv(bins_, ubNumCanUse_);
    SetTilingKeyMode(inputDtypeVal_);
    TilingDataForCore();
    OP_LOGD(context_->GetNodeName(), "Tiling inited.");
    return ge::GRAPH_SUCCESS;
}

inline void HistogramV2SimtTiling::SetTilingKeyMode(int64_t inputDtypeVal) const
{
    if (bins_ < ubNumCanUse_) {
        context_->SetLocalMemorySize(aicoreParams_.ubSize);
        context_->SetTilingKey(TILING_KEY_UB_FULL + inputDtypeVal);
    } else if (totalLength_ > bins_ / GM_ATOMIC_ADD_FACTOR) {
        context_->SetLocalMemorySize(aicoreParams_.ubSize);
        context_->SetTilingKey(TILING_KEY_UB_NOT_FULL + inputDtypeVal);
    } else {
        context_->SetTilingKey(TILING_KEY_UB_NOT_FULL_SIMT + inputDtypeVal);
    }
}

ge::graphStatus HistogramV2SimtTiling::TilingDataForCore()
{
    OP_LOGD(context_->GetNodeName(), "TilingDataForCore start.");
    formerLength_ = CeilDiv(totalLength_, coreNum_);
    needXCoreNum_ = CeilDiv(totalLength_, formerLength_);
    tailLength_ = totalLength_ - (needXCoreNum_ - 1) * formerLength_;

    clearYFactor_ = CeilDiv(bins_, coreNum_);
    OP_TILING_CHECK(clearYFactor_ == 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "clearYFactor must not be 0."),
                    return ge::GRAPH_FAILED);
    clearYCoreNum_ = CeilDiv(bins_, clearYFactor_);
    clearYTail_ = bins_ - (clearYCoreNum_ - 1) * clearYFactor_;
    needCoreNum_ = std::max(needXCoreNum_, clearYCoreNum_);
    OP_LOGD(context_->GetNodeName(), "TilingDataForCore end.");
    return ge::GRAPH_SUCCESS;
}

inline int64_t HistogramV2SimtTiling::CeilDiv(const int64_t a, const int64_t b) const
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

ge::graphStatus HistogramV2SimtTiling::SetKernelTiling()
{
    context_->SetBlockDim(needCoreNum_);

    tilingData.set_bins(bins_);
    tilingData.set_ubNumCanUse(ubNumCanUse_);
    tilingData.set_ubLoopNum(ubLoopNum_);

    tilingData.set_needXCoreNum(needXCoreNum_);
    tilingData.set_formerLength(formerLength_);
    tilingData.set_tailLength(tailLength_);

    tilingData.set_clearYCoreNum(clearYCoreNum_);
    tilingData.set_clearYFactor(clearYFactor_);
    tilingData.set_clearYTail(clearYTail_);

    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    TilingDataPrint();
    return ge::GRAPH_SUCCESS;
}

void HistogramV2SimtTiling::TilingDataPrint() const
{
    OP_LOGD(context_->GetNodeName(), "needCoreNum_: %ld.", needCoreNum_);
    OP_LOGD(context_->GetNodeName(), "totalLength_: %ld.", totalLength_);
    OP_LOGD(context_->GetNodeName(), "bins_: %ld.", bins_);
    OP_LOGD(context_->GetNodeName(), "ubNumCanUse_: %ld.", ubNumCanUse_);
    OP_LOGD(context_->GetNodeName(), "ubLoopNum_: %ld.", ubLoopNum_);
    OP_LOGD(context_->GetNodeName(), "needXCoreNum_: %ld.", needXCoreNum_);
    OP_LOGD(context_->GetNodeName(), "formerLength_: %ld.", formerLength_);
    OP_LOGD(context_->GetNodeName(), "tailLength_: %ld.", tailLength_);
    OP_LOGD(context_->GetNodeName(), "clearYCoreNum_: %ld.", clearYCoreNum_);
    OP_LOGD(context_->GetNodeName(), "clearYFactor_: %ld.", clearYFactor_);
    OP_LOGD(context_->GetNodeName(), "clearYTail_: %ld.", clearYTail_);
}

REGISTER_OPS_TILING_TEMPLATE(HistogramV2, HistogramV2SimtTiling, 30000);
}  // namespace optiling
