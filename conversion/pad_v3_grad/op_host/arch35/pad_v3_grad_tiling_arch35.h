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
 * \file pad_v3_grad_tiling_arch35.h
 * \brief PadV3Grad tiling class definition for arch35
 */

#ifndef __PAD_V3_GRAD_TILING_ARCH35_H__
#define __PAD_V3_GRAD_TILING_ARCH35_H__

#include "op_host/tiling_base.h"
#include "conversion/pad_v3_grad/op_kernel/arch35/pad_v3_grad_struct.h"
#include "platform/platform_ascendc.h"

namespace optiling {
using namespace Ops::Math::OpTiling;

struct PadV3GradCompileInfoArch35 {
    int32_t coreNum;
    int64_t ubSize;
    bool isAscendc{false};
    platform_ascendc::SocVersion socVersion;
};

class PadV3GradACTiling : public TilingBaseClass {
public:
    explicit PadV3GradACTiling(gert::TilingContext* context) : TilingBaseClass(context)
    {}

    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
    }

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override
    {
        return true;
    }
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

private:
    ge::graphStatus Init();
    ge::graphStatus GetShapesAndDtypes();
    ge::graphStatus GetPaddings();
    ge::graphStatus CheckModeInputParam();
    void DimensionCollapse();
    void DimensionCollapseMode();
    void ComputeAfterPaddingsAndStrides();
    void EmptyTensorCollapse();
    void DoTilingWithSIMTEdgeCircularConstant();
    void DoTilingWithSIMTMirror();
    void FillsAndPrintTilingData();

    template <typename T>
    std::string ToString(const T* value, size_t size) const
    {
        std::string r = "[";
        for (size_t i = 0; i < size; i++) {
            r = r + std::to_string(value[i]) + ",";
        }
        return r + "]";
    }

private:
    uint32_t coreNum_{0};
    uint64_t ubSize_{0};

    PadV3GradACTilingData* tilingData_{nullptr};
    uint64_t tilingKey_{0};
    uint8_t padMode_{TPL_MODE_REFLECT};
    bool isBigShape_{false};

    uint8_t dimNum_{1};
    bool paddingContiguous_{true};
    bool isEmptyTensor_{false};
    padV3GradPaddingInfo paddings_;

    const gert::StorageShape* inputShapePtr_{nullptr};
    const gert::StorageShape* outputShapePtr_{nullptr};

    int64_t inShape_[PAD_V3_GRAD_MAX_DIMS_NUM] = {0};
    int64_t outShape_[PAD_V3_GRAD_MAX_DIMS_NUM] = {0};
    int64_t inStride_[PAD_V3_GRAD_MAX_DIMS_NUM] = {0};
    int64_t outStride_[PAD_V3_GRAD_MAX_DIMS_NUM] = {0};
    int64_t leftPad_[PAD_V3_GRAD_MAX_DIMS_NUM] = {0};
    int64_t rightPad_[PAD_V3_GRAD_MAX_DIMS_NUM] = {0};

    uint64_t inShapeSize_{0};
    uint64_t outShapeSize_{0};
    uint8_t inputDimNum_{0};
};

} // namespace optiling

#endif // __PAD_V3_GRAD_TILING_ARCH35_H__
