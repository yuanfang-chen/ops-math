/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pad_v3_grad_tiling_arch35.h
 * \brief PadV3Grad tiling header file
 */

#ifndef PAD_V3_GRAD_TILING_ARCH35_H_
#define PAD_V3_GRAD_TILING_ARCH35_H_

#include <cstdint>
#include <string>
#include "register/op_impl_registry.h"
#include "conversion/pad_v3_grad/op_kernel/arch35/pad_v3_grad_struct.h"
#include "conversion/pad_v3_grad/op_kernel/arch35/pad_v3_grad_tilingkey.h"
#include "platform/platform_ascendc.h"

namespace optiling {

struct PadV3GradCompileInfoArch35 {
    int32_t coreNum{0};
    int64_t ubSize{0};
};

struct PadV3GradPaddingInfo {
    int64_t leftPad[PAD_MAX_DIMS_NUM] = {0};
    int64_t rightPad[PAD_MAX_DIMS_NUM] = {0};
    int64_t dimNum{0};
};

class PadV3GradACTiling {
public:
    explicit PadV3GradACTiling(gert::TilingContext* context) : context_(context)
    {}

    ge::graphStatus DoTiling();

private:
    ge::graphStatus Init();
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetShapesAndDtypes();
    ge::graphStatus GetAttrsInfo();
    ge::graphStatus GetPaddings();
    void DimensionCollapse();
    void DimensionCollapseMode();
    ge::graphStatus ComputeAfterPaddingsAndStrides();
    void EmptyTensorCollapse();
    ge::graphStatus CheckModeInputParam();
    void DoTilingWithSIMTLarge();
    void FillsAndPrintTilingData();
    ge::graphStatus GetWorkspaceSize();
    ge::graphStatus PostTiling();

    template <typename T>
    void GetPaddingsValue(const gert::Tensor* paddingsTensor);

    template <typename T>
    std::string ToString(const T* value, size_t size) const
    {
        std::string r = "[";
        for (size_t i = 0; i < size; i++) {
            r = r + std::to_string(value[i]) + ",";
        }
        return r + "]";
    }

    gert::TilingContext* context_{nullptr};
    PadV3GradACTilingData* tilingData_{nullptr};
    uint64_t tilingKey_{0};
    uint8_t padMode_{TPL_MODE_REFLECT};
    bool isBigShape_{false};

    uint8_t dimNum_{1};
    bool paddingContiguous_{true};
    bool isEmptyTensor_{false};
    PadV3GradPaddingInfo paddings_;

    uint64_t inShapeSize_{0};
    uint64_t outShapeSize_{0};

    uint64_t inShape_[PAD_MAX_DIMS_NUM] = {0};
    uint64_t outShape_[PAD_MAX_DIMS_NUM] = {0};
    uint64_t inStride_[PAD_MAX_DIMS_NUM] = {0};
    uint64_t outStride_[PAD_MAX_DIMS_NUM] = {0};
    int64_t leftPad_[PAD_MAX_DIMS_NUM] = {0};
    int64_t rightPad_[PAD_MAX_DIMS_NUM] = {0};

    gert::Shape inShapeVal_;
    gert::Shape paddingsShape_;

    int32_t coreNum_{0};
    int64_t ubSize_{0};
};

} // namespace optiling

#endif // PAD_V3_GRAD_TILING_ARCH35_H_
