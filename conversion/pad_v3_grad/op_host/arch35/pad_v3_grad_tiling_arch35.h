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
 * \brief pad v3 grad tiling h
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_PAD_V3_GRAD_TILING_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_PAD_V3_GRAD_TILING_H_

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "conversion/pad_v3_grad/op_kernel/arch35/pad_v3_grad_struct.h"
#include <string>

namespace optiling {

struct paddingInfoGrad {
    gert::Shape padFront;
    gert::Shape padBack;
};

class PadV3GradACTiling {
public:
    explicit PadV3GradACTiling(gert::TilingContext* context) : context_(context)
    {}
    ge::GraphStatus DoTiling();

private:
    ge::GraphStatus CheckParam();
    ge::GraphStatus MergeAxis();
    void DoTilingWithSIMT();

    gert::TilingContext* context_ = nullptr;
    PadV3GradACTilingData* tilingData_;
    uint64_t tilingKey_;
    enum class ModeNum : uint8_t
    {
        CONSTANT = 0,
        REFLECT = 1,
        SYMMETRIC = 2,
        EDGE = 3,
        CIRCULAR = 4
    };
    ModeNum padMode_{ModeNum::CONSTANT};
    uint8_t dimNum_{1};
    uint16_t inputRank_{0};
    paddingInfoGrad paddings_;
    ge::DataType paramsDtype_;
    uint32_t dtypeBytes_{0};
    uint64_t inShapeSize_{1};
    uint64_t outShapeSize_{1};
    int64_t rightPad_[PAD_MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
};

} // namespace optiling
#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_PAD_V3_GRAD_TILING_H_
