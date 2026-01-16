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
 * \file im2col_tiling_simt_arch35.h
 * \brief head file of Im2col tiling
 */
#ifndef OPS_MATH_CONVERSION_IM2COL_OP_HOST_IM2COL_TILING_SIMT_ARCH35_H_
#define OPS_MATH_CONVERSION_IM2COL_OP_HOST_IM2COL_TILING_SIMT_ARCH35_H_

#include "../../op_kernel/arch35/im2col_tiling_data_struct.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

namespace optiling {
namespace Im2ColAsc {
constexpr int32_t B8_BYTES = 1;
constexpr int32_t B16_BYTES = 2;
constexpr int32_t B32_BYTES = 4;
constexpr int32_t B64_BYTES = 8;
struct Im2ColCompileInfo {
    uint32_t coreNum{0};
    uint32_t ubSize{0};
    bool isAscendC{false};
};

class Im2ColTiling {
public:
    explicit Im2ColTiling(gert::TilingContext* context) : context_(context) {};
    ge::graphStatus DoTiling();

private:
    void CalcTilingData();
    void FuseInputShape();
    std::string PrintTilingData();
    ge::graphStatus CheckParam();
    ge::graphStatus CheckInputDim();
    ge::graphStatus CheckKSizes(const gert::RuntimeAttrs* attrs);
    ge::graphStatus CheckStrides(const gert::RuntimeAttrs* attrs);
    ge::graphStatus CheckDilations(const gert::RuntimeAttrs* attrs);
    ge::graphStatus CheckPadding(const gert::RuntimeAttrs* attrs);
    ge::graphStatus WriteTilingData();
    ge::graphStatus SetTilingData();
    template <typename T>
    ge::graphStatus SetTilingStruct(T& tilingSturct);
    void CalcSimtTilingData();
    void SetBlockSplitInfo(uint64_t totalElement);
    void CalcNeedPadding();

private:
    gert::TilingContext* context_ = nullptr;
    const Im2ColCompileInfo* compileInfo_ = nullptr;
    ::Im2ColAsc::Im2ColSimtTilingData tilingDataSimt_;
    gert::Shape inputShape_;
    uint32_t xDtypeSize_ = 0;
    ge::Format xFormat_;
    uint32_t tilingKey_ = 0;

    uint32_t batchSize_ = 0;
    uint32_t channel_ = 0;
    uint32_t height_ = 0;
    uint32_t width_ = 0;
    uint32_t hKSize_ = 0;
    uint32_t wKSize_ = 0;
    uint32_t hStride_ = 0;
    uint32_t wStride_ = 0;
    uint32_t hDilation_ = 0;
    uint32_t wDilation_ = 0;
    uint32_t hPaddingBefore_ = 0;
    uint32_t hPaddingAfter_ = 0;
    uint32_t wPaddingBefore_ = 0;
    uint32_t wPaddingAfter_ = 0;
    uint32_t convHSize_ = 0;
    uint32_t convWSize_ = 0;

    uint32_t realCoreNum_ = 0;
    uint32_t blockFactor_ = 0;
    uint32_t mainCoreNum_ = 0;
    uint32_t blockTailFactor_ = 0;
    uint32_t ubSize_ = 0;
    uint32_t threadNum_ = 0;
};
} // namespace Im2ColAsc
} // namespace optiling
#endif // OPS_MATH_CONVERSION_IM2COL_OP_HOST_IM2COL_TILING_SIMT_ARCH35_H_