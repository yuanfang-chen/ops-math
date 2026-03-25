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
 * \file asin_tiling_arch35.h
 * \brief Asin tiling header
 */

#ifndef ASIN_TILING_ARCH35_H
#define ASIN_TILING_ARCH35_H

#include "op_host/tiling_util.h"

namespace optiling {
class AsinTiling : public ElewiseTiling {
public:
    explicit AsinTiling(gert::TilingContext* context) : ElewiseTiling(context) {}
    ~AsinTiling() = default;

    ge::graphStatus SetTilingData() override;
    ge::graphStatus CalcOutputDtype() override;
    ge::graphStatus CheckShape() override;
    ge::graphStatus RunTiling() override;

private:
    AsinTilingData* tiling;
};
}  // namespace optiling

#endif  // ASIN_TILING_ARCH35_H
