/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file stateless_randperm_tiling_arch35.h
 * \brief
 */
#ifndef STATELESS_RANDPERM_TILING_ARC35_H
#define STATELESS_RANDPERM_TILING_ARC35_H
#include <string>
#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "util/math_util.h"
// #include "../sort/sort_tiling_data.h"

namespace optiling{
static constexpr uint16_t PHILOX_KEY_SIZE = 2;
static constexpr uint16_t PHILOX_COUNTER_SIZE = 4;

struct StatelessRandPermTilingData{
    uint64_t nTileSize;
    uint32_t ubTaileSize;
    uint32_t randomBits;
    uint32_t realCoreNum;
    uint32_t philoxKet[PHILOX_KEY_SIZE];
    uint32_t philoxCounter[PHILOX_COUNTER_SIZE];
    // struct SortRegBaseTilingData sortTilingData;
};

struct StatelessRandPermCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
};

class StatelessRandPermTiling : public Ops::Math::OpTiling::TilingBaseClass {
public:
    explicit StatelessRandPermTiling(gert::TilingContext* context)
        : TilingBaseClass(context), opName_(context->GetNodeName())
    { }
protected:
    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 2、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 6、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;

    void DumpTilingInfo() override;
private:
    const std::string opName_;
    int64_t ubSize_{0};
    int64_t totalCoreNum_{0};
    int64_t blockNum_{0};
    int64_t perCoreHandleRandom_{0};

    template <typename T>
    ge::graphStatus GetIntValue(const gert::Tensor *constTensor, gert::Shape &constShape);
    ge::graphStatus GetInputInfo();
    ge::graphStatus GetOutputInfo();
    ge::graphStatus GetAttrInfo();

    void SetTilingData();
    void DoBlockTiling();
};
}
#endif