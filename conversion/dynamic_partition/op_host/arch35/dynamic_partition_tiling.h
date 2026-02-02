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
 * \file dynamic_partition_tiling.h
 * \brief head file of DynamicParition tiling
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_DYNAMIC_PARTITION_TILING_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_DYNAMIC_PARTITION_TILING_H_

#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "conversion/dynamic_partition/op_kernel/v35/dynamic_partition_tiling_data_struct.h"

namespace optiling
{
namespace DynPart
{
struct DynamicPartitionCompileInfo {
    uint32_t coreNum{0};
    uint32_t ubSize{0};
    uint32_t clSize{0};
    uint32_t blockSize{0};
    bool isAscendC{false};
};

class DynamicPartitionTiling
{
public:
    explicit DynamicPartitionTiling(gert::TilingContext* context) : context_(context){};
    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetInputShapeAndType();
    ge::graphStatus GetAttrNumPartitions();
    bool CheckInputs();
    void ReshapeInputShape();
    void CalcTilingExtFirstOutDims();
    void CalcTilingUB();
    void CalcTilingHWLpUnit();
    void CalcTilingMCHWSize();
    void CalcTilingKey();
    void CalcTilingData();
    std::string PrintTilingData();
    ge::graphStatus WriteTilingData();

private:
    gert::TilingContext* context_{nullptr};
    const DynamicPartitionCompileInfo* compileInfo_{nullptr};
    ::DynPart::DynPartTilingData tilingData_;
    gert::Shape xShape_;
    gert::Shape partShape_;
    uint32_t dtypeSize_{1};
    bool isHBlockAxis_{false};
    uint32_t coreWS_{0};
};
}  // namespace DynPart
}  // namespace optiling
#endif  // OPS_BUILT_IN_OP_TILING_RUNTIME_DYNAMIC_PARTITION_TILING_H_
