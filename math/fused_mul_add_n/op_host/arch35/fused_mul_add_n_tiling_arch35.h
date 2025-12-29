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
 * \file fused_mul_add_n_tiling_arch35.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_FUSED_MUL_ADD_N_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_FUSED_MUL_ADD_N_H_

#include "atvoss/elewise/elewise_tiling.h"
#include "tiling_base/tiling_base.h"
#include "register/tilingdata_base.h"
#include "platform/platform_ascendc.h"

using namespace Ops::Math::OpTiling;
using namespace Ops::Base;

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedMulAddNTilingData)
    TILING_DATA_FIELD_DEF(int64_t, dim0);
    TILING_DATA_FIELD_DEF(int64_t, blockFormer);
    TILING_DATA_FIELD_DEF(int64_t, ubFormer);
    TILING_DATA_FIELD_DEF(int64_t, ubLoopOfFormerBlock);
    TILING_DATA_FIELD_DEF(int64_t, ubLoopOfTailBlock);
    TILING_DATA_FIELD_DEF(int64_t, ubTailOfFormerBlock);
    TILING_DATA_FIELD_DEF(int64_t, ubTailOfTailBlock);
    TILING_DATA_FIELD_DEF(int64_t, elemNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedMulAddN, FusedMulAddNTilingData);

struct FusedMulAddNCompileInfo {
    uint64_t coreNum{0};
    uint64_t ubSize{0};
};

class FusedMulAddNTiling : public TilingBaseClass {
   public:
    explicit FusedMulAddNTiling(gert::TilingContext* context) : TilingBaseClass(context) {}

   protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    std::string ToString(FusedMulAddNTilingData &tilingData);

   private:
    void SetOpKey();
    uint64_t GetOpKey(ge::DataType inputX1Dtype, ge::DataType inputX2Dtype, ge::DataType inputX3Dtype, ge::DataType outputYDtype);
    uint64_t GenerateTilingKey(uint64_t innerKey);
    std::map<uint64_t, ComputeParams> GetComputeMap(uint64_t opKey);

    FusedMulAddNTilingData tilingData;
    uint64_t opKey{0};
    int64_t coreNum{0};
    int64_t ubSize{0};
    uint64_t blockNum{0};
    std::map<std::tuple<ge::DataType, ge::DataType, ge::DataType, ge::DataType>, uint64_t> opKeys;
};

}  // namespace optiling

#endif //AIR_CXX_RUNTIME_V2_OP_IMPL_FUSED_MUL_ADD_N_H_
