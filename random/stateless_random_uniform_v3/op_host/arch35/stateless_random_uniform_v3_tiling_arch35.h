// /**
//  * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// /*!
//  * \file stateless_random_uniform_v3_tiling.h
//  * \brief
//  */

// #pragma once

// #include "register/op_impl_registry.h"
// #include "register/tilingdata_base.h"
// #include "op_host/tiling_base.h"

// namespace optiling {
// constexpr uint16_t ALG_KEY_SIZE = 2;
// constexpr uint16_t ALG_COUNTER_SIZE = 4;

// BEGIN_TILING_DATA_DEF(StatelessRandomUniformV3TilingData)
// TILING_DATA_FIELD_DEF(uint32_t, blockNum);
// TILING_DATA_FIELD_DEF(uint32_t, blockTilingSize);
// TILING_DATA_FIELD_DEF(uint32_t, tailBlockTilingSize);
// TILING_DATA_FIELD_DEF(uint32_t, ubTilingSize);
// TILING_DATA_FIELD_DEF(uint32_t, alg);
// TILING_DATA_FIELD_DEF_ARR(uint32_t, ALG_KEY_SIZE, key);
// TILING_DATA_FIELD_DEF_ARR(uint32_t, ALG_COUNTER_SIZE, counter);
// TILING_DATA_FIELD_DEF(float, from);
// TILING_DATA_FIELD_DEF(float, to);
// END_TILING_DATA_DEF;

// REGISTER_TILING_DATA_CLASS(StatelessRandomUniformV3, StatelessRandomUniformV3TilingData)

// struct StatelessRandomUniformV3CompileInfo {
//     uint64_t aivNum;
//     uint64_t ubSize;
// };

// class StatelessRandomUniformV3Tiling : public Ops::Math::OpTiling::TilingBaseClass {
// public:
//     explicit StatelessRandomUniformV3Tiling(gert::TilingContext* context) : TilingBaseClass(context)
//     {}

//     enum class Algorithm : std::uint8_t
//     {
//         RNG_ALG_PHILOX = 1,
//         RNG_ALG_THREEFRY = 2,
//         RNG_ALG_AUTO_SELECT = 3
//     };

// protected:
//     bool IsCapable() override
//     {
//         return true;
//     }

//     ge::graphStatus GetPlatformInfo() override;
//     ge::graphStatus GetShapeAttrsInfo() override;
//     ge::graphStatus DoOpTiling() override;
//     ge::graphStatus DoLibApiTiling() override;
//     uint64_t GetTilingKey() const override;
//     ge::graphStatus GetWorkspaceSize() override;
//     ge::graphStatus PostTiling() override;

// private:
//     static constexpr uint32_t CORE_ALIGN_SIZE = 512;
//     static constexpr uint32_t BLOCK_SIZE_BYTES = 32;
//     static constexpr uint32_t MIN_TILING_SIZE = 256;
//     static constexpr uint32_t DEFAULT_WORKSPACE_SIZE = static_cast<uint32_t>(16 * 1024 * 1024);

//     template <typename T1, typename T2>
//     inline T1 CeilDiv(const T1 a, const T2 b) const;
//     ge::graphStatus GetInputInfo();
//     ge::graphStatus GetOutputInfo();
//     ge::graphStatus GetInputKeyCounter();
//     ge::graphStatus GetInputFromTo();
//     int64_t GetCounterSize(Algorithm alg) const;
//     void GetKeyFromMem(const uint64_t key);
//     void GetCounterFromMem(const std::vector<uint64_t>& counter);
//     void BlockTiling();
//     ge::graphStatus UbTiling();
//     void SetTilingData();

// private:
//     uint32_t coreNum_ = 0;
//     uint32_t ubSize_ = 0;
//     ge::DataType outputDtype_;
//     uint32_t outputDtypeVal_ = 0;
//     uint32_t outputSize_ = 1;
//     uint32_t outputDtypeSize_ = 0;
//     uint32_t blockNum_ = 0;
//     uint32_t blockTilingSize_ = 0;
//     uint32_t tailBlockTilingSize_ = 0;
//     uint32_t ubTilingSize_ = 0;
//     Algorithm alg_ = Algorithm::RNG_ALG_PHILOX;
//     uint32_t key_[ALG_KEY_SIZE] = {0};
//     uint32_t counter_[ALG_COUNTER_SIZE] = {0};
//     float from_ = 0.0;
//     float to_ = 0.0;
//     const char* opName = "StatelessRandomUniformV3";
//     StatelessRandomUniformV3TilingData tilingData;
// };

// } // namespace optiling


/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file stateless_random_uniform_v3_tiling.h
 * \brief
 */

#pragma once

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "util/math_util.h"
#include  "../../../random_common/op_host/arch35/random_tiling_arch35.h"

namespace optiling {
class StatelessRandomUniformV3Tiling : public RandomTilingArch35
{
public:
    explicit StatelessRandomUniformV3Tiling(gert::TilingContext* context);
    ~StatelessRandomUniformV3Tiling() override = default;

protected:

private:
    static OpTilingConfig BuildOpConfig();
    ge::graphStatus GetInputKeyCounter(gert::TilingContext* context_, uint32_t key[2], uint32_t counter[4]);
};

} // namespace optiling
#endif // STATELESS_RANDOM_UNIFORM__TILING_ARCH35_H