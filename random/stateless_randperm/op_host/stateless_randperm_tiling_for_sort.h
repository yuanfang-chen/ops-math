/**
* Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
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
* \file sort_tiling.h
* \brief sort ac tiling
 */
#ifndef SORT_TILING_H
#define SORT_TILING_H
#include <cstdint>
#include "tiling_base/tiling_base.h"
#include "register/op_compile_info_base.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace optiling {
namespace statelessRandpermTiling{
ge::graphStatus  SortTilingSimt(gert::TilingContext* context, int32_t maxCoreNum);
}
}
#endif