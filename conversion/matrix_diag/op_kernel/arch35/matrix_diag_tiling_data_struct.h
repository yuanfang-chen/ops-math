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
 * \file matrix_diag_tiling_data_struct.h
 * \brief define tiling data of MatrixDiagAsc
 */

#ifndef OP_KERNEL_MATRIX_DIAG_TILING_DATA_STRUCT_H_
#define OP_KERNEL_MATRIX_DIAG_TILING_DATA_STRUCT_H_

#include <cstdint>

namespace MatrixDiagAsc
{
constexpr uint64_t TILING_SCATTER_LOW = 100UL;
constexpr uint64_t TILING_SCATTER_HIGH = 101UL;
constexpr uint64_t TILING_SIMT = 102UL;
constexpr uint64_t TILING_PURE_COPY = 103UL;
constexpr uint64_t TILING_SCATTER_LARGE = 104UL;

#define TILING_KEY_SCATTER_LOW 100
#define TILING_KEY_SCATTER_HIGH 101
#define TILING_KEY_SIMT 102
#define TILING_KEY_PURE_COPY 103
#define TILING_KEY_SCATTER_LARGE 104

struct MatrixDiagScatterTilingData {
    int64_t realCoreNum{0};
    int64_t batchSize{0};
    int64_t nSize{0};
    int64_t batchUbFactor{0};
    int64_t batchUbTailFactor{0};
    int64_t batchUbCount{0};
    int64_t blockFactor{0};
    int64_t blockTailFactor{0};
    int64_t blockMainCount{0};
};

struct MatrixDiagScatterLargeTilingData {
    int64_t realCoreNum{0};
    int64_t batchSize{0};
    int64_t nSize{0};
    int64_t nUbFactor{0};
    int64_t nUbTailFactor{0};
    int64_t nUbCount{0};
    int64_t blockFactor{0};
    int64_t blockTailFactor{0};
    int64_t blockMainCount{0};
};

struct MatrixDiagSimtTilingData {
    int64_t batchSize{0};
    int64_t nSize{0};
    int64_t ubSize{0};
    int64_t realCoreNum{0};
    int64_t threadNum{0};
    int64_t mainBlockCount{0};
    int64_t mainBlockFactor{0};
    int64_t tailBlockFactor{0};
};

struct MatrixDiagPureCopyTilingData {
    int64_t size{0};
    int64_t ubSize{0};
    int64_t realCoreNum{0};
    int64_t mainBlockCount{0};
    int64_t mainBlockFactor{0};
    int64_t tailBlockFactor{0};
};
}
#endif  // OP_KERNEL_MATRIX_DIAG_TILING_DATA_STRUCT_H_