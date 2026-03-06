#!/bin/bash
# ============================================================================
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

echo "=========================================="
echo "PadV2 ST Test - Build and Run"
echo "=========================================="

# 默认使用 Mock 模式
USE_MOCK=${USE_MOCK:-ON}

echo "USE_MOCK: ${USE_MOCK}"
echo "Project root: ${PROJECT_ROOT}"
echo "Script dir: ${SCRIPT_DIR}"

# 1. 创建 build 目录
BUILD_DIR="${SCRIPT_DIR}/build"
echo "Build directory: ${BUILD_DIR}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# 2. 运行 CMake
echo ""
echo "=========================================="
echo "Running CMake..."
echo "=========================================="
cmake .. -DUSE_MOCK="${USE_MOCK}"

# 3. 编译
echo ""
echo "=========================================="
echo "Building..."
echo "=========================================="
make -j$(nproc)

# 4. 运行测试
echo ""
echo "=========================================="
echo "Running tests..."
echo "=========================================="
./test_aclnn_padv2

# 5. 检查结果
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ TEST PASSED"
    echo "=========================================="
    exit 0
else
    echo ""
    echo "=========================================="
    echo "✗ TEST FAILED"
    echo "=========================================="
    exit 1
fi
