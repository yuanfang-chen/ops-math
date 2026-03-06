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
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)

echo "=========================================="
echo "PadV2 ST Test - One-Click Test Script"
echo "=========================================="

# 默认使用 Mock 模式
USE_MOCK=${USE_MOCK:-ON}

echo "USE_MOCK: ${USE_MOCK}"
echo "Project root: ${PROJECT_ROOT}"
echo "Script dir: ${SCRIPT_DIR}"

# 1. 检查是否需要安装算子包（仅真实模式）
if [ "${USE_MOCK}" = "OFF" ]; then
    echo ""
    echo "=========================================="
    echo "Installing operator package..."
    echo "=========================================="
    
    BUILD_OUT_DIR="${PROJECT_ROOT}/build_out"
    if [ ! -d "${BUILD_OUT_DIR}" ]; then
        echo "ERROR: build_out directory not found: ${BUILD_OUT_DIR}"
        echo "Please build the operator first:"
        echo "  cd ${PROJECT_ROOT}"
        echo "  bash build.sh"
        exit 1
    fi
    
    # 查找 whl 文件
    WHL_FILE=$(find "${BUILD_OUT_DIR}/dist" -name "*.whl" | head -n 1)
    if [ -z "${WHL_FILE}" ]; then
        echo "ERROR: No whl file found in ${BUILD_OUT_DIR}/dist"
        exit 1
    fi
    
    echo "Installing: ${WHL_FILE}"
    pip install --force-reinstall "${WHL_FILE}"
fi

# 2. 运行 ACLNN 测试
echo ""
echo "=========================================="
echo "Running ACLNN tests..."
echo "=========================================="

cd "${SCRIPT_DIR}/aclnn"
bash run.sh

# 3. 检查结果
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ ALL TESTS PASSED"
    echo "=========================================="
    exit 0
else
    echo ""
    echo "=========================================="
    echo "✗ TESTS FAILED"
    echo "=========================================="
    exit 1
fi
