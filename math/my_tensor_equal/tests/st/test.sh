#!/bin/bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
OP_DIR=$(cd "${SCRIPT_DIR}/../.." && pwd)
BUILD_DIR="${OP_DIR}/build_out"

echo "=========================================="
echo "MyTensorEqual ST Test Script"
echo "=========================================="

if [ ! -d "${BUILD_DIR}" ]; then
    echo "Error: build_out directory not found. Please build the operator first."
    echo "Run: cd ops-math && bash build.sh --ops=my_tensor_equal --soc=Ascend910B -j8"
    exit 1
fi

WHL_FILE=$(find "${BUILD_DIR}" -name "*.whl" | head -1)
if [ -z "${WHL_FILE}" ]; then
    echo "Error: No .whl file found in build_out directory."
    exit 1
fi

echo "Installing operator package: ${WHL_FILE}"
pip install "${WHL_FILE}" --force-reinstall

ST_DIR="${SCRIPT_DIR}/aclnn"
BUILD_ST_DIR="${ST_DIR}/build"

echo "Building ST test..."
mkdir -p "${BUILD_ST_DIR}"
cd "${BUILD_ST_DIR}"
cmake ..
make -j$(nproc)

echo ""
echo "Running ST test..."
./test_aclnn_my_tensor_equal

echo ""
echo "=========================================="
echo "ST Test completed"
echo "=========================================="
