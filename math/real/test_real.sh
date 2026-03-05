#!/bin/bash
# Test script for Real operator
# This script tests the Real operator implementation

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
TEST_EXEC="${BUILD_DIR}/math/real/examples/test_real_apt"

echo "=== Building Real operator test ==="
cd /mnt/workspace/gitCode/alfengyuan/ops-math
bash build.sh math/real

if [ $? -ne 0 ]; then
    echo "Build failed!"
    exit 1
fi

echo "=== Running Real operator test ==="
if [ ! -f "${TEST_EXEC}" ]; then
    echo "Test executable not found: ${TEST_EXEC}"
    exit 1
fi

${TEST_EXEC}

if [ $? -eq 0 ]; then
    echo "=== Real operator test PASSED ==="
    exit 0
else
    echo "=== Real operator test FAILED ==="
    exit 1
fi
