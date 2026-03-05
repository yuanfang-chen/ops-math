#!/bin/bash

# MyRmsNorm Generalized Test Run Script

set -e

echo "=================================================="
echo "Running MyRmsNorm Generalized Test"
echo "=================================================="
echo ""

# Check executable exists
if [ ! -f "test_aclnn_my_rms_norm_generalized" ]; then
    echo "Error: Executable not found. Please run build_generalized_test.sh first."
    exit 1
fi

# Set environment variables
export LD_LIBRARY_PATH=${ASCEND_HOME_DIR}/lib64:${ASCEND_OPP_PATH}/vendors/custom_math/op_api/lib:$LD_LIBRARY_PATH

echo "LD_LIBRARY_PATH set"
echo ""

# Run test
echo "Starting test..."
echo "=================================================="
echo ""

./test_aclnn_my_rms_norm_generalized

TEST_RESULT=$?

echo ""
echo "=================================================="
if [ $TEST_RESULT -eq 0 ]; then
    echo "✅ All tests PASSED!"
else
    echo "❌ Some tests FAILED!"
fi
echo "=================================================="
echo ""

exit $TEST_RESULT
