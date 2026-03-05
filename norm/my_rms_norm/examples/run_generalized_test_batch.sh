#!/bin/bash

# MyRmsNorm Generalized Test - Batch Runner
# Runs tests in smaller batches to avoid timeout

set -e

export ASCEND_HOME_DIR=/home/developer/Ascend/cann-9.0.0
export LD_LIBRARY_PATH=${ASCEND_HOME_DIR}/aarch64-linux/lib64:${ASCEND_HOME_DIR}/opp/vendors/custom_math/op_api/lib:${LD_LIBRARY_PATH}

TEST_PROG="./test_aclnn_my_rms_norm_generalized"
OUTPUT_FILE="generalized_test_results.txt"

echo "============================================================"
echo "MyRmsNorm Generalized Test - Batch Execution"
echo "============================================================"
echo ""
echo "Start time: $(date)"
echo "" | tee ${OUTPUT_FILE}

# Run test with output redirect to file and console
timeout 600 ${TEST_PROG} 2>&1 | tee -a ${OUTPUT_FILE}

TEST_EXIT_CODE=${PIPESTATUS[0]}

echo "" | tee -a ${OUTPUT_FILE}
echo "End time: $(date)" | tee -a ${OUTPUT_FILE}
echo "Exit code: ${TEST_EXIT_CODE}" | tee -a ${OUTPUT_FILE}

if [ ${TEST_EXIT_CODE} -eq 0 ]; then
    echo "✅ All tests passed!"
    exit 0
elif [ ${TEST_EXIT_CODE} -eq 124 ]; then
    echo "⚠️ Test timed out after 10 minutes"
    exit 1
else
    echo "❌ Test failed with exit code ${TEST_EXIT_CODE}"
    exit ${TEST_EXIT_CODE}
fi
