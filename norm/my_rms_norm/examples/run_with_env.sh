#!/bin/bash

export ASCEND_HOME=/home/developer/Ascend/cann-9.0.0
export CANN_ROOT=${ASCEND_HOME}/aarch64-linux
export CUSTOM_OPP_PATH=${ASCEND_HOME}/vendors/custom_math
export LD_LIBRARY_PATH=${CANN_ROOT}/lib64:${CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}
export ASCEND_CUSTOM_OPP_PATH=${CUSTOM_OPP_PATH}
export PATH=${CANN_ROOT}/bin:${PATH}

# For dynamic op compilation
export ASCEND_OPP_BUILT_IN=${ASCEND_HOME}/opp/built-in
export ASCEND_OPP_VENDOR=${CUSTOM_OPP_PATH}
export TBE_IMPL_PATH=${CUSTOM_OPP_PATH}/op_impl/ai_core/tbe

# Enable op debug
export ASCEND_GLOBAL_LOG_LEVEL=1
export ASCEND_SLOG_PRINT_TO_STDOUT=0

echo "Running MyRmsNorm C++ example..."
echo "Environment variables set:"
echo "  ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
echo ""

cd norm/MyRmsNorm/examples
./test_aclnn_my_rms_norm

exit $?
