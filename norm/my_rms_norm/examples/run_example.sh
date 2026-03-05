#!/bin/bash

# 设置环境变量
export ASCEND_HOME=/home/developer/Ascend/cann-9.0.0
export CANN_ROOT=${ASCEND_HOME}/aarch64-linux
export CUSTOM_OPP_PATH=${ASCEND_HOME}/vendors/custom_math
export LD_LIBRARY_PATH=${CANN_ROOT}/lib64:${CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}
export ASCEND_CUSTOM_OPP_PATH=${CUSTOM_OPP_PATH}:${ASCEND_CUSTOM_OPP_PATH}

# 设置 TBE 算子路径
export TBE_IMPL_PATH=${CUSTOM_OPP_PATH}/op_impl/ai_core/tbe
export ASCEND_OPP_BUILT_IN=${ASCEND_HOME}/opp/built-in
export ASCEND_OPP_VENDOR=${CUSTOM_OPP_PATH}

# 设置日志级别以获取更多信息
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=1

echo "Running MyRmsNorm example..."
echo "================================"
echo "Environment:"
echo "  ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
echo "  TBE_IMPL_PATH=$TBE_IMPL_PATH"
echo "================================"
./test_aclnn_my_rms_norm

if [ $? -eq 0 ]; then
    echo ""
    echo "================================"
    echo "Example executed successfully!"
else
    echo ""
    echo "================================"
    echo "Example execution failed!"
    exit 1
fi
