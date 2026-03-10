#!/bin/bash
# Compile C++ test code for my_apply_adam_w_v2

set -e

source /home/developer/Ascend/cann-9.0.0/set_env.sh

OP_DIR="/mnt/workspace/gitCode/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adam_w_v2"
BUILD_DIR="${OP_DIR}/examples/build"

mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

# Compiler flags
CXX_FLAGS="-std=c++17 -fPIE -fPIC"
INC_FLAGS="-I${OP_DIR}/op_api \
    -I${ASCEND_TOOLKIT_HOME}/runtime/include \
    -I${ASCEND_TOOLKIT_HOME}/runtime/include/aclnn \
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include \
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnnop"

# Library paths
LIB_FLAGS="-L${ASCEND_TOOLKIT_HOME}/opp/vendors/custom_math/op_api/lib \
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib \
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/devlib"

echo "=== Compiling test_aclnn_my_apply_adam_w_v2.cpp ==="

# Compile test binary
g++ ${CXX_FLAGS} ${INC_FLAGS} \
    ${OP_DIR}/examples/test_aclnn_my_apply_adam_w_v2.cpp \
    ${LIB_FLAGS} \
    -lcust_opapi \
    -lacl_rt \
    -laclnn \
    -o test_aclnn_my_apply_adam_w_v2 \
    2>&1

echo "=== Compilation successful ==="
ls -la test_aclnn_my_apply_adam_w_v2
