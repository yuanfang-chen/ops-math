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
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnnop \
    -I${ASCEND_TOOLKIT_HOME}/lib64"

# Library paths
LIB_FLAGS="-L${ASCEND_TOOLKIT_HOME}/opp/vendors/custom_math/op_api/lib \
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64 \
    -L${ASCEND_TOOLKIT_HOME}/lib64"

# Link order matters - put dependent libs after the ones that need them
echo "=== Compiling test_aclnn_my_apply_adam_w_v2.cpp ==="

BUILD_DIR="/mnt/workspace/gitCode/ascendc-agent/examples/operator-develop-agents/ops-math/build"
CUSTOM_LIB_DIR="/home/developer/Ascend/cann-9.0.0/opp/vendors/custom_math/op_api/lib"

# Compile test binary
g++ ${CXX_FLAGS} ${INC_FLAGS} \
    ${OP_DIR}/examples/test_aclnn_my_apply_adam_w_v2.cpp \
    -o test_aclnn_my_apply_adam_w_v2 \
    ${BUILD_DIR}/libopapi_math.so \
    ${BUILD_DIR}/libophost_math.so \
    -Wl,--no-as-needed \
    -L${CUSTOM_LIB_DIR} \
    -lcust_opapi \
    -L${ASCEND_TOOLKIT_HOME}/lib64 \
    -lacl_rt \
    -lnnopbase \
    -Wl,-rpath,${BUILD_DIR} \
    -Wl,-rpath,${CUSTOM_LIB_DIR} \
    -Wl,-rpath,${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64 \
    -Wl,-rpath,${ASCEND_TOOLKIT_HOME}/lib64 \
    2>&1

echo "=== Compilation successful ==="
ls -la test_aclnn_my_apply_adam_w_v2
