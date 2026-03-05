#!/bin/bash

# 设置环境变量
export ASCEND_HOME=/home/developer/Ascend/cann-9.0.0
export CANN_ROOT=${ASCEND_HOME}/aarch64-linux
export CUSTOM_OPP_PATH=${ASCEND_HOME}/vendors/custom_math
export LD_LIBRARY_PATH=${CANN_ROOT}/lib64:${CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}

# 编译 example
echo "Compiling MyRmsNorm example..."
g++ -o test_aclnn_my_rms_norm test_aclnn_my_rms_norm.cpp \
    -I${CANN_ROOT}/include \
    -I../op_api \
    -L${CANN_ROOT}/lib64 \
    -L${CUSTOM_OPP_PATH}/op_api/lib \
    -lascendcl -lcust_opapi -lopapi_math -lnnopbase -lexe_graph -lgraph_base -lerror_manager \
    -Wl,--no-as-needed \
    -std=c++17 -O2

if [ $? -eq 0 ]; then
    echo "Compilation successful!"
    echo "Executable: ./test_aclnn_my_rms_norm"
else
    echo "Compilation failed!"
    exit 1
fi
