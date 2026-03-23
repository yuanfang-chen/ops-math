#!/bin/bash

echo "========================================"
echo "LogAddExp Large Shape Bandwidth Test"
echo "========================================"

# Set environment
source /home/developer/Ascend/latest/vendors/log_add_exp_custom/bin/set_env.bash

# Build directory
BUILD_DIR="build_bandwidth"
rm -rf ${BUILD_DIR}
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

# CMake configure
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DTEST_TARGET=test_large_bandwidth \
         -DCANN_ROOT=${ASCEND_HOME_PATH}

if [ $? -ne 0 ]; then
    echo "CMake configure failed"
    exit 1
fi

# Build
make -j8

if [ $? -ne 0 ]; then
    echo "Build failed"
    exit 1
fi

echo ""
echo "========================================"
echo "Running Large Shape Bandwidth Test"
echo "========================================"

# Run test
./test_large_bandwidth

exit $?
