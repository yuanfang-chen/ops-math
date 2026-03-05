#!/bin/bash

# MyRmsNorm Generalized Test Build Script

set -e

echo "=================================================="
echo "Building MyRmsNorm Generalized Test"
echo "=================================================="

# Environment check
if [ -z "$ASCEND_HOME_DIR" ]; then
    echo "Error: ASCEND_HOME_DIR not set"
    exit 1
fi

if [ -z "$ASCEND_OPP_PATH" ]; then
    echo "Error: ASCEND_OPP_PATH not set"
    exit 1
fi

echo "ASCEND_HOME_DIR: $ASCEND_HOME_DIR"
echo "ASCEND_OPP_PATH: $ASCEND_OPP_PATH"
echo ""

# Additional paths
CANN_ROOT=${ASCEND_HOME_DIR}/aarch64-linux
CUSTOM_OPP_PATH=${ASCEND_OPP_PATH}/vendors/custom_math

# Compiler settings
CXX=g++
CXXFLAGS="-std=c++17 -O2 -Wall"

# Include paths
INCLUDES="-I${CANN_ROOT}/include \
          -I../op_api"

# Library paths
LIB_DIRS="-L${CANN_ROOT}/lib64 \
          -L${CUSTOM_OPP_PATH}/op_api/lib"

# Libraries
LIBS="-lascendcl -lcust_opapi -lnnopbase -lexe_graph -lgraph_base -lerror_manager -Wl,--no-as-needed"

# Source and output
SOURCE="test_aclnn_my_rms_norm_generalized.cpp"
OUTPUT="test_aclnn_my_rms_norm_generalized"

echo "Compiling..."
echo "Source: $SOURCE"
echo "Output: $OUTPUT"
echo ""

${CXX} ${CXXFLAGS} ${INCLUDES} ${SOURCE} -o ${OUTPUT} ${LIB_DIRS} ${LIBS}

if [ $? -eq 0 ]; then
    echo "=================================================="
    echo "✅ Build successful!"
    echo "=================================================="
    echo ""
    echo "Executable: $OUTPUT"
    echo ""
    echo "To run the test:"
    echo "  ./run_generalized_test.sh"
    echo ""
else
    echo "=================================================="
    echo "❌ Build failed!"
    echo "=================================================="
    exit 1
fi
