#!/bin/bash
# log_add_exp ST test execution script

set -e

# ============================================================================
# Configuration
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
USE_MOCK=""  # Default: Real mode (NPU)

# ============================================================================
# Help
# ============================================================================
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --mock          Use Mock mode (CPU golden verification, no NPU needed)"
    echo "  --real          Use Real mode (NPU execution, default)"
    echo "  --clean         Clean build directory before building"
    echo "  --help          Show help"
    echo ""
    echo "Examples:"
    echo "  # Mock mode (no NPU)"
    echo "  $0 --mock"
    echo ""
    echo "  # Real mode (requires NPU)"
    echo "  $0"
}

# ============================================================================
# Parse arguments
# ============================================================================
CLEAN_BUILD=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --mock)
            USE_MOCK="-DUSE_MOCK=ON"
            shift
            ;;
        --real)
            USE_MOCK=""
            shift
            ;;
        --clean)
            CLEAN_BUILD="true"
            shift
            ;;
        --help|-h)
            show_help
            exit 0
            ;;
        *)
            echo "Unknown argument: $1"
            show_help
            exit 1
            ;;
    esac
done

# ============================================================================
# Display configuration
# ============================================================================
echo "========================================"
echo "LogAddExp ST Test"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "Mode: Mock (CPU golden verification)"
else
    echo "Mode: Real (NPU execution)"
fi
echo "Working directory: ${SCRIPT_DIR}"
echo "========================================"
echo ""

# ============================================================================
# Check dependencies
# ============================================================================
echo "Checking dependencies..."

if ! command -v cmake &> /dev/null; then
    echo "Error: cmake not found"
    exit 1
fi

if ! command -v g++ &> /dev/null; then
    echo "Error: g++ not found"
    exit 1
fi

if [ -z "$USE_MOCK" ]; then
    if [ -z "$ASCEND_HOME_PATH" ]; then
        echo "Warning: ASCEND_HOME_PATH not set"
        echo "Hint: source set_env.sh in CANN install directory"
    fi
fi

echo "Dependencies OK"
echo ""

# ============================================================================
# Clean build if requested
# ============================================================================
if [ -n "$CLEAN_BUILD" ] && [ -d "${BUILD_DIR}" ]; then
    echo "Cleaning build directory..."
    rm -rf "${BUILD_DIR}"
fi

# ============================================================================
# Build
# ============================================================================
echo "Creating build directory..."
mkdir -p "${BUILD_DIR}"

echo ""
echo "CMake configure..."
cd "${BUILD_DIR}"

if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    cmake ..
fi

if [ $? -ne 0 ]; then
    echo "Error: CMake configuration failed"
    exit 1
fi

echo ""
echo "Building..."
make -j$(nproc)

if [ $? -ne 0 ]; then
    echo "Error: Build failed"
    exit 1
fi

echo "Build successful"
echo ""

# ============================================================================
# Run tests
# ============================================================================
echo "========================================"
echo "Running tests"
echo "========================================"

./test_aclnn_log_add_exp

TEST_RESULT=$?

# ============================================================================
# Result
# ============================================================================
echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "Test result: PASS"
else
    echo "Test result: FAIL"
fi
echo "========================================"
echo ""

exit $TEST_RESULT
