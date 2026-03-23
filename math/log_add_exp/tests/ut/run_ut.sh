#!/bin/bash
# LogAddExp UT test execution script

set -e

# ============================================================================
# Configuration
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
CLEAN_BUILD=true
VERBOSE=""

# ============================================================================
# Help
# ============================================================================
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "LogAddExp UT tests: Tiling logic, InferShape, parameter validation"
    echo ""
    echo "Options:"
    echo "  -c, --clean      Clean build directory (default: true)"
    echo "  -v, --verbose    Show detailed output"
    echo "  -h, --help       Show help"
    echo ""
    echo "Examples:"
    echo "  $0                     # Default: clean + build + run"
    echo "  $0 --clean false       # Incremental build"
    echo "  $0 --verbose           # Verbose output"
}

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--clean)
            if [ "$2" = "false" ]; then
                CLEAN_BUILD=false
                shift 2
            else
                CLEAN_BUILD=true
                shift
            fi
            ;;
        -v|--verbose)
            VERBOSE="VERBOSE=1"
            shift
            ;;
        -h|--help)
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
echo "LogAddExp UT Tests"
echo "========================================"
echo "Clean build: ${CLEAN_BUILD}"
echo "Working dir: ${SCRIPT_DIR}"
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

echo "Dependencies check passed"
echo ""

# ============================================================================
# Set environment variables
# ============================================================================
echo "Setting environment variables..."

if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "Warning: ASCEND_HOME_PATH not set"
    echo "Using default: /home/developer/Ascend/cann"
    export ASCEND_HOME_PATH=/home/developer/Ascend/cann
fi

export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}
echo "LD_LIBRARY_PATH: ${ASCEND_HOME_PATH}/lib64"

echo "Environment setup complete"
echo ""

# ============================================================================
# Clean build directory
# ============================================================================
if [ "$CLEAN_BUILD" = true ]; then
    echo "Cleaning build directory..."
    rm -rf "${BUILD_DIR}"
fi

# ============================================================================
# Create build directory
# ============================================================================
echo "Creating build directory..."
mkdir -p "${BUILD_DIR}"

# ============================================================================
# CMake configure
# ============================================================================
echo ""
echo "CMake configure..."
cd "${BUILD_DIR}"

cmake .. ${VERBOSE}

if [ $? -ne 0 ]; then
    echo "Error: CMake configure failed"
    exit 1
fi

# ============================================================================
# Build
# ============================================================================
echo ""
echo "Building UT tests..."
make -j$(nproc) ${VERBOSE}

if [ $? -ne 0 ]; then
    echo "Error: Build failed"
    exit 1
fi

echo "Build successful"
echo ""

# ============================================================================
# Run UT tests
# ============================================================================
echo "========================================"
echo "Running UT Tests"
echo "========================================"

cd "${BUILD_DIR}/op_host"

if [ ! -f "./log_add_exp_op_host_ut" ]; then
    echo "Error: UT executable not found"
    exit 1
fi

./log_add_exp_op_host_ut

TEST_RESULT=$?

# ============================================================================
# Output result
# ============================================================================
echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "Test Result: PASS"
else
    echo "Test Result: FAIL"
fi
echo "========================================"
echo ""

exit $TEST_RESULT
