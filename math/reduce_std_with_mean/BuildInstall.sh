#!/bin/bash

set -euo pipefail

CURRENT_DIR=$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)

JSON_PATH="${CURRENT_DIR}/build_backend/spec/ReduceStdWithMean.json"
PROJECT_DIR="${CURRENT_DIR}/build_backend/Project_v2"
TMP_PROJECT_DIR="${CURRENT_DIR}/build_backend/.Project_v2_tmp"
CANONICAL_HOST_DIR="${CURRENT_DIR}/op_host"
CANONICAL_KERNEL_DIR="${CURRENT_DIR}/op_kernel"
SOC_VERSION="${SOC_VERSION:-Ascend910B3}"
BUILD_TIMEOUT_SEC="${BUILD_TIMEOUT_SEC:-1800}"
FORCE_REGEN="${FORCE_REGEN:-0}"

if [ -n "${ASCEND_INSTALL_PATH:-}" ]; then
    _ASCEND_INSTALL_PATH="${ASCEND_INSTALL_PATH}"
elif [ -n "${ASCEND_HOME_PATH:-}" ]; then
    _ASCEND_INSTALL_PATH="${ASCEND_HOME_PATH}"
elif [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
    _ASCEND_INSTALL_PATH="$HOME/Ascend/ascend-toolkit/latest"
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

source "${_ASCEND_INSTALL_PATH}/bin/setenv.bash"
export ASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-${_ASCEND_INSTALL_PATH}}"

sync_project_sources() {
    mkdir -p "$(dirname "${PROJECT_DIR}")"
    rm -rf "${PROJECT_DIR}/op_host" "${PROJECT_DIR}/op_kernel"
    cp -a "${CANONICAL_HOST_DIR}" "${PROJECT_DIR}/op_host"
    cp -a "${CANONICAL_KERNEL_DIR}" "${PROJECT_DIR}/op_kernel"
}

if [ "${FORCE_REGEN}" = "1" ] || [ ! -d "${PROJECT_DIR}" ]; then
    echo "[INFO] 使用原型文件生成工程: ${JSON_PATH}"
    rm -rf "${TMP_PROJECT_DIR}"
    msopgen gen \
        -i "${JSON_PATH}" \
        -f aclnn \
        -c "ai_core-${SOC_VERSION}" \
        -lan cpp \
        -out "${TMP_PROJECT_DIR}"
    rm -rf "${PROJECT_DIR}"
    mv "${TMP_PROJECT_DIR}" "${PROJECT_DIR}"
else
    echo "[INFO] 检测到已有工程，跳过 msopgen；如需重生成请设置 FORCE_REGEN=1"
fi

echo "[INFO] 同步规范目录源码到构建后端"
sync_project_sources

echo "[INFO] 开始编译算子工程: ${PROJECT_DIR}"
(
    cd "${PROJECT_DIR}"
    timeout "${BUILD_TIMEOUT_SEC}" bash build.sh
)
ret=$?
if [ ${ret} -eq 124 ]; then
    echo "[ERROR] 编译超时(${BUILD_TIMEOUT_SEC}s)"
    exit 1
elif [ ${ret} -ne 0 ]; then
    echo "[ERROR] 编译失败，退出码=${ret}"
    exit ${ret}
fi

OP_API_LIB="${PROJECT_DIR}/build_out/op_api/lib/libcust_opapi.so"
OP_API_HEADER="${PROJECT_DIR}/build_out/op_api/include/aclnn_reduce_std_with_mean_custom.h"

if [ ! -f "${OP_API_LIB}" ]; then
    echo "[ERROR] 未找到产物: ${OP_API_LIB}"
    exit 1
fi
if [ ! -f "${OP_API_HEADER}" ]; then
    echo "[ERROR] 未找到产物: ${OP_API_HEADER}"
    exit 1
fi

echo "[INFO] 本地部署路径:"
echo "       ASCEND_CUSTOM_OPP_PATH=${PROJECT_DIR}/build_out"
echo "       LD_LIBRARY_PATH=${PROJECT_DIR}/build_out/op_api/lib:\${LD_LIBRARY_PATH}"
echo "[INFO] BuildInstall 成功"
