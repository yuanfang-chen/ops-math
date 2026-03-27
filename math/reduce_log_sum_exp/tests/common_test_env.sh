#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

get_cann_root() {
    if [ -n "${CANN_ROOT_DIR:-}" ] && [ -d "${CANN_ROOT_DIR}" ]; then
        realpath "${CANN_ROOT_DIR}"
        return 0
    fi
    if [ -n "${ASCEND_AICPU_PATH:-}" ] && [ -d "${ASCEND_AICPU_PATH}" ]; then
        realpath "${ASCEND_AICPU_PATH}"
        return 0
    fi
    if [ -n "${ASCEND_TOOLKIT_HOME:-}" ] && [ -d "${ASCEND_TOOLKIT_HOME}" ]; then
        realpath "${ASCEND_TOOLKIT_HOME}"
        return 0
    fi
    if [ -d "/usr/local/Ascend/cann" ]; then
        realpath "/usr/local/Ascend/cann"
        return 0
    fi
    if [ -d "/usr/local/Ascend/cann-8.5.1" ]; then
        realpath "/usr/local/Ascend/cann-8.5.1"
        return 0
    fi
    return 1
}

get_toolkit_root() {
    if [ -n "${ASCEND_HOME_DIR:-}" ] && [ -d "${ASCEND_HOME_DIR}" ]; then
        realpath "${ASCEND_HOME_DIR}"
        return 0
    fi
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        realpath "/usr/local/Ascend/ascend-toolkit/latest"
        return 0
    fi
    return 1
}

source_test_env() {
    local cann_root
    local toolkit_root
    cann_root="${1:-$(get_cann_root)}"
    toolkit_root="${2:-$(get_toolkit_root)}"

    if [ -f "${cann_root}/set_env.sh" ]; then
        # shellcheck disable=SC1090
        source "${cann_root}/set_env.sh"
    fi
    if [ -f "${toolkit_root}/bin/set_env.bash" ]; then
        # shellcheck disable=SC1090
        source "${toolkit_root}/bin/set_env.bash"
    fi
}

export_host_compile_env() {
    local cann_root
    local arch_os
    cann_root="${1:-$(get_cann_root)}"
    arch_os="$(uname -m)-linux"

    export DDK_PATH="${DDK_PATH:-${cann_root}}"
    if [ -d "${DDK_PATH}/${arch_os}/devlib" ]; then
        export NPU_HOST_LIB="${NPU_HOST_LIB:-${DDK_PATH}/${arch_os}/devlib}"
    fi
}

detect_chip_name() {
    if [ -n "${ASCEND_CHIP_NAME:-}" ]; then
        printf '%s\n' "${ASCEND_CHIP_NAME}"
        return 0
    fi

    if command -v npu-smi >/dev/null 2>&1; then
        local chip
        chip="$(npu-smi info 2>/dev/null | awk -F'|' '
            $2 ~ /^[[:space:]]*[0-9]+[[:space:]]+[A-Za-z0-9_]+[[:space:]]*$/ {
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2)
                split($2, fields, /[[:space:]]+/)
                if (length(fields) >= 2) {
                    print fields[2]
                    exit
                }
            }')"
        if [ -n "${chip}" ]; then
            printf '%s\n' "${chip}"
            return 0
        fi
    fi

    return 1
}

detect_msopst_soc() {
    local chip
    chip="$(detect_chip_name)"
    if [ -z "${chip}" ]; then
        return 1
    fi
    printf 'Ascend%s\n' "${chip}"
}

detect_kernel_ut_soc() {
    local chip
    chip="$(detect_chip_name)"
    if [ -z "${chip}" ]; then
        return 1
    fi
    case "${chip}" in
        910B*)
            # msopst 生成的上板框架在 910B 系列上可复用 220 架构的 ascend910B1 目标。
            printf 'ascend910B1\n'
            ;;
        910*)
            printf 'ascend910\n'
            ;;
        310P*)
            printf 'ascend310p\n'
            ;;
        610*)
            printf 'ascend610\n'
            ;;
        *)
            return 1
            ;;
    esac
}
