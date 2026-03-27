#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
TOOLKIT_ROOT="${ASCEND_HOME_DIR:-/usr/local/Ascend/ascend-toolkit/latest}"
CUSTOM_INSTALL_ROOT="${CUSTOM_INSTALL_ROOT:-}"
CUSTOM_ENV_FILE="${CUSTOM_ENV_FILE:-}"

prepend_unique_path() {
    local var_name="$1"
    local path_value="$2"
    if [ -z "${path_value}" ] || [ ! -d "${path_value}" ]; then
        return
    fi
    local current_value="${!var_name:-}"
    case ":${current_value}:" in
        *":${path_value}:"*) ;;
        *)
            if [ -n "${current_value}" ]; then
                printf -v "${var_name}" '%s:%s' "${path_value}" "${current_value}"
            else
                printf -v "${var_name}" '%s' "${path_value}"
            fi
            export "${var_name}"
            ;;
    esac
}

discover_custom_install_root() {
    if [ -n "${CUSTOM_INSTALL_ROOT}" ] && [ -d "${CUSTOM_INSTALL_ROOT}" ]; then
        printf '%s\n' "${CUSTOM_INSTALL_ROOT}"
        return
    fi

    local probe_root="${PROJECT_ROOT}"
    while [ -n "${probe_root}" ] && [ "${probe_root}" != "/" ]; do
        if [ -d "${probe_root}/install_out" ]; then
            printf '%s\n' "${probe_root}/install_out"
            return
        fi
        probe_root="$(dirname -- "${probe_root}")"
    done

    printf '%s\n' "${PROJECT_ROOT}/install_out"
}

discover_custom_env_file() {
    if [ -n "${CUSTOM_ENV_FILE}" ] && [ -f "${CUSTOM_ENV_FILE}" ]; then
        printf '%s\n' "${CUSTOM_ENV_FILE}"
        return
    fi
    if [ -f "${CUSTOM_INSTALL_ROOT}/bin/set_env.bash" ]; then
        printf '%s\n' "${CUSTOM_INSTALL_ROOT}/bin/set_env.bash"
        return
    fi
    if [ -d "${CUSTOM_INSTALL_ROOT}/vendors" ]; then
        find "${CUSTOM_INSTALL_ROOT}/vendors" -mindepth 3 -maxdepth 3 -path '*/bin/set_env.bash' | sort | head -n 1
    fi
}

append_custom_runtime_paths() {
    prepend_unique_path LD_LIBRARY_PATH "${CUSTOM_INSTALL_ROOT}/op_api/lib"
    prepend_unique_path ASCEND_CUSTOM_OPP_PATH "${CUSTOM_INSTALL_ROOT}"
    if [ ! -d "${CUSTOM_INSTALL_ROOT}/vendors" ]; then
        return
    fi
    local vendor_root
    while IFS= read -r vendor_root; do
        [ -n "${vendor_root}" ] || continue
        prepend_unique_path ASCEND_CUSTOM_OPP_PATH "${vendor_root}"
        prepend_unique_path LD_LIBRARY_PATH "${vendor_root}/op_api/lib"
    done < <(find "${CUSTOM_INSTALL_ROOT}/vendors" -mindepth 1 -maxdepth 1 -type d | sort)
}

prepare_env() {
    export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-}"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    CUSTOM_INSTALL_ROOT="$(discover_custom_install_root)"
    export CUSTOM_INSTALL_ROOT
    CUSTOM_ENV_FILE="$(discover_custom_env_file)"
    mapfile -t _torch_runtime_libs < <(python3 - <<'PY'
import os
import torch
import torch_npu

print(os.path.join(os.path.dirname(torch.__file__), "lib"))
print(os.path.join(os.path.dirname(torch_npu.__file__), "lib"))
PY
)
    for _lib_dir in "${_torch_runtime_libs[@]}"; do
        if [ -d "${_lib_dir}" ]; then
            export LD_LIBRARY_PATH="${_lib_dir}:${LD_LIBRARY_PATH}"
        fi
    done
    if [ -f "${TOOLKIT_ROOT}/bin/set_env.bash" ]; then
        # shellcheck disable=SC1090
        source "${TOOLKIT_ROOT}/bin/set_env.bash"
    fi
    export ASCEND_CUSTOM_COMPILE_SOC_VERSION="${ASCEND_CUSTOM_COMPILE_SOC_VERSION:-Ascend910B3}"
    if [ -f "${CUSTOM_ENV_FILE}" ]; then
        # shellcheck disable=SC1090
        source "${CUSTOM_ENV_FILE}"
    fi
    append_custom_runtime_paths
}

build_wheel() {
    prepare_env
    cd "${SCRIPT_DIR}"
    (
        flock 9
        rm -rf build dist custom_ops*.egg-info
        python3 setup.py build bdist_wheel
        pip3 install dist/custom_ops*.whl --force-reinstall --no-deps
    ) 9>"${SCRIPT_DIR}/.build_wheel.lock"
}

smoke() {
    build_wheel
    cd "${SCRIPT_DIR}"
    python3 - <<'PY'
import custom_ops_lib
print("custom_ops_lib import success")
PY
}

run_correctness() {
    local spec="${1:-quick}"
    build_wheel
    cd "${SCRIPT_DIR}"
    python3 test_op.py correctness "${spec}"
}

run_profile() {
    local spec="${1:-perf}"
    local timeout_s="${MSPROF_TIMEOUT:-600}"
    build_wheel
    cd "${SCRIPT_DIR}"
    rm -rf PROF_*
    timeout "${timeout_s}" msprof --application="python3 test_op.py profile ${spec}"
    python3 parse_msprof.py --search-root "${SCRIPT_DIR}" --op-name ReduceLogSumExp
}

run_compare_tbe() {
    local spec="${1:-compare}"
    build_wheel
    cd "${SCRIPT_DIR}"
    python3 test_op.py compare_tbe "${spec}"
}

usage() {
    cat <<'EOF'
用法:
  bash tests/ut/op_api/run.sh smoke
  bash tests/ut/op_api/run.sh build
  bash tests/ut/op_api/run.sh correctness [quick|all|stress|caseN]
  bash tests/ut/op_api/run.sh profile [perf|stress|caseN]
  bash tests/ut/op_api/run.sh compare_tbe [compare|fallback|caseN]
  bash tests/ut/op_api/run.sh all
EOF
}

cmd="${1:-smoke}"
case "${cmd}" in
    smoke)
        smoke
        ;;
    build)
        build_wheel
        ;;
    correctness)
        run_correctness "${2:-quick}"
        ;;
    profile)
        run_profile "${2:-perf}"
        ;;
    compare_tbe)
        run_compare_tbe "${2:-compare}"
        ;;
    all)
        run_correctness all
        run_profile perf
        ;;
    *)
        usage
        exit 1
        ;;
esac
