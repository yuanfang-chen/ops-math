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
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
TOOLKIT_ROOT="${ASCEND_HOME_DIR:-/usr/local/Ascend/ascend-toolkit/latest}"
CUSTOM_ENV_FILE="${CUSTOM_ENV_FILE:-}"
if [ -z "${CUSTOM_ENV_FILE}" ]; then
    if [ -f "${PROJECT_ROOT}/install_out/bin/set_env.bash" ]; then
        CUSTOM_ENV_FILE="${PROJECT_ROOT}/install_out/bin/set_env.bash"
    else
        CUSTOM_ENV_FILE="${PROJECT_ROOT}/install_out/vendors/customize_reduce_log_sum_exp/bin/set_env.bash"
    fi
fi
COMMON_ENV_FILE="${PROJECT_ROOT}/tests/common_test_env.sh"
OUT_ROOT="${MSOPST_OUT_ROOT:-${SCRIPT_DIR}/out}"
TEMPLATE_JSON="${SCRIPT_DIR}/reduce_log_sum_exp_msopst.json"
EXPECT_SCRIPT="${SCRIPT_DIR}/reduce_log_sum_exp_expect.py"
RENDERED_JSON="${OUT_ROOT}/reduce_log_sum_exp_msopst.rendered.json"

# shellcheck disable=SC1090
source "${COMMON_ENV_FILE}"

render_case() {
    mkdir -p "${OUT_ROOT}"
    python3 - "${TEMPLATE_JSON}" "${EXPECT_SCRIPT}" "${RENDERED_JSON}" <<'PY'
import json
import pathlib
import sys

template_path = pathlib.Path(sys.argv[1]).resolve()
expect_path = pathlib.Path(sys.argv[2]).resolve()
rendered_path = pathlib.Path(sys.argv[3]).resolve()

data = json.loads(template_path.read_text(encoding="utf-8"))
for case in data:
    key = case.get("calc_expect_func_file", "")
    case["calc_expect_func_file"] = key.replace("__EXPECT_SCRIPT__", str(expect_path))

rendered_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
print(rendered_path)
PY
}

prepare_env() {
    export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-}"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    local custom_install_root="${PROJECT_ROOT}/install_out"
    local custom_vendor_root="${custom_install_root}/vendors/customize_reduce_log_sum_exp"
    local custom_opapi_lib="${custom_install_root}/op_api/lib"
    local custom_vendor_opapi_lib="${custom_vendor_root}/op_api/lib"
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
    source_test_env "$(get_cann_root)" "${TOOLKIT_ROOT}"
    export_host_compile_env "$(get_cann_root)"
    if [ -f "${CUSTOM_ENV_FILE}" ]; then
        # shellcheck disable=SC1090
        source "${CUSTOM_ENV_FILE}"
    fi
    if [ -d "${custom_opapi_lib}" ]; then
        export ASCEND_CUSTOM_OPP_PATH="${custom_opapi_lib}:${ASCEND_CUSTOM_OPP_PATH}"
        export LD_LIBRARY_PATH="${custom_opapi_lib}:${LD_LIBRARY_PATH}"
    fi
    if [ -d "${custom_vendor_root}" ]; then
        export ASCEND_CUSTOM_OPP_PATH="${custom_vendor_root}:${ASCEND_CUSTOM_OPP_PATH}"
    fi
    if [ -d "${custom_vendor_opapi_lib}" ]; then
        export ASCEND_CUSTOM_OPP_PATH="${custom_vendor_opapi_lib}:${ASCEND_CUSTOM_OPP_PATH}"
        export LD_LIBRARY_PATH="${custom_vendor_opapi_lib}:${LD_LIBRARY_PATH}"
    fi
}

usage() {
    cat <<'EOF'
用法:
  bash tests/st/run_msopst_host.sh render
  bash tests/st/run_msopst_host.sh run
EOF
}

cmd="${1:-render}"
case "${cmd}" in
    render)
        render_case
        ;;
    run)
        host_soc="${HOST_SOC_VERSION:-${SOC_VERSION:-$(detect_msopst_soc)}}"
        prepare_env
        render_case
        msopst run \
            -i "${RENDERED_JSON}" \
            -soc "${host_soc}" \
            -d "${DEVICE_ID:-0}" \
            -out "${OUT_ROOT}" \
            -err_report true
        ;;
    *)
        usage
        exit 1
        ;;
esac
