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
COMMON_ENV_FILE="${PROJECT_ROOT}/tests/common_test_env.sh"
OUT_ROOT="${KERNEL_UT_OUT_ROOT:-${SCRIPT_DIR}/out}"
RENDER_SCRIPT="${PROJECT_ROOT}/tests/st/run_msopst_host.sh"
RENDERED_JSON="${PROJECT_ROOT}/tests/st/out/reduce_log_sum_exp_msopst.rendered.json"
KERNEL_JSON="${OUT_ROOT}/reduce_log_sum_exp_kernel.rendered.json"
KERNEL_CPP="${PROJECT_ROOT}/op_kernel/reduce_log_sum_exp.cpp"

# shellcheck disable=SC1090
source "${COMMON_ENV_FILE}"

prepare_env() {
    source_test_env "$(get_cann_root)" "${TOOLKIT_ROOT}"
}

generate_case() {
    bash "${RENDER_SCRIPT}" render >/dev/null
    mkdir -p "${OUT_ROOT}"
    python3 - "${RENDERED_JSON}" "${KERNEL_JSON}" <<'PY'
import json
import pathlib
import sys

src = pathlib.Path(sys.argv[1]).resolve()
dst = pathlib.Path(sys.argv[2]).resolve()
data = json.loads(src.read_text(encoding="utf-8"))
if not data:
    raise SystemExit("未找到 kernel testcase")
dst.write_text(json.dumps([data[0]], ensure_ascii=False, indent=2), encoding="utf-8")
print(dst)
PY
    msopst ascendc_test \
        -i "${KERNEL_JSON}" \
        -kernel "${KERNEL_CPP}" \
        -out "${OUT_ROOT}"

    local generated_dir
    generated_dir="$(find "${OUT_ROOT}" -mindepth 2 -maxdepth 2 -type d -name ReduceLogSumExp | sort | tail -n 1)"
    if [ -z "${generated_dir}" ]; then
        echo "[ERROR] 未找到生成的 kernel UT 目录"
        exit 1
    fi
    python3 - "${generated_dir}" "${KERNEL_JSON}" "${PROJECT_ROOT}" <<'PY'
import functools
import json
import math
import operator
import pathlib
import textwrap
import sys


def prod(values):
    return functools.reduce(operator.mul, values, 1)


def normalize_axes(axes, rank):
    if rank == 0:
        return []
    if not axes:
        return list(range(rank))
    seen = set()
    normalized = []
    for axis in axes:
        axis = int(axis)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"非法 axis: {axis}, rank={rank}")
        if axis in seen:
            continue
        seen.add(axis)
        normalized.append(axis)
    normalized.sort()
    return normalized


generated_dir = pathlib.Path(sys.argv[1]).resolve()
kernel_json_path = pathlib.Path(sys.argv[2]).resolve()
project_root = pathlib.Path(sys.argv[3]).resolve()
case = json.loads(kernel_json_path.read_text(encoding="utf-8"))[0]

x_desc = case["input_desc"][0]
axes_desc = case["input_desc"][1]
y_desc = case["output_desc"][0]
keep_dims = bool(case["attr"][0]["value"])

x_shape = [int(dim) for dim in x_desc["shape"]]
axes_values = [int(axis) for axis in axes_desc["value"]]
y_shape = [int(dim) for dim in y_desc["shape"]]
rank = len(x_shape)
normalized_axes = normalize_axes(axes_values, rank)

reduced_mask = 0
for axis in normalized_axes:
    reduced_mask |= 1 << axis

strides = []
running = 1
for dim in reversed(x_shape):
    strides.append(running)
    running *= dim
input_strides = list(reversed(strides))

total_numel = prod(x_shape)
output_count = prod(y_shape)
reduce_count = 1
for axis in normalized_axes:
    reduce_count *= x_shape[axis]

if len(normalized_axes) == rank:
    mode_key = 1
elif normalized_axes and all(normalized_axes[idx] + 1 == normalized_axes[idx + 1] for idx in range(len(normalized_axes) - 1)):
    mode_key = 2
else:
    mode_key = 3

outer_size = 1
inner_size = 1
if mode_key == 2:
    first_axis = normalized_axes[0]
    last_axis = normalized_axes[-1]
    for dim in x_shape[:first_axis]:
        outer_size *= dim
    for dim in x_shape[last_axis + 1:]:
        inner_size *= dim

dtype_code = {
    "float16": 0,
    "float32": 1,
    "bfloat16": 2,
}[x_desc["type"][0]]
byte_size = {
    "float16": 2,
    "float32": 4,
    "bfloat16": 2,
    "int32": 4,
    "int64": 8,
}

x_bytes = total_numel * byte_size[x_desc["type"][0]]
axes_bytes = prod(axes_desc["shape"]) * byte_size[axes_desc["type"][0]]
y_bytes = output_count * byte_size[y_desc["type"][0]]

input_files = sorted((generated_dir / "data").glob("*_input_*.bin"))
if len(input_files) != 2:
    raise SystemExit("未找到预期的 kernel UT 输入文件")
output_file = pathlib.Path(str(input_files[0]).replace("_input_0.bin", "_output_0.bin"))

input_dims = x_shape + [0] * (16 - len(x_shape))
input_strides = input_strides + [0] * (16 - len(input_strides))

main_cpp = textwrap.dedent(
    f"""\
    /*
     * Copyright (c) 2026 Huawei Technologies Co., Ltd.
     * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
     * CANN Open Software License Agreement Version 2.0 (the "License").
     * Please refer to the License for details. You may not use this file except in compliance with the License.
     * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
     * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
     * See LICENSE in the root of the software repository for the full text of the License.
     *
     * 当前 main.cpp 由 ReduceLogSumExp 脚本二次生成，用于补齐 workspace/tiling 驱动逻辑。
     */
    #include "data_utils.h"
    #include "acl/acl.h"
    #include <cstdint>
    #include <cstring>
    #include "{(project_root / 'op_kernel' / 'reduce_log_sum_exp_tiling.h').as_posix()}"

    extern void reduce_log_sum_exp_do(uint32_t blockDim, void *l2ctrl, void *stream,
                                      uint8_t *x, uint8_t *axes, uint8_t *y,
                                      uint8_t *workspace, uint8_t *tiling);

    namespace {{

    constexpr size_t kXByteSize = {x_bytes}U;
    constexpr size_t kAxesByteSize = {axes_bytes}U;
    constexpr size_t kYByteSize = {y_bytes}U;
    constexpr uint32_t kBlockDim = 1U;

    void InitTiling(optiling::ReduceLogSumExpTilingData &tiling)
    {{
        std::memset(&tiling, 0, sizeof(tiling));
        tiling.mode_key = {mode_key}U;
        tiling.dtype_code = {dtype_code}U;
        tiling.keep_dims = {1 if keep_dims else 0}U;
        tiling.rank = {rank}U;
        tiling.block_dim = kBlockDim;
        tiling.reduced_mask = {reduced_mask}ULL;
        tiling.total_numel = {total_numel}ULL;
        tiling.output_count = {output_count}ULL;
        tiling.reduce_count = {reduce_count}ULL;
        tiling.outer_size = {outer_size}ULL;
        tiling.inner_size = {inner_size}ULL;
        const uint64_t dims[16] = {{ {", ".join(f"{value}ULL" for value in input_dims)} }};
        const uint64_t strides[16] = {{ {", ".join(f"{value}ULL" for value in input_strides)} }};
        for (size_t idx = 0; idx < 16; ++idx) {{
            tiling.input_dims[idx] = dims[idx];
            tiling.input_strides[idx] = strides[idx];
        }}
    }}

    }}  // namespace

    int32_t main(int32_t argc, char* argv[])
    {{
        (void)argc;
        (void)argv;
        aclInit(nullptr);
        aclrtContext context;
        int32_t deviceId = 0;
        CALL_RT(aclrtCreateContext(&context, deviceId));
        aclrtStream stream = nullptr;
        CALL_RT(aclrtCreateStream(&stream));
        size_t xFileSize = kXByteSize;
        size_t axesFileSize = kAxesByteSize;

        uint8_t *xHost = nullptr;
        uint8_t *xDevice = nullptr;
        CALL_RT(aclrtMallocHost((void**)(&xHost), kXByteSize));
        CALL_RT(aclrtMalloc((void**)&xDevice, kXByteSize, ACL_MEM_MALLOC_HUGE_FIRST));
        ReadFile("{input_files[0].as_posix()}", xFileSize, xHost, kXByteSize);
        CALL_RT(aclrtMemcpy(xDevice, kXByteSize, xHost, kXByteSize, ACL_MEMCPY_HOST_TO_DEVICE));

        uint8_t *axesHost = nullptr;
        uint8_t *axesDevice = nullptr;
        CALL_RT(aclrtMallocHost((void**)(&axesHost), kAxesByteSize));
        CALL_RT(aclrtMalloc((void**)&axesDevice, kAxesByteSize, ACL_MEM_MALLOC_HUGE_FIRST));
        ReadFile("{input_files[1].as_posix()}", axesFileSize, axesHost, kAxesByteSize);
        CALL_RT(aclrtMemcpy(axesDevice, kAxesByteSize, axesHost, kAxesByteSize, ACL_MEMCPY_HOST_TO_DEVICE));

        uint8_t *yHost = nullptr;
        uint8_t *yDevice = nullptr;
        CALL_RT(aclrtMallocHost((void**)(&yHost), kYByteSize));
        CALL_RT(aclrtMalloc((void**)&yDevice, kYByteSize, ACL_MEM_MALLOC_HUGE_FIRST));

        optiling::ReduceLogSumExpTilingData tilingHost;
        InitTiling(tilingHost);
        uint8_t *tilingDevice = nullptr;
        CALL_RT(aclrtMalloc((void**)&tilingDevice, sizeof(tilingHost), ACL_MEM_MALLOC_HUGE_FIRST));
        CALL_RT(aclrtMemcpy(tilingDevice, sizeof(tilingHost), &tilingHost, sizeof(tilingHost), ACL_MEMCPY_HOST_TO_DEVICE));

        reduce_log_sum_exp_do(kBlockDim, nullptr, stream, xDevice, axesDevice, yDevice, nullptr, tilingDevice);
        CALL_RT(aclrtSynchronizeStream(stream));
        CALL_RT(aclrtMemcpy(yHost, kYByteSize, yDevice, kYByteSize, ACL_MEMCPY_DEVICE_TO_HOST));

        WriteFile("{output_file.as_posix()}", yHost, kYByteSize);

        RETURN_IF_NOT_SUCCESS(aclrtFree(tilingDevice), "Failed to free tiling device memory.", GetRecentErrMsg());
        RETURN_IF_NOT_SUCCESS(aclrtFree(yDevice), "Failed to free y device memory.", GetRecentErrMsg());
        RETURN_IF_NOT_SUCCESS(aclrtFree(axesDevice), "Failed to free axes device memory.", GetRecentErrMsg());
        RETURN_IF_NOT_SUCCESS(aclrtFree(xDevice), "Failed to free x device memory.", GetRecentErrMsg());
        RETURN_IF_NOT_SUCCESS(aclrtFreeHost(yHost), "Failed to free y host memory.", GetRecentErrMsg());
        RETURN_IF_NOT_SUCCESS(aclrtFreeHost(axesHost), "Failed to free axes host memory.", GetRecentErrMsg());
        RETURN_IF_NOT_SUCCESS(aclrtFreeHost(xHost), "Failed to free x host memory.", GetRecentErrMsg());

        if (aclrtDestroyStream(stream) != ACL_SUCCESS) {{
            ERROR_LOG("aclrtDestroyStream failed.");
        }}
        if (aclFinalize() != ACL_SUCCESS) {{
            ERROR_LOG("aclFinalize failed.");
        }}
        return 0;
    }}
    """
)

cmake_lists = textwrap.dedent(
    """\
    cmake_minimum_required(VERSION 3.16)
    set(CMAKE_SYSTEM_NAME Linux)
    set(CMAKE_CXX_STANDARD 17)
    project(instrs_rdv)

    function(add_ccec_target)
        cmake_parse_arguments(NPU "" "TARGET;PRODUCT;CORE;OUTPUT_FILE" "CCE_FILE;CPP_FILE" ${ARGN})
        set(ascendc_inc_opts
            "-I${install_path}/include"
            "-I${install_path}/compiler/tikcpp/tikcfw"
            "-I${install_path}/compiler/tikcpp/tikcfw/impl"
            "-I${install_path}/compiler/tikcpp/tikcfw/interface"
            "-I${install_path}/tools/tikicpulib/lib/include"
        )
        set(ccec_base_opts
            "-O2" "-std=c++17"
            "-DREDUCE_LOG_SUM_EXP_KERNEL_RAW_TILING=1"
            "-L${install_path}/aarch64-linux/lib64"
            "-L${install_path}/aarch64-linux/devlib"
            "-L${install_path}/atc/lib64"
            "-lruntime" "-lascendcl" "-lstdc++"
        )
        set(ccec_extopts_ascend910_AiCore
            "--cce-aicore-arch=dav-c100"
        )
        set(ccec_extopts_ascend910
            "-L${install_path}/toolkit/tools/simulator/Ascend910A/lib"
            "-L${install_path}/tools/tikicpulib/lib/Ascend910A"
        )
        set(ccec_extopts_ascend910B1_AiCore
            "--cce-aicore-arch=dav-c220"
        )
        set(ccec_extopts_ascend910B1
            "-L${install_path}/toolkit/tools/simulator/Ascend910B1/lib"
            "-L${install_path}/tools/tikicpulib/lib/Ascend910B1"
        )
        set(ccec_extopts_ascend310p_AiCore
            "--cce-aicore-arch=dav-m200"
        )
        set(ccec_extopts_ascend310p_VectorCore
            "--cce-aicore-arch=dav-m200-vec"
        )
        set(ccec_extopts_ascend310p
            "-mllvm" "-cce-aicore-function-stack-size=16000"
            "-mllvm" "-cce-aicore-fp-ceiling=2"
            "-mllvm" "-cce-aicore-record-overflow=false"
            "-L${install_path}/toolkit/tools/simulator/Ascend310P1/lib"
            "-L${install_path}/tools/tikicpulib/lib/Ascend310P1"
        )

        add_custom_target(${NPU_TARGET} ALL
            COMMAND
                ccec -x cce ${NPU_CCE_FILE} -x c++ ${NPU_CPP_FILE}
                ${ccec_extopts_${NPU_PRODUCT}_${NPU_CORE}}
                ${ccec_extopts_${NPU_PRODUCT}}
                ${ascendc_inc_opts} ${ccec_base_opts}
                "-o" ${NPU_OUTPUT_FILE}
        )
    endfunction()

    set(cce_src
        {(project_root / 'op_kernel' / 'reduce_log_sum_exp.cpp').as_posix()}
    )

    set(cpp_src
        ${CMAKE_SOURCE_DIR}/main.cpp
    )

    add_ccec_target(TARGET ${smoke_testcase}_npu
        PRODUCT ${product_type}
        CORE ${core_type}
        CCE_FILE ${cce_src}
        CPP_FILE ${cpp_src}
        OUTPUT_FILE ${CMAKE_SOURCE_DIR}/${smoke_testcase}_npu
    )

    if (NOT DEFINED ENV{CMAKE_PREFIX_PATH})
        set(CMAKE_PREFIX_PATH ${install_path}/tools/tikicpulib/lib/cmake)
    endif()
    find_package(tikicpulib REQUIRED)

    add_executable(${smoke_testcase}_cpu
        ${CMAKE_SOURCE_DIR}/main.cpp
        {(project_root / 'op_kernel' / 'reduce_log_sum_exp.cpp').as_posix()}
    )

    target_include_directories(${smoke_testcase}_cpu PRIVATE
        ${install_path}/include
    )

    target_link_libraries(${smoke_testcase}_cpu PRIVATE
        tikicpulib::${product_type}
        ascendcl
    )

    target_compile_options(${smoke_testcase}_cpu PRIVATE
        -g
        -DREDUCE_LOG_SUM_EXP_KERNEL_RAW_TILING=1
    )

    set_target_properties(${smoke_testcase}_cpu PROPERTIES
        OUTPUT_NAME ${smoke_testcase}_cpu
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}
    )
    """
)

run_sh_path = generated_dir / "run.sh"
run_sh = run_sh_path.read_text(encoding="utf-8")
if 'VersionMap["ascend910B1"]="Ascend910B1"' not in run_sh:
    run_sh = run_sh.replace(
        'VersionMap["ascend910"]="Ascend910A"\n',
        'VersionMap["ascend910"]="Ascend910A"\nVersionMap["ascend910B1"]="Ascend910B1"\n',
    )
run_sh = run_sh.replace(
    'please specify ascend910 or ascend610 or ascend310p!',
    'please specify ascend910, ascend910B1, ascend610 or ascend310p!',
)
run_sh = run_sh.replace(
    '# 指定芯片版本: ascend910, ascend310p, ascend610',
    '# 指定芯片版本: ascend910, ascend910B1, ascend310p, ascend610',
)

(generated_dir / "main.cpp").write_text(main_cpp, encoding="utf-8")
(generated_dir / "CMakeLists.txt").write_text(cmake_lists, encoding="utf-8")
run_sh_path.write_text(run_sh, encoding="utf-8")
PY
}

run_case() {
    generate_case
    local generated_dir
    generated_dir="$(find "${OUT_ROOT}" -mindepth 2 -maxdepth 2 -type d -name ReduceLogSumExp | sort | tail -n 1)"
    if [ -z "${generated_dir}" ]; then
        echo "[ERROR] 未找到生成的 kernel UT 目录"
        exit 1
    fi
    if [ ! -f "${generated_dir}/run.sh" ]; then
        echo "[ERROR] 未找到 ${generated_dir}/run.sh"
        exit 1
    fi
    export ASCEND_HOME_DIR="${TOOLKIT_ROOT}"
    local kernel_soc
    kernel_soc="${KERNEL_SOC_VERSION:-${SOC_VERSION:-$(detect_kernel_ut_soc)}}"
    bash "${generated_dir}/run.sh" reduce_log_sum_exp "${kernel_soc}" AiCore npu
}

usage() {
    cat <<'EOF'
用法:
  bash tests/ut/op_kernel/generate_kernel_ut.sh generate
  bash tests/ut/op_kernel/generate_kernel_ut.sh run
EOF
}

prepare_env
cmd="${1:-generate}"
case "${cmd}" in
    generate)
        generate_case
        ;;
    run)
        run_case
        ;;
    *)
        usage
        exit 1
        ;;
esac
