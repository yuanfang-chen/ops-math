#!/bin/bash

set -euo pipefail

CURRENT_DIR=$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)

PROJECT_DIR="${CURRENT_DIR}/build_backend/Project_v2"
BUILD_OUT_DIR="${PROJECT_DIR}/build_out"
OP_API_LIB_DIR="${BUILD_OUT_DIR}/op_api/lib"
TEST_DIR="${CURRENT_DIR}/tests/local"
UT_DIR="${CURRENT_DIR}/tests/ut"
SCRIPT_PATH="${TEST_DIR}/test_op.py"
MSPROF_TIMEOUT="${MSPROF_TIMEOUT:-180}"
ALLOW_TEMPLATE_FAILURE="${ALLOW_TEMPLATE_FAILURE:-0}"
TEST_LOG_DIR="${TEST_DIR}/logs"
CORRECTNESS_LOG="${TEST_LOG_DIR}/correctness.log"
GRAPH_LOG="${TEST_LOG_DIR}/graph.log"
UT_LOG="${TEST_LOG_DIR}/ut.log"
PROFILE_COMPARE_LOG="${TEST_LOG_DIR}/profile_compare.log"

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

if [ ! -f "${OP_API_LIB_DIR}/libcust_opapi.so" ]; then
    echo "[INFO] 未发现已编译产物，先执行 BuildInstall.sh"
    timeout 1800 bash "${CURRENT_DIR}/BuildInstall.sh"
fi

export ASCEND_CUSTOM_OPP_PATH="${BUILD_OUT_DIR}:${ASCEND_CUSTOM_OPP_PATH:-}"
export LD_LIBRARY_PATH="${OP_API_LIB_DIR}:${LD_LIBRARY_PATH:-}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export EAGER_CALL_MODES="${EAGER_CALL_MODES:-pybind,torch_ops}"
export DYNAMIC_CALL_MODES="${DYNAMIC_CALL_MODES:-pybind}"
export DYNAMIC_CASES="${DYNAMIC_CASES:-24}"
mkdir -p "${TEST_LOG_DIR}"

cd "${TEST_DIR}"

echo "[INFO] 构建并安装测试扩展 wheel"
rm -rf build dist *.egg-info
python3 setup.py build bdist_wheel
pip3 install dist/custom_ops*.whl --force-reinstall --no-deps

echo "[INFO] 开始正确性回归"
set +e
python3 "${SCRIPT_PATH}" all 2>&1 | tee "${CORRECTNESS_LOG}"
ret=${PIPESTATUS[0]}
set -e
if [ ${ret} -ne 0 ]; then
    echo "[ERROR] 正确性回归失败，详见 ${CORRECTNESS_LOG}"
    exit ${ret}
fi

echo "[INFO] 开始图模式回归"
python3 "${TEST_DIR}/test_graph.py" all 2>&1 | tee "${GRAPH_LOG}"

echo "[INFO] 开始 UT 回归"
python3 -m unittest discover -s "${UT_DIR}" -p 'test_*.py' -v 2>&1 | tee "${UT_LOG}"

echo "[INFO] 开始 custom vs builtin 图模式性能对比"
profile_compare_selector="${PROFILE_CASES:-profile}"
python3 "${TEST_DIR}/profile_suite.py" "${profile_compare_selector}" 2>&1 | tee "${PROFILE_COMPARE_LOG}"

profile_cases="${MSPROF_CASES:-1 3 4 10 12 13 16 19 20 21 23 24}"
for cid in ${profile_cases}; do
    echo "[INFO] Start profiling case${cid}..."
    rm -rf PROF_[0-9]*
    timeout "${MSPROF_TIMEOUT}" msprof --application="python3 ${SCRIPT_PATH} ${cid}"
    ret=$?
    if [ ${ret} -eq 124 ]; then
        echo "[ERROR] msprof 执行超时"
        exit 1
    elif [ ${ret} -ne 0 ]; then
        echo "[ERROR] msprof 执行失败，退出码=${ret}"
        exit ${ret}
    fi

    latest_prof=$(ls -dt PROF_[0-9]* 2>/dev/null | head -n 1 || true)
    if [ -z "${latest_prof}" ]; then
        echo "[ERROR] 未找到 PROF 目录"
        exit 1
    fi

    renamed_prof="PROF_case${cid}_${latest_prof#PROF_}"
    mv "${latest_prof}" "${renamed_prof}"

    summary_file=$(ls "${renamed_prof}"/mindstudio_profiler_output/op_summary*.csv 2>/dev/null | head -n 1 || true)
    if [ -z "${summary_file}" ]; then
        echo "[ERROR] 未找到 op_summary*.csv"
        exit 1
    fi

    python3 - <<PY
import csv
import statistics
from pathlib import Path

summary_path = Path("${summary_file}")
durations = []
with summary_path.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        name = (row.get("Op Name") or "").strip()
        if not (name.startswith("ReduceStdWithMeanCustom") or name.startswith("ReduceStdWithMean")):
            continue
        value = (row.get("Task Duration(us)") or "").strip()
        if not value:
            continue
        try:
            durations.append(float(value))
        except ValueError:
            continue

if not durations:
    raise SystemExit("profiling 中未找到 ReduceStdWithMeanCustom 耗时记录")

durations.sort()
avg = sum(durations) / len(durations)
median = statistics.median(durations)
print(
    f"case${cid} ReduceStdWithMeanCustom 耗时统计: 次数={len(durations)}, "
    f"最小={durations[0]:.3f}us, 最大={durations[-1]:.3f}us, "
    f"平均={avg:.3f}us, 中位数={median:.3f}us"
)
PY
done

echo "[INFO] runtests 成功"
