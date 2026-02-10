#!/usr/bin/env bash
set -euo pipefail

# =========================
# 敏感词配置区
# key   : 敏感字符串
# value : 命中后的说明
# =========================
declare -A FORBIDDEN_STRINGS=(
  ["SocVersion::ASCEND950"]="SocVersion需要使用NpuArch替换，整改指导：https://gitcode.com/cann/ops-math/wiki"
  ["910_95"]="请使用字符串950替代"
)

FOUND=0
FILES=$(git show --name-only --pretty=format: HEAD)

for file in $FILES; do
    if [[ "$file" == *"/tests/"* ]];then
        echo "Skipping test files: $file"
        continue
    fi
    # =========================
    # 提取 HEAD 中新增的真实代码行
    # =========================
    ADDED_LINES=$(git show HEAD --pretty=format: \
    | grep '^+' \
    | grep -v -E '^\+\+\+|^\@\@' || true)

    if [[ -z "$ADDED_LINES" ]]; then
        echo "OK: No added code lines to check."
        exit 0
    fi

    # =========================
    # 全量检查并汇总结果
    # =========================
    FOUND=0

    echo "Checking forbidden strings in added code lines of HEAD..."
    echo

    for keyword in "${!FORBIDDEN_STRINGS[@]}"; do
        MATCHES=$(echo "$ADDED_LINES" | grep -F "$keyword" || true)
        if [[ -n "$MATCHES" ]]; then
            FOUND=1
            echo "----------------------------------------"
            echo "Forbidden string detected!"
            echo "Keyword : $keyword"
            echo "Reason  : ${FORBIDDEN_STRINGS[$keyword]}"
            echo
            echo "Matched lines:"
            echo "$MATCHES"
            echo
        fi
    done
done

if [[ "$FOUND" -ne 0 ]]; then
    echo "========================================"
    echo "ERROR: One or more forbidden strings were found."
    exit 1
fi

echo "OK: No forbidden strings found in added code lines of HEAD."
exit 0