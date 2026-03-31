#!/bin/bash
# 生成 N 个测试用例或使用指定文件列表
# 用法:
#   bash run_tests.sh N [--exec]           - 随机生成 N 个测试用例
#   bash run_tests.sh -f filelist.txt [--exec] - 使用指定的文件列表

# 获取脚本所在目录的上级目录（ops-math 根目录）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

OUTPUT_DIR="test_cases_10/generated"

# 解析参数
FILE_LIST=""
N=0
EXEC_MODE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        -f)
            FILE_LIST="$2"
            shift 2
            ;;
        --exec)
            EXEC_MODE="--exec"
            shift
            ;;
        *)
            if [[ $N -eq 0 ]] && [[ $1 =~ ^[0-9]+$ ]]; then
                N=$1
            else
                echo "未知参数: $1"
                echo "用法:"
                echo "  bash run_tests.sh N [--exec]           - 随机生成 N 个测试用例"
                echo "  bash run_tests.sh -f filelist.txt [--exec] - 使用指定的文件列表"
                exit 1
            fi
            shift
            ;;
    esac
done

# 如果指定了文件列表，直接使用 gen_ci_cmd.py 执行
if [ -n "$FILE_LIST" ]; then
    if [ ! -f "$FILE_LIST" ]; then
        echo "错误: 文件列表不存在: $FILE_LIST"
        exit 1
    fi

    # 转换为绝对路径
    if [[ "$FILE_LIST" != /* ]]; then
        FILE_LIST="$PWD/$FILE_LIST"
    fi

    echo "使用文件列表: $FILE_LIST"
    echo "文件内容:"
    cat "$FILE_LIST"
    echo ""

    mkdir -p "$OUTPUT_DIR"
    name="custom_$(date +%Y%m%d_%H%M%S)"
    txt_file="$OUTPUT_DIR/${name}.txt"
    cmd_file="$OUTPUT_DIR/${name}.cmd"
    log_file="$OUTPUT_DIR/${name}.log"

    # 复制文件列表到输出目录
    cp "$FILE_LIST" "$txt_file"

    # 生成命令（UT 模式、打包、安装、run_example 模式）
    > "$cmd_file"
    for exp_mode in "FALSE" "TRUE"; do
        echo "=== experimental=${exp_mode}, UT模式 ===" >> "$cmd_file"
        python3 scripts/ci/gen_ci_cmd.py -f "$txt_file" --experimental=${exp_mode} 2>&1 | grep 'bash build.sh' >> "$cmd_file" 2>/dev/null || echo "无命令" >> "$cmd_file"
        echo "" >> "$cmd_file"

        echo "=== experimental=${exp_mode}, 打包 ===" >> "$cmd_file"
        python3 scripts/ci/gen_ci_cmd.py -f "$txt_file" --experimental=${exp_mode} --pkg=TRUE 2>&1 | grep 'bash build.sh' >> "$cmd_file" 2>/dev/null || echo "无命令" >> "$cmd_file"
        echo "" >> "$cmd_file"

        echo "=== experimental=${exp_mode}, 安装 ===" >> "$cmd_file"
        if [ "$exp_mode" == "TRUE" ]; then
            echo "bash build_out/cann-ops-math-experimental_linux-aarch64.run --quiet" >> "$cmd_file"
            echo "export ASCEND_CUSTOM_OPP_PATH=\$ASCEND_HOME_PATH/opp/vendors/experimental_math" >> "$cmd_file"
        else
            echo "bash build_out/cann-ops-math-custom_linux-aarch64.run --quiet" >> "$cmd_file"
            echo "export ASCEND_CUSTOM_OPP_PATH=\$ASCEND_HOME_PATH/opp/vendors/custom_math" >> "$cmd_file"
        fi
        echo "" >> "$cmd_file"

        echo "=== experimental=${exp_mode}, run_example模式 ===" >> "$cmd_file"
        python3 scripts/ci/gen_ci_cmd.py -f "$txt_file" --experimental=${exp_mode} --run_example=TRUE 2>&1 | grep 'bash build.sh' >> "$cmd_file" 2>/dev/null || echo "无命令" >> "$cmd_file"
        echo "" >> "$cmd_file"
    done

    echo "已生成命令文件: $cmd_file"

    # 如果指定了 --exec 参数，执行命令
    if [ "$EXEC_MODE" != "--exec" ]; then
        echo "命令已生成，如需执行请使用: bash run_tests.sh -f $FILE_LIST --exec"
        exit 0
    fi

    # 执行命令
    echo "========================================"
    echo "开始执行测试命令..."
    echo "========================================"

    echo "测试用例: $name" > "$log_file"
    echo "文件: $txt_file" >> "$log_file"
    echo "开始时间: $(date)" >> "$log_file"
    echo "========================================" >> "$log_file"

    cmd_count=0
    cmd_success=0
    cmd_failed=0

    while IFS= read -r line; do
        line=$(echo "$line" | sed 's/^[[:space:]]*//')

        if [[ "$line" == "=== "* ]]; then
            echo "" >> "$log_file"
            echo "$line" >> "$log_file"
            echo "$line"
            continue
        fi

        if [ -z "$line" ] || [ "$line" == "无命令" ]; then
            continue
        fi

        should_execute=false

        if [[ "$line" == "bash build.sh"* ]]; then
            should_execute=true
        fi

        if [[ "$line" == "bash build_out/"*".run"* ]]; then
            should_execute=true
        fi

        if [[ "$line" == "export "* ]]; then
            should_execute=true
        fi

        if [ "$should_execute" = true ]; then
            cmd_count=$((cmd_count + 1))
            echo "[$cmd_count] $line" >> "$log_file"

            start_time=$(date +%s)
            eval "$line" >> "$log_file" 2>&1
            ret=$?
            end_time=$(date +%s)
            duration=$((end_time - start_time))

            echo "返回码: $ret, 耗时: ${duration}s" >> "$log_file"

            if [ $ret -eq 0 ]; then
                echo "  ✓ $line (${duration}s)"
                cmd_success=$((cmd_success + 1))
            else
                echo "  ✗ $line (返回码: $ret, ${duration}s)"
                cmd_failed=$((cmd_failed + 1))
            fi
        fi
    done < "$cmd_file"

    echo "" >> "$log_file"
    echo "结束时间: $(date)" >> "$log_file"
    echo "命令统计: $cmd_count 条, 成功 $cmd_success, 失败 $cmd_failed" >> "$log_file"

    echo ""
    echo "========================================"
    echo "执行完成"
    echo "========================================"
    echo "命令统计: $cmd_count 条, 成功 $cmd_success, 失败 $cmd_failed"
    exit 0
fi

# 如果没有指定文件列表且没有指定 N，默认生成 10 个
if [ $N -eq 0 ]; then
    N=10
fi

echo "生成 $N 个测试用例..."

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 获取所有算子目录
math_ops=$(ls -d math/*/ 2>/dev/null | xargs -n1 basename 2>/dev/null | head -100)
exp_ops=$(ls -d experimental/math/*/ 2>/dev/null | xargs -n1 basename 2>/dev/null | head -50)
conv_ops=$(ls -d conversion/*/ 2>/dev/null | xargs -n1 basename 2>/dev/null | head -30)
rand_ops=$(ls -d random/*/ 2>/dev/null | xargs -n1 basename 2>/dev/null | head -20)

all_ops="$math_ops $exp_ops $conv_ops $rand_ops"
op_count=$(echo "$all_ops" | wc -w)

if [ $op_count -lt 3 ]; then
    echo "错误: 算子数量不足"
    exit 1
fi

echo "可用算子数: $op_count"

# 获取算子文件函数
get_op_files() {
    local op=$1
    local count=$2
    local files=""

    # 搜索算子目录下的文件
    for dir in math experimental/math conversion random; do
        op_dir="$dir/$op"
        if [ -d "$op_dir" ]; then
            found=$(find "$op_dir" -name "*.cpp" -o -name "*.h" 2>/dev/null | shuf -n $count)
            if [ -n "$found" ]; then
                files="$files $found"
            fi
        fi
    done

    echo "$files"
}

# 从指定四个目录随机选择文件函数
get_random_dirs_files() {
    local count=$1
    local files=""

    # 从 math experimental/math conversion random 四个目录随机选择文件
    files=$(find math experimental/math conversion random -name "*.cpp" -o -name "*.h" 2>/dev/null | shuf -n $count)

    echo "$files"
}

# 从整个代码仓随机选择文件函数
get_random_repo_files() {
    local count=$1
    local files=""

    # 从整个代码仓随机选择文件（排除.git/build/third_party等目录）
    files=$(find . -type f \( -name "*.cpp" -o -name "*.h" \) \
        ! -path "./.git/*" \
        ! -path "./build/*" \
        ! -path "./build_out/*" \
        ! -path "./third_party/*" \
        ! -path "./test_cases_10/*" \
        2>/dev/null | sed 's|^\./||' | shuf -n $count)

    echo "$files"
}

# 生成测试用例和命令
for i in $(seq 1 $N); do
    name=$(printf "changed_%04d" $i)
    txt_file="$OUTPUT_DIR/${name}.txt"
    cmd_file="$OUTPUT_DIR/${name}.cmd"

    # 随机选择 1-3 个算子
    num_ops=$((RANDOM % 3 + 1))
    selected_ops=$(echo "$all_ops" | shuf -n $num_ops)

    # 收集文件
    all_selected_files=""

    # 随机选择文件来源方式
    # 0: 仅从算子目录选
    # 1: 仅从四个目录(experimental/math/conversion/random)选
    # 2: 仅从整个代码仓选
    # 3: 算子目录 + 四个目录
    # 4: 算子目录 + 整个代码仓
    # 5: 四个目录 + 整个代码仓
    # 6: 算子目录 + 四个目录 + 整个代码仓
    file_source=$((RANDOM % 7))

    case $file_source in
        0)
            source_desc="仅算子目录"
            # 仅从算子目录选
            for op in $selected_ops; do
                num_files=$((RANDOM % 10 + 1))
                op_files=$(get_op_files "$op" $num_files)
                if [ -n "$op_files" ]; then
                    all_selected_files="$all_selected_files $op_files"
                fi
            done
            ;;
        1)
            source_desc="仅四个目录(experimental/math/conversion/random)"
            # 仅从四个目录选
            num_dirs_files=$((RANDOM % 20 + 1))
            dirs_files=$(get_random_dirs_files $num_dirs_files)
            if [ -n "$dirs_files" ]; then
                all_selected_files="$all_selected_files $dirs_files"
            fi
            ;;
        2)
            source_desc="仅整个代码仓"
            # 仅从整个代码仓选
            num_repo_files=$((RANDOM % 20 + 1))
            repo_files=$(get_random_repo_files $num_repo_files)
            if [ -n "$repo_files" ]; then
                all_selected_files="$all_selected_files $repo_files"
            fi
            ;;
        3)
            source_desc="算子目录 + 四个目录"
            # 算子目录 + 四个目录
            for op in $selected_ops; do
                num_files=$((RANDOM % 5 + 1))
                op_files=$(get_op_files "$op" $num_files)
                if [ -n "$op_files" ]; then
                    all_selected_files="$all_selected_files $op_files"
                fi
            done
            num_dirs_files=$((RANDOM % 10 + 1))
            dirs_files=$(get_random_dirs_files $num_dirs_files)
            if [ -n "$dirs_files" ]; then
                all_selected_files="$all_selected_files $dirs_files"
            fi
            ;;
        4)
            source_desc="算子目录 + 整个代码仓"
            # 算子目录 + 整个代码仓
            for op in $selected_ops; do
                num_files=$((RANDOM % 5 + 1))
                op_files=$(get_op_files "$op" $num_files)
                if [ -n "$op_files" ]; then
                    all_selected_files="$all_selected_files $op_files"
                fi
            done
            num_repo_files=$((RANDOM % 10 + 1))
            repo_files=$(get_random_repo_files $num_repo_files)
            if [ -n "$repo_files" ]; then
                all_selected_files="$all_selected_files $repo_files"
            fi
            ;;
        5)
            source_desc="四个目录 + 整个代码仓"
            # 四个目录 + 整个代码仓
            num_dirs_files=$((RANDOM % 10 + 1))
            dirs_files=$(get_random_dirs_files $num_dirs_files)
            if [ -n "$dirs_files" ]; then
                all_selected_files="$all_selected_files $dirs_files"
            fi
            num_repo_files=$((RANDOM % 10 + 1))
            repo_files=$(get_random_repo_files $num_repo_files)
            if [ -n "$repo_files" ]; then
                all_selected_files="$all_selected_files $repo_files"
            fi
            ;;
        6)
            source_desc="算子目录 + 四个目录 + 整个代码仓"
            # 算子目录 + 四个目录 + 整个代码仓
            for op in $selected_ops; do
                num_files=$((RANDOM % 3 + 1))
                op_files=$(get_op_files "$op" $num_files)
                if [ -n "$op_files" ]; then
                    all_selected_files="$all_selected_files $op_files"
                fi
            done
            num_dirs_files=$((RANDOM % 7 + 1))
            dirs_files=$(get_random_dirs_files $num_dirs_files)
            if [ -n "$dirs_files" ]; then
                all_selected_files="$all_selected_files $dirs_files"
            fi
            num_repo_files=$((RANDOM % 7 + 1))
            repo_files=$(get_random_repo_files $num_repo_files)
            if [ -n "$repo_files" ]; then
                all_selected_files="$all_selected_files $repo_files"
            fi
            ;;
    esac

    # 写入测试用例文件
    file_count=$(echo "$all_selected_files" | wc -w)
    echo "# 测试用例 $i: $num_ops 个算子, $file_count 个文件, 来源: $source_desc" > "$txt_file"
    echo "$all_selected_files" | tr ' ' '\n' | grep -v '^$' >> "$txt_file"

    # 生成命令（UT 模式、打包、安装、run_example 模式）
    > "$cmd_file"
    for exp_mode in "FALSE" "TRUE"; do
        echo "=== experimental=${exp_mode}, UT模式 ===" >> "$cmd_file"
        python3 scripts/ci/gen_ci_cmd.py -f "$txt_file" --experimental=${exp_mode} 2>&1 | grep 'bash build.sh' >> "$cmd_file" 2>/dev/null || echo "无命令" >> "$cmd_file"
        echo "" >> "$cmd_file"

        echo "=== experimental=${exp_mode}, 打包 ===" >> "$cmd_file"
        python3 scripts/ci/gen_ci_cmd.py -f "$txt_file" --experimental=${exp_mode} --pkg=TRUE 2>&1 | grep 'bash build.sh' >> "$cmd_file" 2>/dev/null || echo "无命令" >> "$cmd_file"
        echo "" >> "$cmd_file"

        echo "=== experimental=${exp_mode}, 安装 ===" >> "$cmd_file"
        if [ "$exp_mode" == "TRUE" ]; then
            echo "bash build_out/cann-ops-math-experimental_linux-aarch64.run --quiet" >> "$cmd_file"
            echo "export ASCEND_CUSTOM_OPP_PATH=\$ASCEND_HOME_PATH/opp/vendors/experimental_math" >> "$cmd_file"
        else
            echo "bash build_out/cann-ops-math-custom_linux-aarch64.run --quiet" >> "$cmd_file"
            echo "export ASCEND_CUSTOM_OPP_PATH=\$ASCEND_HOME_PATH/opp/vendors/custom_math" >> "$cmd_file"
        fi
        echo "" >> "$cmd_file"

        echo "=== experimental=${exp_mode}, run_example模式 ===" >> "$cmd_file"
        python3 scripts/ci/gen_ci_cmd.py -f "$txt_file" --experimental=${exp_mode} --run_example=TRUE 2>&1 | grep 'bash build.sh' >> "$cmd_file" 2>/dev/null || echo "无命令" >> "$cmd_file"
        echo "" >> "$cmd_file"
    done

    echo "生成: $name ($num_ops 算子, $file_count 文件, 来源: $source_desc)"
done

echo ""
echo "已生成 $N 个测试用例到 $OUTPUT_DIR/"
ls -la "$OUTPUT_DIR"/*.txt | wc -l
echo ""

# 如果指定了 --exec 参数，执行命令
if [ "$EXEC_MODE" != "--exec" ]; then
    echo "命令已生成，如需执行请使用: bash run_tests.sh $N --exec"
    echo "或使用指定文件: bash run_tests.sh -f filelist.txt --exec"
    exit 0
fi

echo "========================================"
echo "开始执行测试命令..."
echo "========================================"

# 执行测试
total=0
success=0
failed=0

for txt_file in "$OUTPUT_DIR"/changed_*.txt; do
    if [ ! -f "$txt_file" ]; then
        continue
    fi

    name=$(basename "$txt_file" .txt)
    log_file="$OUTPUT_DIR/${name}.log"
    cmd_file="$OUTPUT_DIR/${name}.cmd"

    total=$((total + 1))

    # 读取测试用例说明
    desc=$(head -1 "$txt_file")

    echo "========================================"
    echo "[$total/$N] $name - $desc"
    echo "========================================"

    # 清空日志
    echo "测试用例: $name" > "$log_file"
    echo "文件: $txt_file" >> "$log_file"
    echo "开始时间: $(date)" >> "$log_file"
    echo "========================================" >> "$log_file"

    cmd_count=0
    cmd_success=0
    cmd_failed=0

    # 跟踪安装路径和环境变量
    install_path=""
    ascend_custom_opp_path=""

    # 跟踪各阶段状态
    pkg_success=false
    install_success=false

    # 解析 cmd 文件并执行
    current_section=""
    while IFS= read -r line; do
        # 去掉前导空格
        line=$(echo "$line" | sed 's/^[[:space:]]*//')

        # 检测章节标题
        if [[ "$line" == "=== "* ]]; then
            current_section="$line"
            echo "" >> "$log_file"
            echo "$line" >> "$log_file"
            echo "$line"

            # 重置状态（新的 experimental 模式开始）
            if [[ "$line" == *"experimental=FALSE"* ]] || [[ "$line" == *"experimental=TRUE"* ]]; then
                pkg_success=false
                install_success=false
            fi
            continue
        fi

        # 跳过空行
        if [ -z "$line" ] || [ "$line" == "无命令" ]; then
            continue
        fi

        # 执行不同类型的命令
        should_execute=false
        skip_reason=""

        # 1. UT 命令 - 始终执行
        if [[ "$line" == "bash build.sh -u"* ]] || [[ "$line" == "bash build.sh -j"*"-u"* ]]; then
            should_execute=true
        fi

        # 2. 打包命令
        if [[ "$line" == "bash build.sh --pkg"* ]]; then
            should_execute=true
        fi

        # 3. 安装命令 - 需要打包成功
        if [[ "$line" == "bash build_out/"*".run"* ]]; then
            if [ "$pkg_success" = true ]; then
                should_execute=true
            else
                skip_reason="打包失败，跳过安装"
            fi
        fi

        # 4. 环境变量设置命令 - 需要安装成功
        if [[ "$line" == "export "* ]]; then
            if [ "$install_success" = true ]; then
                should_execute=true
            else
                skip_reason="安装失败，跳过环境变量设置"
            fi
            # 提取 ASCEND_CUSTOM_OPP_PATH
            if [[ "$line" == *"ASCEND_CUSTOM_OPP_PATH="* ]]; then
                ascend_custom_opp_path=$(echo "$line" | grep -oP '(?<=ASCEND_CUSTOM_OPP_PATH=)[^:]+')
            fi
        fi

        # 5. run_example 命令 - 需要安装成功
        if [[ "$line" == "bash build.sh --run_example"* ]]; then
            if [ "$install_success" = true ]; then
                should_execute=true
            else
                skip_reason="安装失败，跳过 run_example"
            fi
        fi

        # 处理跳过情况
        if [ -n "$skip_reason" ]; then
            echo "  ⊘ $line ($skip_reason)"
            continue
        fi

        if [ "$should_execute" = true ]; then
            cmd_count=$((cmd_count + 1))
            echo "[$cmd_count] $line" >> "$log_file"

            start_time=$(date +%s)
            eval "$line" >> "$log_file" 2>&1
            ret=$?
            end_time=$(date +%s)
            duration=$((end_time - start_time))

            echo "返回码: $ret, 耗时: ${duration}s" >> "$log_file"

            if [ $ret -eq 0 ]; then
                echo "  ✓ $line (${duration}s)"
                cmd_success=$((cmd_success + 1))

                # 更新状态
                if [[ "$line" == "bash build.sh --pkg"* ]]; then
                    pkg_success=true
                fi
                if [[ "$line" == "bash build_out/"*".run"* ]]; then
                    install_success=true
                fi
            else
                echo "  ✗ $line (返回码: $ret, ${duration}s)"
                cmd_failed=$((cmd_failed + 1))
            fi
        fi
    done < "$cmd_file"

    echo "" >> "$log_file"
    echo "结束时间: $(date)" >> "$log_file"
    echo "命令统计: $cmd_count 条, 成功 $cmd_success, 失败 $cmd_failed" >> "$log_file"

    if [ $cmd_failed -eq 0 ]; then
        success=$((success + 1))
    else
        failed=$((failed + 1))
    fi

    echo ""
    echo "测试用例统计: 成功 $success, 失败 $failed"
    echo ""
done

echo "========================================"
echo "执行完成"
echo "========================================"
echo "总计: $total 个测试用例"
echo "成功: $success"
echo "失败: $failed"