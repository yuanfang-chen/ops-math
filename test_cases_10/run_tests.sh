#!/bin/bash
# 生成 N 个测试用例
# 用法: bash run_tests.sh N [--exec]

# 获取脚本所在目录的上级目录（ops-math 根目录）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

N=${1:-10}
EXEC_MODE=${2:-""}

OUTPUT_DIR="test_cases_10/generated"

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

    for op in $selected_ops; do
        # 每个算子随机选择 1-10 个文件
        num_files=$((RANDOM % 10 + 1))
        op_files=$(get_op_files "$op" $num_files)

        if [ -n "$op_files" ]; then
            all_selected_files="$all_selected_files $op_files"
        fi
    done

    # 写入测试用例文件
    file_count=$(echo "$all_selected_files" | wc -w)
    echo "# 测试用例 $i: $num_ops 个算子, $file_count 个文件" > "$txt_file"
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
        install_dir="/tmp/test_install_${name}_${exp_mode}"
        if [ "$exp_mode" == "TRUE" ]; then
            echo "bash build_out/cann-ops-math-experimental_linux-aarch64.run --quiet --install-path=${install_dir}" >> "$cmd_file"
            echo "export ASCEND_CUSTOM_OPP_PATH=${install_dir}/vendors/experimental_math" >> "$cmd_file"
        else
            echo "bash build_out/cann-ops-math-custom_linux-aarch64.run --quiet --install-path=${install_dir}" >> "$cmd_file"
            echo "export ASCEND_CUSTOM_OPP_PATH=${install_dir}/vendors/custom_math" >> "$cmd_file"
        fi
        echo "" >> "$cmd_file"

        echo "=== experimental=${exp_mode}, run_example模式 ===" >> "$cmd_file"
        python3 scripts/ci/gen_ci_cmd.py -f "$txt_file" --experimental=${exp_mode} --run_example=TRUE 2>&1 | grep 'bash build.sh' >> "$cmd_file" 2>/dev/null || echo "无命令" >> "$cmd_file"
        echo "" >> "$cmd_file"
    done

    echo "生成: $name ($num_ops 算子, $file_count 文件)"
done

echo ""
echo "已生成 $N 个测试用例到 $OUTPUT_DIR/"
ls -la "$OUTPUT_DIR"/*.txt | wc -l
echo ""

# 如果指定了 --exec 参数，执行命令
if [ "$EXEC_MODE" != "--exec" ]; then
    echo "命令已生成，如需执行请使用: bash run_tests.sh $N --exec"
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
            continue
        fi

        # 跳过空行
        if [ -z "$line" ] || [ "$line" == "无命令" ]; then
            continue
        fi

        # 执行不同类型的命令
        should_execute=false

        # 1. bash build.sh 命令
        if [[ "$line" == "bash build.sh"* ]]; then
            should_execute=true
        fi

        # 2. 安装命令 (bash build_out/*.run)
        if [[ "$line" == "bash build_out/"*".run"* ]]; then
            should_execute=true
            # 提取安装路径（如果命令中有 --install-path）
            if [[ "$line" == *"--install-path="* ]]; then
                install_path=$(echo "$line" | grep -oP '(?<=--install-path=)[^ ]+')
            else
                # 默认安装路径
                install_path="/tmp/test_install_$(date +%s)"
                line="${line} --install-path=${install_path}"
            fi
        fi

        # 3. 环境变量设置命令
        if [[ "$line" == "export "* ]]; then
            should_execute=true
            # 提取 ASCEND_CUSTOM_OPP_PATH
            if [[ "$line" == *"ASCEND_CUSTOM_OPP_PATH="* ]]; then
                ascend_custom_opp_path=$(echo "$line" | grep -oP '(?<=ASCEND_CUSTOM_OPP_PATH=)[^:]+')
            fi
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