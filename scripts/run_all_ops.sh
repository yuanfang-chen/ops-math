#!/bin/bash

# 自动执行所有算子的 examples/run.sh 脚本
# 用法: bash scripts/run_all_ops.sh [--dry-run] [--parallel|-j N]
#   --dry-run: 只显示将要执行的命令，不实际执行
#   --parallel|-j N: 并行执行，N 为并发数（默认为 8）

# 算子类型目录列表
OP_TYPES=("conversion" "math" "random")

# 项目根目录
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 是否只显示不执行
DRY_RUN=false

# 是否并行执行
PARALLEL=false
PARALLEL_JOBS=8

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --parallel|-j)
            PARALLEL=true
            if [[ "$2" =~ ^[0-9]+$ ]] && [ "$2" -gt 0 ]; then
                PARALLEL_JOBS=$2
                shift
            fi
            shift
            ;;
        *)
            shift
            ;;
    esac
done

if [ "$DRY_RUN" == "true" ]; then
    echo "========================================="
    echo "DRY RUN 模式：只显示将要执行的命令"
    echo "========================================="
    echo ""
fi

if [ "$PARALLEL" == "true" ]; then
    echo "========================================="
    echo "并行执行模式：并发数 ${PARALLEL_JOBS}"
    echo "========================================="
    echo ""
fi

# 统计信息
total_found=0
total_success=0
total_failed=0
total_skipped=0

# 结果记录数组
declare -a results

# 并行控制
declare -a pids=()
running_jobs=0

# 临时结果文件
RESULTS_FILE=$(mktemp)

echo "开始执行所有算子的 run.sh 脚本..."
echo "项目根目录: ${REPO_ROOT}"
echo ""

for op_type in "${OP_TYPES[@]}"; do
    op_type_dir="${REPO_ROOT}/${op_type}"
    
    if [ ! -d "${op_type_dir}" ]; then
        echo "警告: 目录 ${op_type_dir} 不存在，跳过"
        continue
    fi
    
    echo "处理 ${op_type} 类型算子..."
    
    # 遍历该类型下的所有算子目录
    for op_dir in "${op_type_dir}"/*/; do
        if [ ! -d "${op_dir}" ]; then
            continue
        fi
        
        op_name=$(basename "${op_dir}")
        examples_dir="${op_dir}examples"
        run_sh_path="${examples_dir}/run.sh"
        run_log_path="${examples_dir}/run.log"
        
        # 检查 run.sh 是否存在
        if [ ! -f "${run_sh_path}" ]; then
            continue
        fi
        
        ((total_found++))
        
        echo "  - 执行 ${op_type}/${op_name}/run.sh"
        
        if [ "$DRY_RUN" == "true" ]; then
            echo "    [DRY RUN] cd ${examples_dir} && bash run.sh > run.log 2>&1"
            continue
        fi
        
        # 并行控制
        if [ "$PARALLEL" == "true" ]; then
            # 等待，直到运行的进程数小于并发数
            while [ ${running_jobs} -ge ${PARALLEL_JOBS} ]; do
                wait -n 2>/dev/null || true
                ((running_jobs--))
            done
            
            # 后台执行
            (
                cd "${examples_dir}" || {
                    echo "${op_type}/${op_name}: FAILED (无法进入目录)" >> "${RESULTS_FILE}"
                    exit 1
                }
                
                bash run.sh > run.log 2>&1
                exit_code=$?
                
                if [ ${exit_code} -eq 0 ]; then
                    echo "${op_type}/${op_name}: SUCCESS" >> "${RESULTS_FILE}"
                else
                    echo "${op_type}/${op_name}: FAILED (退出码: ${exit_code})" >> "${RESULTS_FILE}"
                fi
            ) &
            
            pids+=($!)
            ((running_jobs++))
        else
            # 串行执行
            cd "${examples_dir}" || {
                echo "    错误: 无法进入目录 ${examples_dir}"
                results+=("${op_type}/${op_name}: FAILED (无法进入目录)")
                ((total_failed++))
                continue
            }
            
            bash run.sh > run.log 2>&1
            exit_code=$?
            
            cd "${REPO_ROOT}" || {
                echo "    错误: 无法返回根目录"
                results+=("${op_type}/${op_name}: FAILED (无法返回根目录)")
                ((total_failed++))
                continue
            }
            
            if [ ${exit_code} -eq 0 ]; then
                results+=("${op_type}/${op_name}: SUCCESS")
                ((total_success++))
                echo "    状态: SUCCESS"
            else
                results+=("${op_type}/${op_name}: FAILED (退出码: ${exit_code})")
                ((total_failed++))
                echo "    状态: FAILED (退出码: ${exit_code})"
            fi
        fi
    done
    
    echo ""
done

# 等待所有后台任务完成
if [ "$PARALLEL" == "true" ] && [ ${#pids[@]} -gt 0 ]; then
    echo "等待所有后台任务完成..."
    for pid in "${pids[@]}"; do
        wait ${pid} 2>/dev/null || true
    done
    echo ""
fi

# 读取结果文件
if [ -f "${RESULTS_FILE}" ]; then
    while IFS= read -r line; do
        results+=("$line")
    done < "${RESULTS_FILE}"
    rm -f "${RESULTS_FILE}"
fi

# 统计结果
for result in "${results[@]}"; do
    if echo "$result" | grep -q "SUCCESS"; then
        ((total_success++))
    else
        ((total_failed++))
    fi
done

echo "========================================="
echo "执行完成!"
echo "========================================="
echo ""
echo "统计信息:"
echo "  找到 run.sh: ${total_found}"
echo "  成功: ${total_success}"
echo "  失败: ${total_failed}"
echo "  跳过: ${total_skipped}"
echo ""

if [ "$DRY_RUN" == "false" ] && [ ${#results[@]} -gt 0 ]; then
    echo "详细结果:"
    for result in "${results[@]}"; do
        echo "  ${result}"
    done
    echo ""
    
    # 输出失败的算子列表
    if [ ${total_failed} -gt 0 ]; then
        echo "========================================="
        echo "失败的算子列表:"
        echo "========================================="
        for result in "${results[@]}"; do
            if ! echo "$result" | grep -q "SUCCESS"; then
                echo "  ${result}"
            fi
        done
        echo ""
    fi
fi
