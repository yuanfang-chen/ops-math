#!/bin/bash

# 自动为所有算子的 examples 目录创建 run.sh 脚本
# 用法: bash scripts/create_run_sh_for_all_ops.sh

# 算子类型目录列表
OP_TYPES=("conversion" "math" "random")

# 项目根目录
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 统计信息
total_created=0
total_skipped=0

echo "开始为所有算子创建 run.sh 脚本..."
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
        
        # 检查 examples 目录是否存在
        if [ ! -d "${examples_dir}" ]; then
            echo "  跳过 ${op_name}: 未找到 examples 目录"
            ((total_skipped++))
            continue
        fi
        
        # 查找 test_aclnn_*.cpp 文件
        test_cpp=$(find "${examples_dir}" -maxdepth 1 -name "test_aclnn_*.cpp" | head -1)
        
        if [ -z "${test_cpp}" ]; then
            echo "  跳过 ${op_name}: 未找到 test_aclnn_*.cpp 文件"
            ((total_skipped++))
            continue
        fi
        
        # 获取可执行文件名（去掉 .cpp 后缀）
        test_file=$(basename "${test_cpp}")
        executable_name="${test_file%.cpp}"
        
        # run.sh 输出路径
        run_sh_path="${examples_dir}/run.sh"
        
        # 生成 run.sh 内容
        cat > "${run_sh_path}" << 'EOF'
# 静态库文件路径
static_lib_path=""

# 环境变量生效
if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
fi

source ${_ASCEND_INSTALL_PATH}/bin/setenv.bash

# 编译可执行文件
g++ EXECUTABLE_FILE \
-I ${static_lib_path}/include \
-L ${static_lib_path}/lib64 \
-I ${_ASCEND_INSTALL_PATH}/include \
-I ${_ASCEND_INSTALL_PATH}/include/aclnnop \
-L ${_ASCEND_INSTALL_PATH}/lib64 \
-Wl,--allow-multiple-definition \
-Wl,--start-group -lcann_math_static -lcann_legacy_static -Wl,--end-group -lgraph -lgraph_base \
-lpthread -lmmpa -lmetadef -lascendalog -lregister -lopp_registry -lops_base -lascendcl -ltiling_api -lplatform \
-ldl -lc_sec -lnnopbase -lruntime -lerror_manager -lunified_dlog \
-o EXECUTABLE_FILE

# 执行程序
./EXECUTABLE_FILE
EOF
        
        # 替换可执行文件名
        sed -i "s/EXECUTABLE_FILE/${executable_name}/g" "${run_sh_path}"
        
        # 设置可执行权限
        chmod +x "${run_sh_path}"
        
        echo "  ✓ 创建 ${op_type}/${op_name}/run.sh (可执行文件: ${executable_name})"
        ((total_created++))
    done
    
    echo ""
done

echo "========================================="
echo "完成!"
echo "总计创建: ${total_created} 个 run.sh"
echo "总计跳过: ${total_skipped} 个算子"
echo ""
echo "使用说明:"
echo "1. 设置 static_lib_path 环境变量或编辑 run.sh 中的 static_lib_path"
echo "2. 进入算子的 examples 目录执行: bash run.sh"
