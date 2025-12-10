#!/bin/bash
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
set -e

# 基础路径
export BASE_PATH=$(cd "$(dirname $0)/../.." && pwd)
BUILD_OUT_PATH="${BASE_PATH}/build_out"
BUILD_SH="build.sh"

# 默认配置
CHANGED_FILES=""      # 变更文件列表
OPERATORS=""          # 要构建的算子，从变更文件中解析
EXPERIMENTAL=false    # 是否EXPERIMENTAL，从变更文件中解析
ASCEND_PATH=$(dirname "$ASCEND_HOME_PATH") # Ascend安装路径
VENDOR_NAME="custom" 
COMPILED_OPS=""      
EXPERIMENTAL_OPS=""

# 解析变更文件，提取算子和实验版本信息
parse_changed_files() {
    if [[ -z "$CHANGED_FILES" ]]; then
    return
  fi

  if [[ "$CHANGED_FILES" != /* ]]; then
    CHANGED_FILES=$PWD/$CHANGED_FILES
  fi

  echo "changed files is "$CHANGED_FILES
  echo "changed lines:"
  cat $CHANGED_FILES

  eval `python3 scripts/ci/parse_changed_ops.py $CHANGED_FILES`
  echo "related ops "$COMPILED_OPS
  echo "related experimental ops "$EXPERIMENTAL_OPS

  if [[ -z "$COMPILED_OPS" && -z "$EXPERIMENTAL_OPS" ]]; then
    echo "no operator matched! no need to run!"
    echo "---------------- CANN build finished ----------------"
    return
  else
    OPERATORS="${COMPILED_OPS:+$COMPILED_OPS;}${EXPERIMENTAL_OPS}"
    echo "EXAMPLE_NAME ops "$OPERATORS
  fi
}

# 显示使用帮助
show_usage() {
    echo "自动化构建、安装和测试脚本（支持PR变更文件解析）"
    echo "选项:"
    echo "  -f           指定PR变更文件（必需）"
    echo ""
    echo "示例:"
    echo "  $0 -f pr_changed_files.txt"
}

# 解析命令行参数
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -f)
              CHANGED_FILES="$2"
              shift 2
              ;;
        esac
    done

    # 验证必要参数
    if [[ -z "$CHANGED_FILES" && -z "$OPERATORS" ]]; then
        show_usage
        exit 1
    fi
}

# 第一步：构建基础包（--jit模式）
build_base_package() {
    local EXPERIMENTAL="$1"
    local build_cmd="bash $BUILD_SH --pkg --jit"
    
    if [[ "$EXPERIMENTAL" == true ]]; then
        build_cmd="$build_cmd --experimental"
    fi
    
    eval $build_cmd
}

# 第二步：构建指定算子包
build_operator_package() {   
    local OPERATORS="$1"
    local EXPERIMENTAL="$2"
    local build_cmd="bash $BUILD_SH --pkg"
    
    # vendor_name
    if [[ -n "$VENDOR_NAME" ]]; then
        build_cmd="$build_cmd --vendor_name=$VENDOR_NAME"
    fi
    
    # 其他参数
    build_cmd="$build_cmd --ops=$OPERATORS"
    
    if [[ "$EXPERIMENTAL" == true ]]; then
        build_cmd="$build_cmd --experimental"
    fi
    
    echo "执行命令: $build_cmd"
    eval $build_cmd
}

# 第三步：查找并安装.run包
find_and_install_package() {
    
    # 查找最新的.run文件
    local run_file=$(find "$BUILD_OUT_PATH" -name "*.run" -type f | sort -r | head -1)
    
    if [[ -z "$run_file" ]]; then
        ls -la "$BUILD_OUT_PATH" || true
        exit 1
    fi
    
    # 检查安装路径是否存在
    if [[ ! -d "$ASCEND_PATH" ]]; then
        sudo mkdir -p "$ASCEND_PATH" || {
            exit 1
        }
    fi
    
    # 检查文件权限
    if [[ ! -x "$run_file" ]]; then
        chmod +x "$run_file"
    fi
    
    if sudo bash "$run_file" --install-path="$ASCEND_PATH"; then
        echo "安装包安装成功"
    else
        echo "安装包安装失败"
        exit 1
    fi


}

run_eager_example() {
    # 解析参数
    local OPERATORS="$1"
    local EXPERIMENTAL="$2"
    
    # 验证参数
    if [[ -z "$OPERATORS" ]]; then
        echo "错误：OPERATORS 参数不能为空"
        return 1
    fi
    
    # 为每个算子运行eager示例
    OPERATORS="${OPERATORS//;/,}"
    IFS=',' read -ra op_array <<< "$OPERATORS"
    local failed_ops=()
    
    for op in "${op_array[@]}"; do
        echo "正在运行算子 '$op' 的eager示例..."
        
        local run_cmd="bash $BUILD_SH --run_example $op eager cust"
        
        if [[ "$EXPERIMENTAL" == true ]]; then
            run_cmd="$run_cmd --experimental"
        fi
        
        if [[ -n "$VENDOR_NAME" ]]; then
            run_cmd="$run_cmd --vendor_name=$VENDOR_NAME"
        fi
        
        if eval $run_cmd; then
            echo "算子 '$op' 的eager示例运行成功"
        else
            echo "算子 '$op' 的eager示例运行失败"
            failed_ops+=("$op(eager)")
        fi
    done
    
    if [[ ${#failed_ops[@]} -eq 0 ]]; then
        echo "所有算子eager示例运行成功"
        return 0
    else
        echo "部分算子eager示例运行失败: ${failed_ops[*]}"
        return 1
    fi
}


# 第五步：运行graph模式示例
run_graph_example() {
    # 解析参数
    local OPERATORS="$1"
    local EXPERIMENTAL="$2"

    # 为每个算子运行graph示例
    IFS=',' read -ra op_array <<< "$OPERATORS"
    local failed_ops=()
    
    for op in "${op_array[@]}"; do
        echo "为算子 '$op' 运行graph示例..."
        
        local run_cmd="bash $BUILD_SH --run_example $op graph"
        
        if [[ "$EXPERIMENTAL" == true ]]; then
            run_cmd="$run_cmd --experimental"
        fi
        
        if eval $run_cmd; then
            echo "算子 '$op' 的graph示例运行成功"
        else
            echo "算子 '$op' 的graph示例运行失败"
            failed_ops+=("$op(graph)")
        fi
    done
    
    if [[ ${#failed_ops[@]} -eq 0 ]]; then
        echo "所有算子graph示例运行成功"
    else
        echo "部分算子graph示例运行失败: ${failed_ops[*]}"
    fi
}


compile_ops_exec() {
  build_base_package false
  build_operator_package "$COMPILED_OPS" false
  find_and_install_package
  run_eager_example "$COMPILED_OPS" false
  run_graph_example "$COMPILED_OPS" false
}

experimental_ops_exec() {
  build_base_package true
  build_operator_package "$COMPILED_OPS" true
  find_and_install_package
  run_eager_example "$EXPERIMENTAL_OPS" true
  run_graph_example "$EXPERIMENTAL_OPS" true
}


# 主函数
main() {
    # 如果指定了变更文件，先解析
    if [[ -n "$CHANGED_FILES" ]]; then
        if ! parse_changed_files "$CHANGED_FILES"; then
            if [[ -z "$OPERATORS" ]]; then
                echo "无法从变更文件中解析出算子，且未手动指定算子"
                exit 1
            else
                echo "使用手动指定的算子: $OPERATORS"
            fi
        fi
    fi
    
    # 检查build.sh是否存在
    if [[ ! -f "$BUILD_SH" ]]; then
        echo "找不到 build.sh: $BUILD_SH"
        exit 1
    fi
    
    # 检查BUILD_OUT_PATH是否存在
    if [[ ! -d "$BUILD_OUT_PATH" ]]; then
        echo "创建构建输出目录: $BUILD_OUT_PATH"
        mkdir -p "$BUILD_OUT_PATH"
    fi
    
    # 执行所有步骤
    if [[ -n "$COMPILED_OPS" ]]; then
        compile_ops_exec
    fi
    
    if [[ -n "$EXPERIMENTAL_OPS" ]]; then
        experimental_ops_exec
    fi
}

# 检查是否传入参数
if [[ $# -eq 0 ]]; then
    show_usage
    exit 0
fi

# 执行脚本
parse_args "$@"
main