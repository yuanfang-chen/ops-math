#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# 配置环境变量
if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    if [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
        _ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
    else
        _ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi
source $_ASCEND_INSTALL_PATH/bin/setenv.bash
export DDK_PATH=$_ASCEND_INSTALL_PATH
export NPU_HOST_LIB=$_ASCEND_INSTALL_PATH/lib64

# 清理历史文件
rm -rf $HOME/ascend/log/*
rm -rf ./input/*.bin
rm -rf ./output/*.bin
rm -rf build

# 生成50组测试数据
python3 gen_data.py
if [ $? -ne 0 ]; then
    echo "ERROR: generate input data failed!"
    exit 1
fi
echo "INFO: generate input data success!"

# 编译程序
mkdir -p build
cmake -B build
cmake --build build -j
if [ $? -ne 0 ]; then
    echo "ERROR: compile failed!"
    exit 1
fi

# 运行测试程序（处理50组数据）
cd build
msprof op --output=./prof \
          --application="./execute_erf_custom_op" \
          --launch-count=50
if [ $? -ne 0 ]; then
    echo "ERROR: execute test failed!"
    cd ..
    exit 1
fi
cd ..


# 验证50组结果（修复版本）
pass_count=0
fail_count=0

# 定义每个测试用例的数据类型（与gen_data.py对应）
declare -A case_dtype=(
    [1]="fp32" [2]="fp16" [3]="fp32" [4]="fp16" [5]="fp32"
    [6]="fp32" [7]="fp16" [8]="fp32" [9]="fp16" [10]="fp32"
    [11]="fp32" [12]="fp16" [13]="fp32" [14]="fp16" [15]="fp32"
    [16]="fp32" [17]="fp16" [18]="fp32" [19]="fp16" [20]="fp32"
    [21]="fp32" [22]="fp16" [23]="fp32" [24]="fp16" [25]="fp32"
    [26]="fp32" [27]="fp16" [28]="fp32" [29]="fp16" [30]="fp32"
    [31]="fp32" [32]="fp16" [33]="fp32" [34]="fp16" [35]="fp32"
    [36]="fp32" [37]="fp16" [38]="fp32" [39]="fp16" [40]="fp32"
    [41]="fp32" [42]="fp16" [43]="fp32" [44]="fp16" [45]="fp32"
    [46]="fp32" [47]="fp16" [48]="fp32" [49]="fp16" [50]="fp32"
)

for id in {1..50}; do
    real_result="./output/output_out_${id}.bin"
    golden_result="./output/output_golden_out_${id}.bin"
    dtype=${case_dtype[$id]}  # 获取当前用例的数据类型
    
    if [ ! -f "$real_result" ] || [ ! -f "$golden_result" ]; then
        echo "ERROR: test case $id missing files!"
        ((fail_count++))
        continue
    fi
    
    # 传递--dtype参数调用验证脚本
    ret=$(python3 verify_result.py $real_result $golden_result --dtype $dtype)
    echo "Test case $id: $ret"
    if [[ "$ret" == *"test pass"* ]]; then
        ((pass_count++))
    else
        ((fail_count++))
    fi
done

# 打印汇总结果
echo "#####################################"
echo "Total test cases: 50"
echo "Passed: $pass_count"
echo "Failed: $fail_count"
echo "#####################################"

# 清理测试过程产生的文件
rm -rf ./input/*.bin
rm -rf ./output/*.bin

if [ $fail_count -eq 0 ]; then
    echo "All test cases passed!"
    exit 0
else
    echo "Some test cases failed!"
    exit 1
fi
    