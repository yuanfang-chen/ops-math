#!/bin/bash
# AscendC算子
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/custom_math/op_api/lib/:${LD_LIBRARY_PATH}

# ACLNN算子
# export LD_LIBRARY_PATH=$LD_LIBRARY_PATH

if [ $# -eq 0 ]; then
    echo "用法: $0 -n 测试点编号： 用新数据测试"
    echo "用法: $0 测试点编号： 用最后一次数据跑一次"
    echo "用法: $0 -d 测试点编号：看最后一次结果"
    echo "用法: $0 msdebug 测试点编号：调试"
    echo "用法: $0 build"
    echo "用法: $0 build debug"
    exit 1
fi

# 判断第一个参数是否为 -n
if [ "$1" = "-n" ]; then
    # 确保提供了测试点编号
    if [ $# -lt 2 ]; then
        echo "错误: -n 选项后缺少测试点编号"
        exit 1
    fi
    # 执行 program1 -n 测试点编号
    TESTCASE=$((10#$2))
    NEWTEST="y"
elif [ "$1" = "-d" ]; then
    # 确保提供了测试点编号
    if [ $# -lt 2 ]; then
        echo "错误: -d 选项后缺少测试点编号"
        exit 1
    fi
    # 执行 program1 -n 测试点编号
    TESTCASE=$((10#$2))
    VARIABLE=$3
    NEWTEST="d"
elif [ "$1" = "debug" ] || [ "$1" = "msdebug"  ]; then
    # 确保提供了测试点编号
    if [ $# -lt 2 ]; then
        echo "错误: -d 选项后缺少测试点编号"
        exit 1
    fi
    # 执行 program1 -n 测试点编号
    TESTCASE=$((10#$2))
    VARIABLE=$3
    NEWTEST="msdebug"
elif [ "$1" = "build" ]; then
    if [[ "$#" -lt 2  ]]; then
        . /etc/profile \
        && \
        bash build.sh \
            --pkg \
            --soc=ascend910b \
            --vendor_name=custom \
            --ops=reduce_mean_with_count --experimental \
        && \
        chmod +x build_out/cann-ops-math-custom_linux-aarch64.run \
        && \
        ./build_out/cann-ops-math-custom_linux-aarch64.run
    elif [[ "$2" = "debug" ]]; then
        . /etc/profile \
        && \
        bash build.sh \
            --pkg \
            --soc=ascend910b \
            --vendor_name=custom \
            --ops=reduce_mean_with_count --experimental \
            --bisheng_flags=ccec_O0,ccec_g \
        && \
        chmod +x build_out/cann-ops-math-custom_linux-aarch64.run \
        && \
        ./build_out/cann-ops-math-custom_linux-aarch64.run
    elif [[ "$2" = "mssanitizer" || "$2" = "sanitizer" ]]; then
        . /etc/profile \
        && \
        bash build.sh \
            --pkg \
            --soc=ascend910b \
            --vendor_name=custom \
            --ops=reduce_mean_with_count --experimental \
            --mssanitizer \
        && \
        chmod +x build_out/cann-ops-math-custom_linux-aarch64.run \
        && \
        ./build_out/cann-ops-math-custom_linux-aarch64.run
    else
        echo 'debug | mssanitizer | sanitizer'
    fi
    exit
elif [ $# -lt 2 ]; then
    # 执行 p2 -n 测试点编号
    TESTCASE=$((10#$1))
    NEWTEST="n"
fi

TPATH=$(pwd)
cd experimental/math/reduce_mean_with_count/tests

if [ "1$NEWTEST" == "1y" ]; then
    padded=$(printf "%03d" "$TESTCASE")
    echo Test_$padded
    python3 $TPATH/../ascendoptest-master/run_test.py \
        --op-path ${ASCEND_OPP_PATH}/vendors/custom_math/op_api \
        -i ir.json -c cases2.json --build -n Test_$padded
    if [ $? -eq 0 ]; then
        exit
    fi
fi


max_time=""
max_dir=""

# 遍历当前目录下所有形如 *_test_*_* 的目录
for dir in op_test/*_test_*_*; do
    [ -d "$dir" ] || continue                     # 跳过非目录

    # 提取测试点编号（_test_ 与下一个 _ 之间的部分）
    tmp="${dir#*_test_}"                          # 去掉前缀直到 _test_
    num="${tmp%%_*}"                              # 取下划线前的部分，即编号（可能带前导零）

    # 数值比较（忽略前导零）
    if [ $((10#$num)) -eq "$TESTCASE" ] 2>/dev/null; then
    echo $num
        time_str="${dir##*_}"                     # 最后一个下划线之后的部分，即时间
        # 字符串比较时间，找出最大
        if [ -z "$max_time" ] || [ "$time_str" \> "$max_time" ]; then
            max_time="$time_str"
            max_dir="$dir"
        fi
    fi
done

if [ -z "$max_dir" ]; then
    echo "错误: 未找到测试点编号为 $TESTCASE 的目录" >&2
    exit 1
fi

# 从最大时间的目录中再次提取带前导零的测试点编号
tmp="${max_dir#*_test_}"
TESTCASE="${tmp%%_*}"
TESTTIME="$max_time"

# 输出赋值语句，供调用者 eval 使用（如：eval "$(./script.sh 001)"）
echo "TESTCASE=$TESTCASE"
echo "TESTTIME=$TESTTIME"

if [ "1$NEWTEST" == "1d" ]; then
    python3 -i dump.py "$max_dir/Test_$TESTCASE.json"
elif [ "1$NEWTEST" == "1msdebug" ]; then
    read -p "输入数据类型 (float, bfloat, half)" dtype
    if [[ 1$dtype == "1float32" || 1$dtype == "1float" || 1$dtype == "1fp32" ]]; then
        #float32
        KERNEL=ReduceMeanWithCount_420e77aa6d1d84b914a6632ecd8c63ab_high_performance.o
        # KERNEL=ReduceMeanWithCount_420e77aa6d1d84b914a6632ecd8c63ab_high_precision.o
    elif [[ 1$dtype == "1float16" || 1$dtype == "1half" || 1$dtype == "1fp16" ]]; then
        #float16
        KERNEL=ReduceMeanWithCount_5f4a448ea0c2c8c1b11936087c4cd259_high_performance.o
        # KERNEL=ReduceMeanWithCount_5f4a448ea0c2c8c1b11936087c4cd259_high_precision.o
    elif [[ 1$dtype == "1float16" || 1$dtype == "1bfloat" || 1$dtype == "1bf16" || 1$dtype == "1bf" ]]; then
        #bfloat16
        KERNEL=ReduceMeanWithCount_e09355cdba30e138738e0bd915dd65c8_high_performance.o
        #KERNEL=ReduceMeanWithCount_e09355cdba30e138738e0bd915dd65c8_high_precision.o
    else
        echo 无此类型
        exit -1
    fi
    export LAUNCH_KERNEL_PATH="${ASCEND_OPP_PATH}/vendors/custom_math/op_impl/ai_core/tbe/kernel/ascend910b/reduce_mean_with_count/${KERNEL}"
    echo $LAUNCH_KERNEL_PATH
    LAUNCH_KERNEL_PATH=$LAUNCH_KERNEL_PATH  msdebug \
        -O 'target create "aclnn_op/build/execute_reduce_mean_with_count_op"' \
        -O "settings set -- target.run-args  \"--case_name\" \"Test_$TESTCASE\" \"--timestamp\" \"$TESTTIME\"" \
        -O 'b reduce_mean_with_count.cpp:23'
else
    aclnn_op/build/execute_reduce_mean_with_count_op --case_name "Test_$TESTCASE" --timestamp $TESTTIME
    [ -t 1 ] && python3 -i dump.py "$max_dir/Test_$TESTCASE.json"

    exit 0
fi
