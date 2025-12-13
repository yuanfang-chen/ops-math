## 自测

编译

bash build.sh --pkg --soc=ascend910b --ops=tanh_grad --vendor_name=custom --experimental

安装

./build_out/cann-ops-math-custom_linux-aarch64.run

跑自己的测试

bash build.sh --run_example tanh_grad eager cust --vendor_name=custom --experimental

## optest

### 配置

git clone https://gitee.com/sutonghua/ascendoptest.git

pip install ml_dtypes

### tbe测试

python3 run_test.py -i /home/ma-user/work/test_tbe/TanhGrad.json -c /home/ma-user/work/test_tbe/fullcase.json --op-type "builtin" --op-path "/home/ma-user/Ascend/ascend-toolkit/latest/lib64/" --build --msprof --op -d prof_tbe -n Test_001

删掉 -n 可以一次跑所有测试

### aclnn测试

正常编译安装算子

设置环境变量

export LD_LIBRARY_PATH=/home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_math/op_api/lib/:$LD_LIBRARY_PATH

找aclnn_op里面的CMakeLists.txt，替换

手动编译算子

cd aclnn_op/

export DDK_PATH=/home/ma-user/Ascend/ascend-toolkit/latest

export NPU_HOST_LIB=/home/ma-user/Ascend/ascend-toolkit/latest/arm64-linux/lib64

bash build_aclnn.sh

测试

cd ..

python3 run_test.py -i /home/ma-user/work/test_aclnn/TanhGrad.json -c /home/ma-user/work/test_aclnn/fullcase.json --op-type "custom" --op-path "/home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_math/op_api" --msprof --op -d prof_acl -n Test_001

### 对比

cd scripts/python3 get_prof.py -c ../prof_acl -b ../prof_tbe/ -f ../case_tbe/case.json -d out