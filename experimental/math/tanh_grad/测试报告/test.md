## 配环境

git clone https://gitcode.com/cann/ops-math.git

cd ops-math

pip3 install -r requirements.txt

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

python3 run_test.py -i /home/ma-user/work/test_tbe/TanhGrad.json -c /home/ma-user/work/test_tbe/case.json --op-type "builtin" --op-path "/home/ma-user/Ascend/ascend-toolkit/latest/lib64/"  --build --msprof --op -d prof_tbe

### aclnn测试

正常编译安装算子

找aclnn_op里面的CMakeLists.txt，替换

检查路径

ll /home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_math/op_impl/ai_core/tbe/kernel/ascend910b/tanh_grad/

手动编译算子

cd aclnn_op/

export DDK_PATH=/home/ma-user/Ascend/ascend-toolkit/latest

export NPU_HOST_LIB=/home/ma-user/Ascend/ascend-toolkit/latest/aarch64-linux/devlib

bash build_aclnn.sh

测试

python3 run_test.py -i /home/ma-user/work/test_aclnn/TanhGrad.json -c /home/ma-user/work/test_aclnn/case.json --op-type "custom" --op-path "/home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_math/op_api" --msprof --op -d prof_acl
