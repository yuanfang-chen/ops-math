### TanhGrad 算子测试报告

### 测试方案

使用 [Ascendoptest](https://gitee.com/sutonghua/ascendoptest) 测试

1.编译安装算子，导入环境变量

```
cd /home/ma-user/work/ops-math

bash build.sh --pkg --soc=ascend910b --ops=tanh_grad --vendor_name=custom --experimental

./build_out/cann-ops-math-custom_linux-aarch64.run

export LD_LIBRARY_PATH=/home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_math/op_api/lib/:${LD_LIBRARY_PATH}
```

2.tbe 测试

```
python3 run_test.py -i /home/ma-user/work/test_tbe/TanhGrad.json -c /home/ma-user/work/test_tbe/case.json --op-type "builtin" --op-path "/home/ma-user/Ascend/ascend-toolkit/latest/lib64/" --build --msprof --op -d prof_tbe -n Test_001
```

3.aclnn 测试

```
python3 run_test.py -i /home/ma-user/work/test_aclnn/TanhGrad.json -c /home/ma-user/work/test_aclnn/case.json --op-type "custom" --op-path "/home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_math/op_api" --msprof --op -d prof_acl -n Test_001
```

4.测试结果对比

```
cd scripts/python3 get_prof.py -c ../prof_acl -b ../prof_tbe/ -f ../case_tbe/case.json -d out
```

### 测试结果

1.tbe测试结果

![a39f9276-ab3a-4868-905c-b91152ea58fc](file:///C:/Users/zdt03/Pictures/Typedown/a39f9276-ab3a-4868-905c-b91152ea58fc.png)

2.aclnn测试结果

![536f55a7-e9ca-4daf-b207-160185f49e63](file:///C:/Users/zdt03/Pictures/Typedown/536f55a7-e9ca-4daf-b207-160185f49e63.png)


