### Floor 算子测试报告


### 测试方案

采用 [ascendoptest](https://gitee.com/sutonghua/ascendoptest) 做性能测试，测试case在 [./case](./case/) 中

1.编译安装算子
```
cd /home/ma-user/work/ops-math
    
bash build.sh --pkg --soc=ascend910b --ops=floor --vendor_name=custom --experimental
    
./build_out/cann-ops-math-custom_linux-aarch64.run
    
export LD_LIBRARY_PATH=/home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_math/op_api/lib/:${LD_LIBRARY_PATH}
```


2.测试 built-in 算子
```
#跑内置的删除latest/opp/vendors/*
python3 run_test.py -i case_tbe/op.json -c case_tbe/case.json --op-type "builtin" --op-path "/home/ma-user/Ascend/ascend-toolkit/latest/lib64/"  --build --msprof --op -d prof_tbe -n Test_001
```


3.测试 vendors 算子
```
#有opbase Include问题的话，run_test.py里devlib可以改成lib64
python3 run_test.py -i case_acl/op.json -c case_acl/case.json --op-type "custom" --op-path "/home/ma-user/Ascend/ascend-toolkit/latest/opp/vendors/custom_math/op_api" --msprof --op -d prof_acl --build -n Test_001
```


4.对比性能
```
cd scripts/
python3 get_prof.py -c ../prof_acl -b ../prof_tbe/ -f ../case_tbe/case.json -d out
```

### 测试结果

测试结果见 [all_prof.csv](./all_prof.csv)。
