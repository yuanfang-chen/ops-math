# 算子工具一站式脚本工具 opsuite

## 通过opsuite，可以完成如下用户神算子开发旅程：
以下旅程以开发算子abs为例：

### 构建算子：
- 普通构建：``` python script/opsuite/opsuite.py build ```
- 调试构建：``` python script/opsuite/opsuite.py build --debug ```
- 支持mssanitizer异常检测的构建：``` python script/opsuite/opsuite.py build --mssanitizer ```
注：以上命令是在项目根路径下完成，如果不是在根路径执行，需要通过"--script="参数指定build.sh的相对路径

### 算子执行
```
python script/opsuite/opsuite.py deploy_op ./build_out/can-ops-mat-custom_*.run
```
### 编译并执行example
```
python script/opsuite/opsuite.py run_example abs eager
```
生成可执行文件test_aclnn_abs，其中eager是控制模式，可选项有eager和graph，默认为eager

### 算子调试
```
python script/opsuite/opsuite.py debug build/test_aclnn_abs
```

### 算子性能指标采集
```
python script/opsuite/opsuite.py opporf type=onboard  --output=./output_data ./build/test_aclnn_abs
```
算子性能指标采集有上板(onboard)和仿真(simulator)两种运行模式，默认为onboard. output参数指定采集数据输出的路径。

### 算子异常检测
```
python script/opsuite/opsuite.py sanitizer ./build/test_aclnn_abs
```
默认执行内存检测

### opsuite的详细帮助信息可以通过执行如下命令获取：
```
python script/opsuite/opsuite.py -h
```