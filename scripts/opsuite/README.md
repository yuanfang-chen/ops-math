# opsuite

## 算子工具一站式平台，命令行支持如下：

### positional arguments:
{debug,build,opprof,deploy_op,run_example,dump}

                        操作命令
    debug               作用：对算子工程进行msdebug调试 命令行举例： python opsuite.py debug
    build               作用：调用算子的编译工程脚本入口build.sh(默认)或者通过--script指定的shell或者python脚本，目的是编译出算子的二进制文件: 指定编译工程脚本入口文件场景举例： python opsuite.py build --script=../build.sh --pkg
    opprof              作用：采集算子运行的关键性能指标，有上板(onboard)和仿真(simulator)两种运行模式: --type=onboard/simulator （默认为onboard） 命令行举例： python opsuite.py opprof
                        --type=simulator --output=./output_data ./build/test_aclnn_abs
    deploy_op           作用：执行算子安装包。 命令行举例： python opsuite.py deploy_op ./custom_*.run
    run_example         作用：编译并执行算子的调用者example。 命令行举例： python opsuite.py run_example abs eager，其中abs是算子名称，必填项；eager则是控制模式，可选项有eager和graph，不填 默认为eager
    dump                作用：修改、编译并执行算子的调用者example,保存kernel侧tensor数据dump到本地,解析dump并生成分析结果   命令行举例： python opsuite.py dump abs eager，其中abs是算子名称，必填项；eager则是控制模式，可选项有eager和graph，不填 默认为eager
                        依赖CANN legacy包，参考 https://gitcode.com/cann/asc-tools/blob/master/docs/00_quick_start.md

### options:
  -h, --help            show this help message and exit

  --version, -v         显示算子工具一站式平台的版本号


### 示例
以math目录下的add算子为例
### 1、环境准备

安装cann toolkit包和cann ops包,可以从cmc仓库获取 (https://cmc-szv.clouddragon.huawei.com/cmcversion/index/findSnapshotRelease?deltaId=13810850716014976&isSelect=Software&url_data=run%3Eaarch64-linux)

安装后执行{installpath}/ascend-toolkit/set_env.sh
### 2、编译算子
python opsuite.py build --pkg --soc=ascendXXXXX --ops=add
### 3、安装算子
执行build_out目录下的run包, python opsuite.py deploy_op ../../build_out/custom_*.run
### 4、运行算子测试用例
执行 python opsuite.py run_example abs eager