# MyApplyAdamw 性能分析报告

## 测试环境

- NPU 设备: Ascend 910B3 (Device ID: 5)
- CANN 版本: 9.0.0
- 测试时间: 2026-03-06 15:10:56

## 性能数据摘要

### 测试输出

```
[INFO] Start profiling....
========================================
  MyApplyAdamw ST Test (Built-in Demo)
========================================
No CSV file specified, running built-in demo test.
Use --csv <path> to specify test case file.


========================================
TestCase: DEMO-001 - demo_test
========================================
Shape: [32, 128], Total elements: 4096
Dtype: float32
Hyperparams: lr=1.000000e-03, beta1=0.900000, beta2=0.999000, eps=1.000000e-08, wd=0.010000, step=100
✓ CPU Golden computation completed
Using REAL NPU mode
aclnnMyApplyAdamwGetWorkspaceSize failed. ERROR: 561103
[WARNING] An exception has occurred in process App, return code: Can not access a needed shared library.
[INFO] Start export data in PROF_000001_20260306151048279_01620629ERMFFQIB.
Fri 06 Mar 2026 15:10:53 [INFO] [MSVP] [1620717] msprof_common.py: Start analyzing data in "/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/host" ...
Fri 06 Mar 2026 15:10:53 [INFO] [MSVP] [1620717] msprof_common.py: It may take few minutes, please be patient ...
Fri 06 Mar 2026 15:10:53 [INFO] [MSVP] [1620717] msprof_common.py: Analysis data in "/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/host" finished.
Fri 06 Mar 2026 15:10:53 [INFO] [MSVP] [1620717] msprof_common.py: Start analyzing data in "/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/device_0" ...
Fri 06 Mar 2026 15:10:53 [INFO] [MSVP] [1620717] msprof_common.py: It may take few minutes, please be patient ...
Fri 06 Mar 2026 15:10:53 [INFO] [MSVP] [1620717] msprof_common.py: Analysis data in "/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/device_0" finished.
Fri 06 Mar 2026 15:10:53 [INFO] [MSVP] [1620717] msprof_export.py: All collected data will be exported, path is: /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/device_0.
Fri 06 Mar 2026 15:10:54 [INFO] [MSVP] [1620885] msprof_export.py: The data in "/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/host" has been analyzed. Parsing phase will be skipped.
Fri 06 Mar 2026 15:10:54 [INFO] [MSVP] [1620885] msprof_export.py: The data in "/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/device_0" has been analyzed. Parsing phase will be skipped.
Fri 06 Mar 2026 15:10:54 [INFO] [MSVP] [1620885] msprof_export.py: All collected data will be exported, path is: /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/device_0.
Fri 06 Mar 2026 15:10:54 [INFO] [MSVP] [1620885] msprof_export.py: There is no summary data to export for "/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/host"
Fri 06 Mar 2026 15:10:54 [INFO] [MSVP] [1620885] msprof_export.py: All collected data will be exported, path is: /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/device_0.
Fri 06 Mar 2026 15:10:54 [INFO] [MSVP] [1620885] msprof_export.py: There is no summary data to export for "/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/device_0"
Fri 06 Mar 2026 15:10:54 [INFO] [MSVP] [1620885] msprof_common.py: Start exporting summary output_file.
Fri 06 Mar 2026 15:10:54 [INFO] [MSVP] [1620885] msprof_common.py: End exporting summary output_file.The file is stored in the /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB/mindstudio_profiler_output path.
[INFO] Export all data in PROF_000001_20260306151048279_01620629ERMFFQIB done.
[INFO] Start query data in PROF_000001_20260306151048279_01620629ERMFFQIB.
Job Info	Device ID	Dir Name	Collection Time           	Model ID	Iteration Number	Top Time Iteration	Rank ID	

NA      	         	host    	2026-03-06 15:10:49.807254	N/A     	N/A             	N/A               	-1     	

NA      	0        	device_0	2026-03-06 15:10:49.810321	N/A     	N/A             	N/A               	-1     	

[INFO] Query all data in PROF_000001_20260306151048279_01620629ERMFFQIB done.
[INFO] Profiling finished.
[INFO] Process profiling data complete. Data is saved in /mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adamw/tests/st/aclnn/perf_output/perf_20260306_151042/PROF_000001_20260306151048279_01620629ERMFFQIB
```


---
*报告生成时间: 2026-03-06 15:10:56*
