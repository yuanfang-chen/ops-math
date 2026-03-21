### AscendOpTest用例测试结果

```
 

developer@hdspace-32g-outer-106:.../math/rsqrt_grad/ascendoptest$ python run_test.py -i RsqrtGrad.json -c Test_001.json --msprof --op --sim
Defaulting to user installation because normal site-packages is not writeable
Looking in indexes: https://repo.huaweicloud.com/repository/pypi/simple
Requirement already satisfied: setuptools>=42 in /opt/buildtools/Python-3.11.4/lib/python3.11/site-packages (from -r requirements.txt (line 1)) (80.10.2)
Requirement already satisfied: wheel in /opt/buildtools/Python-3.11.4/lib/python3.11/site-packages (from -r requirements.txt (line 2)) (0.46.3)
Requirement already satisfied: build in /opt/buildtools/Python-3.11.4/lib/python3.11/site-packages (from -r requirements.txt (line 3)) (1.4.0)
Requirement already satisfied: packaging>=24.0 in /opt/buildtools/Python-3.11.4/lib/python3.11/site-packages (from wheel->-r requirements.txt (line 2)) (26.0)
Requirement already satisfied: pyproject_hooks in /opt/buildtools/Python-3.11.4/lib/python3.11/site-packages (from build->-r requirements.txt (line 3)) (1.2.0)

[notice] A new release of pip is available: 23.1.2 -> 26.0.1
[notice] To update, run: python3.11 -m pip install --upgrade pip
* Creating isolated environment: venv+pip...
* Installing packages in isolated environment:
  - setuptools>=42
  - wheel
* Getting build dependencies for sdist...
/tmp/build-env-dvgt0tg8/lib/python3.11/site-packages/setuptools/config/expand.py:126: SetuptoolsWarning: File '/mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/aclnn-gen/README.md' cannot be found
  return '\n'.join(
/tmp/build-env-dvgt0tg8/lib/python3.11/site-packages/setuptools/dist.py:765: SetuptoolsDeprecationWarning: License classifiers are deprecated.
!!

        ********************************************************************************
        Please consider removing the following classifiers in favor of a SPDX license expression:

        License :: OSI Approved :: MIT License

        See https://packaging.python.org/en/latest/guides/writing-pyproject-toml/#license for details.
        ********************************************************************************

!!
  self._finalize_license_expression()
running egg_info
writing aclnn_gen.egg-info/PKG-INFO
writing dependency_links to aclnn_gen.egg-info/dependency_links.txt
writing entry points to aclnn_gen.egg-info/entry_points.txt
writing top-level names to aclnn_gen.egg-info/top_level.txt
reading manifest file 'aclnn_gen.egg-info/SOURCES.txt'
writing manifest file 'aclnn_gen.egg-info/SOURCES.txt'
* Building sdist...
/tmp/build-env-dvgt0tg8/lib/python3.11/site-packages/setuptools/config/expand.py:126: SetuptoolsWarning: File '/mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/aclnn-gen/README.md' cannot be found
  return '\n'.join(
/tmp/build-env-dvgt0tg8/lib/python3.11/site-packages/setuptools/dist.py:765: SetuptoolsDeprecationWarning: License classifiers are deprecated.
!!

        ********************************************************************************
        Please consider removing the following classifiers in favor of a SPDX license expression:

        License :: OSI Approved :: MIT License

        See https://packaging.python.org/en/latest/guides/writing-pyproject-toml/#license for details.
        ********************************************************************************

!!
  self._finalize_license_expression()
running sdist
running egg_info
writing aclnn_gen.egg-info/PKG-INFO
writing dependency_links to aclnn_gen.egg-info/dependency_links.txt
writing entry points to aclnn_gen.egg-info/entry_points.txt
writing top-level names to aclnn_gen.egg-info/top_level.txt
reading manifest file 'aclnn_gen.egg-info/SOURCES.txt'
writing manifest file 'aclnn_gen.egg-info/SOURCES.txt'
warning: sdist: standard file not found: should have one of README, README.rst, README.txt, README.md

running check
creating aclnn_gen-0.0.6
creating aclnn_gen-0.0.6/aclnn_gen
creating aclnn_gen-0.0.6/aclnn_gen.egg-info
creating aclnn_gen-0.0.6/aclnn_gen/config
creating aclnn_gen-0.0.6/aclnn_gen/generation
creating aclnn_gen-0.0.6/aclnn_gen/parsing
creating aclnn_gen-0.0.6/aclnn_gen/utils
copying files to aclnn_gen-0.0.6...
copying pyproject.toml -> aclnn_gen-0.0.6
copying setup.cfg -> aclnn_gen-0.0.6
copying aclnn_gen/__init__.py -> aclnn_gen-0.0.6/aclnn_gen
copying aclnn_gen/aclnngen.py -> aclnn_gen-0.0.6/aclnn_gen
copying aclnn_gen.egg-info/PKG-INFO -> aclnn_gen-0.0.6/aclnn_gen.egg-info
copying aclnn_gen.egg-info/SOURCES.txt -> aclnn_gen-0.0.6/aclnn_gen.egg-info
copying aclnn_gen.egg-info/dependency_links.txt -> aclnn_gen-0.0.6/aclnn_gen.egg-info
copying aclnn_gen.egg-info/entry_points.txt -> aclnn_gen-0.0.6/aclnn_gen.egg-info
copying aclnn_gen.egg-info/top_level.txt -> aclnn_gen-0.0.6/aclnn_gen.egg-info
copying aclnn_gen/config/__init__.py -> aclnn_gen-0.0.6/aclnn_gen/config
copying aclnn_gen/config/mappings.py -> aclnn_gen-0.0.6/aclnn_gen/config
copying aclnn_gen/generation/__init__.py -> aclnn_gen-0.0.6/aclnn_gen/generation
copying aclnn_gen/generation/build_script_generator.py -> aclnn_gen-0.0.6/aclnn_gen/generation
copying aclnn_gen/generation/cmake_generator.py -> aclnn_gen-0.0.6/aclnn_gen/generation
copying aclnn_gen/generation/cpp_generator.py -> aclnn_gen-0.0.6/aclnn_gen/generation
copying aclnn_gen/generation/project_generator.py -> aclnn_gen-0.0.6/aclnn_gen/generation
copying aclnn_gen/parsing/__init__.py -> aclnn_gen-0.0.6/aclnn_gen/parsing
copying aclnn_gen/parsing/case_parser.py -> aclnn_gen-0.0.6/aclnn_gen/parsing
copying aclnn_gen/parsing/op_parser.py -> aclnn_gen-0.0.6/aclnn_gen/parsing
copying aclnn_gen/utils/__init__.py -> aclnn_gen-0.0.6/aclnn_gen/utils
copying aclnn_gen/utils/helpers.py -> aclnn_gen-0.0.6/aclnn_gen/utils
copying aclnn_gen.egg-info/SOURCES.txt -> aclnn_gen-0.0.6/aclnn_gen.egg-info
Writing aclnn_gen-0.0.6/setup.cfg
Creating tar archive
removing 'aclnn_gen-0.0.6' (and everything under it)
* Building wheel from sdist
* Creating isolated environment: venv+pip...
* Installing packages in isolated environment:
  - setuptools>=42
  - wheel
* Getting build dependencies for wheel...
/tmp/build-env-aiswat0o/lib/python3.11/site-packages/setuptools/config/expand.py:126: SetuptoolsWarning: File '/tmp/build-via-sdist-y1axpxp6/aclnn_gen-0.0.6/README.md' cannot be found
  return '\n'.join(
/tmp/build-env-aiswat0o/lib/python3.11/site-packages/setuptools/dist.py:765: SetuptoolsDeprecationWarning: License classifiers are deprecated.
!!

        ********************************************************************************
        Please consider removing the following classifiers in favor of a SPDX license expression:

        License :: OSI Approved :: MIT License

        See https://packaging.python.org/en/latest/guides/writing-pyproject-toml/#license for details.
        ********************************************************************************

!!
  self._finalize_license_expression()
running egg_info
writing aclnn_gen.egg-info/PKG-INFO
writing dependency_links to aclnn_gen.egg-info/dependency_links.txt
writing entry points to aclnn_gen.egg-info/entry_points.txt
writing top-level names to aclnn_gen.egg-info/top_level.txt
reading manifest file 'aclnn_gen.egg-info/SOURCES.txt'
writing manifest file 'aclnn_gen.egg-info/SOURCES.txt'
* Building wheel...
/tmp/build-env-aiswat0o/lib/python3.11/site-packages/setuptools/config/expand.py:126: SetuptoolsWarning: File '/tmp/build-via-sdist-y1axpxp6/aclnn_gen-0.0.6/README.md' cannot be found
  return '\n'.join(
/tmp/build-env-aiswat0o/lib/python3.11/site-packages/setuptools/dist.py:765: SetuptoolsDeprecationWarning: License classifiers are deprecated.
!!

        ********************************************************************************
        Please consider removing the following classifiers in favor of a SPDX license expression:

        License :: OSI Approved :: MIT License

        See https://packaging.python.org/en/latest/guides/writing-pyproject-toml/#license for details.
        ********************************************************************************

!!
  self._finalize_license_expression()
running bdist_wheel
running build
running build_py
creating build/lib/aclnn_gen
copying aclnn_gen/__init__.py -> build/lib/aclnn_gen
copying aclnn_gen/aclnngen.py -> build/lib/aclnn_gen
creating build/lib/aclnn_gen/utils
copying aclnn_gen/utils/helpers.py -> build/lib/aclnn_gen/utils
copying aclnn_gen/utils/__init__.py -> build/lib/aclnn_gen/utils
creating build/lib/aclnn_gen/config
copying aclnn_gen/config/__init__.py -> build/lib/aclnn_gen/config
copying aclnn_gen/config/mappings.py -> build/lib/aclnn_gen/config
creating build/lib/aclnn_gen/parsing
copying aclnn_gen/parsing/case_parser.py -> build/lib/aclnn_gen/parsing
copying aclnn_gen/parsing/__init__.py -> build/lib/aclnn_gen/parsing
copying aclnn_gen/parsing/op_parser.py -> build/lib/aclnn_gen/parsing
creating build/lib/aclnn_gen/generation
copying aclnn_gen/generation/project_generator.py -> build/lib/aclnn_gen/generation
copying aclnn_gen/generation/cmake_generator.py -> build/lib/aclnn_gen/generation
copying aclnn_gen/generation/__init__.py -> build/lib/aclnn_gen/generation
copying aclnn_gen/generation/build_script_generator.py -> build/lib/aclnn_gen/generation
copying aclnn_gen/generation/cpp_generator.py -> build/lib/aclnn_gen/generation
installing to build/bdist.linux-aarch64/wheel
running install
running install_lib
creating build/bdist.linux-aarch64/wheel
creating build/bdist.linux-aarch64/wheel/aclnn_gen
creating build/bdist.linux-aarch64/wheel/aclnn_gen/utils
copying build/lib/aclnn_gen/utils/helpers.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/utils
copying build/lib/aclnn_gen/utils/__init__.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/utils
creating build/bdist.linux-aarch64/wheel/aclnn_gen/config
copying build/lib/aclnn_gen/config/__init__.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/config
copying build/lib/aclnn_gen/config/mappings.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/config
copying build/lib/aclnn_gen/__init__.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen
creating build/bdist.linux-aarch64/wheel/aclnn_gen/parsing
copying build/lib/aclnn_gen/parsing/case_parser.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/parsing
copying build/lib/aclnn_gen/parsing/__init__.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/parsing
copying build/lib/aclnn_gen/parsing/op_parser.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/parsing
creating build/bdist.linux-aarch64/wheel/aclnn_gen/generation
copying build/lib/aclnn_gen/generation/project_generator.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/generation
copying build/lib/aclnn_gen/generation/cmake_generator.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/generation
copying build/lib/aclnn_gen/generation/__init__.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/generation
copying build/lib/aclnn_gen/generation/build_script_generator.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/generation
copying build/lib/aclnn_gen/generation/cpp_generator.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen/generation
copying build/lib/aclnn_gen/aclnngen.py -> build/bdist.linux-aarch64/wheel/./aclnn_gen
running install_egg_info
running egg_info
writing aclnn_gen.egg-info/PKG-INFO
writing dependency_links to aclnn_gen.egg-info/dependency_links.txt
writing entry points to aclnn_gen.egg-info/entry_points.txt
writing top-level names to aclnn_gen.egg-info/top_level.txt
reading manifest file 'aclnn_gen.egg-info/SOURCES.txt'
writing manifest file 'aclnn_gen.egg-info/SOURCES.txt'
Copying aclnn_gen.egg-info to build/bdist.linux-aarch64/wheel/./aclnn_gen-0.0.6-py3.11.egg-info
running install_scripts
creating build/bdist.linux-aarch64/wheel/aclnn_gen-0.0.6.dist-info/WHEEL
creating '/mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/aclnn-gen/dist/.tmp-xavm4bn8/aclnn_gen-0.0.6-py3-none-any.whl' and adding 'build/bdist.linux-aarch64/wheel' to it
adding 'aclnn_gen/__init__.py'
adding 'aclnn_gen/aclnngen.py'
adding 'aclnn_gen/config/__init__.py'
adding 'aclnn_gen/config/mappings.py'
adding 'aclnn_gen/generation/__init__.py'
adding 'aclnn_gen/generation/build_script_generator.py'
adding 'aclnn_gen/generation/cmake_generator.py'
adding 'aclnn_gen/generation/cpp_generator.py'
adding 'aclnn_gen/generation/project_generator.py'
adding 'aclnn_gen/parsing/__init__.py'
adding 'aclnn_gen/parsing/case_parser.py'
adding 'aclnn_gen/parsing/op_parser.py'
adding 'aclnn_gen/utils/__init__.py'
adding 'aclnn_gen/utils/helpers.py'
adding 'aclnn_gen-0.0.6.dist-info/METADATA'
adding 'aclnn_gen-0.0.6.dist-info/WHEEL'
adding 'aclnn_gen-0.0.6.dist-info/entry_points.txt'
adding 'aclnn_gen-0.0.6.dist-info/top_level.txt'
adding 'aclnn_gen-0.0.6.dist-info/RECORD'
removing build/bdist.linux-aarch64/wheel
Successfully built aclnn_gen-0.0.6.tar.gz and aclnn_gen-0.0.6-py3-none-any.whl
Found existing installation: aclnn-gen 0.0.6
Can't uninstall 'aclnn-gen'. No files were found to uninstall.
Defaulting to user installation because normal site-packages is not writeable
Looking in indexes: https://repo.huaweicloud.com/repository/pypi/simple
Processing ./dist/aclnn_gen-0.0.6-py3-none-any.whl
Installing collected packages: aclnn-gen
  WARNING: The script aclnngen is installed in '/home/developer/.local/bin' which is not on PATH.
  Consider adding this directory to PATH or, if you prefer to suppress this warning, use --no-warn-script-location.
Successfully installed aclnn-gen-0.0.6

[notice] A new release of pip is available: 23.1.2 -> 26.0.1
[notice] To update, run: python3.11 -m pip install --upgrade pip
start run case Test_RsqrtGrad_fp16_001
gen data y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_fp16_001_20260321211346/input/y.bin
gen data grad_y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_fp16_001_20260321211346/input/grad_y.bin
gen golden data to:  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_fp16_001_20260321211346/output/golden_grad_x.bin
2026-03-21 21:14:02 [INFO]  Op profiling analysis start.
2026-03-21 21:14:02 [INFO]  Running simulation task: Binary Simulation Running, use simulator in LD_LIBRARY_PATH
[INFO]  Running case: Test_RsqrtGrad_fp16_001
[INFO] Config file [config_stars.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_fp16_001_20260321211346_msprof_op_simulator/OPPROF_20260321211402_DCLPBNNYDWXUQRHB/device0/tmp_dump/config/config_stars.json
[INFO] Config file is found, path is /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_fp16_001_20260321211346_msprof_op_simulator/OPPROF_20260321211402_DCLPBNNYDWXUQRHB/device0/tmp_dump/config/config_stars.json.
[FuncCache]: size:0x20000, line_size:128, way_num:16, line_num:1024, idx_num:64
             idx_lsb:7, idx_mask:0x3f, tag_lsb:13, tag_mask:0xffffffffffffffff, ofst_mask:0x7f

[TmSim]: Run in parallel worker mode, core num is: 24

[INFO] Config file [config.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_fp16_001_20260321211346_msprof_op_simulator/OPPROF_20260321211402_DCLPBNNYDWXUQRHB/device0/tmp_dump/config/config.json
[INFO] AicWrapper attach AIC 0, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 1, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 2, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 3, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 4, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 5, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 6, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 7, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 8, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 9, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 10, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 11, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 12, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 13, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 14, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 15, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 16, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 17, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 18, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 19, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 20, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 21, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 22, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 23, num_vec_core=2, num_subcore=3
[INFO] Chip 0 AIC / Scheduler / Soc periods: 200.0000 / 200.0000 / 105.0000
[INFO] chip 0 die 0 device created
>> Start ModelParsim with 16 threads for 25 thread units, mode is 0
================================================================================
>>>>                                                                        
>>>>                             " PEM MODEL "                                
>>>>             Total no. of 1 chip(s) Model Init Success!                
>>>>                                                                        
================================================================================
[INFO] Model Start Time: 2026-03-21 21:14:04
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:0 swapbuf_addr:10000000
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:1 swapbuf_addr:10000040
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:2 swapbuf_addr:10000080
[INFO]  Input preparation success.
[INFO]  Output preparation success.
[INFO] <ProfInit> Start profiling on kernel: RsqrtGrad_6adcf8e3218caffd1ba0234c171c8bee_high_performance_0
2026-03-21 21:14:07 [INFO]  Extract 1234 relations from kernel
2026-03-21 21:14:07 [WARN]  Kernel missed debug_line information. If you need code call stack, please recompile kernel with -g option
2026-03-21 21:14:09 [WARN]  Code call stack is empty
2026-03-21 21:14:09 [WARN]  Lack of code info of files
2026-03-21 21:14:09 [INFO]  Core operator results run in simulator as follow:
core_name           duration_time(us)   running_time(us)    
core0.veccore0      2.86                2.68                
[INFO]  Write output success.
[INFO] Model Stop Time: 2026-03-21 21:14:09
Model RUN TIME: 5282.67 ms
[INFO] Total tick: 26150
[INFO] Model stopped successfully.
[INFO]  Successfully generated output for 'Test_RsqrtGrad_fp16_001' !
2026-03-21 21:14:13 [INFO]  Profiling running finished. All task success.
2026-03-21 21:14:13 [INFO]  Start parse dump file
2026-03-21 21:14:13 [INFO]  Profiling results saved in /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_fp16_001_20260321211346_msprof_op_simulator/OPPROF_20260321211402_DCLPBNNYDWXUQRHB
2026-03-21 21:14:13 [INFO]  Profiling data parse finished.
2026-03-21 21:14:13 [INFO]  Op profiling finish. Welcome to next use.
case_name: Test_RsqrtGrad_fp16_001, output_name: grad_x  compare passed
************************************************************
************************************************************
run case Test_RsqrtGrad_fp16_001 result:

case_name,name,data_path,golden_path,compare_result
Test_RsqrtGrad_fp16_001, y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_fp16_001_20260321211346/input/y.bin,, Test_RsqrtGrad_fp16_001, grad_y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_fp16_001_20260321211346/input/grad_y.bin,, Test_RsqrtGrad_fp16_001, grad_x, op_test/rsqrtgrad_test_rsqrtgrad_fp16_001_20260321211346/output/grad_x.bin, op_test/rsqrtgrad_test_rsqrtgrad_fp16_001_20260321211346/output/golden_grad_x.bin,pass
************************************************************
************************************************************
end run case Test_RsqrtGrad_fp16_001
start run case Test_RsqrtGrad_bf16_001
gen data y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_bf16_001_20260321211346/input/y.bin
gen data grad_y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_bf16_001_20260321211346/input/grad_y.bin
gen golden data to:  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_bf16_001_20260321211346/output/golden_grad_x.bin
2026-03-21 21:14:14 [INFO]  Op profiling analysis start.
2026-03-21 21:14:14 [INFO]  Running simulation task: Binary Simulation Running, use simulator in LD_LIBRARY_PATH
[INFO]  Running case: Test_RsqrtGrad_bf16_001
[INFO] Config file [config_stars.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_bf16_001_20260321211346_msprof_op_simulator/OPPROF_20260321211414_UCBJIFECBQUELRQP/device0/tmp_dump/config/config_stars.json
[INFO] Config file is found, path is /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_bf16_001_20260321211346_msprof_op_simulator/OPPROF_20260321211414_UCBJIFECBQUELRQP/device0/tmp_dump/config/config_stars.json.
[FuncCache]: size:0x20000, line_size:128, way_num:16, line_num:1024, idx_num:64
             idx_lsb:7, idx_mask:0x3f, tag_lsb:13, tag_mask:0xffffffffffffffff, ofst_mask:0x7f

[TmSim]: Run in parallel worker mode, core num is: 24

[INFO] Config file [config.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_bf16_001_20260321211346_msprof_op_simulator/OPPROF_20260321211414_UCBJIFECBQUELRQP/device0/tmp_dump/config/config.json
[INFO] AicWrapper attach AIC 0, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 1, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 2, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 3, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 4, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 5, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 6, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 7, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 8, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 9, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 10, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 11, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 12, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 13, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 14, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 15, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 16, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 17, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 18, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 19, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 20, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 21, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 22, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 23, num_vec_core=2, num_subcore=3
[INFO] Chip 0 AIC / Scheduler / Soc periods: 200.0000 / 200.0000 / 105.0000
[INFO] chip 0 die 0 device created
>> Start ModelParsim with 16 threads for 25 thread units, mode is 0
================================================================================
>>>>                                                                        
>>>>                             " PEM MODEL "                                
>>>>             Total no. of 1 chip(s) Model Init Success!                
>>>>                                                                        
================================================================================
[INFO] Model Start Time: 2026-03-21 21:14:16
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:0 swapbuf_addr:10000000
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:1 swapbuf_addr:10000040
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:2 swapbuf_addr:10000080
[INFO]  Input preparation success.
[INFO]  Output preparation success.
[INFO] <ProfInit> Start profiling on kernel: RsqrtGrad_be9412f58eeee1d3137b8d92f0e12731_high_performance_0
2026-03-21 21:14:19 [INFO]  Extract 1234 relations from kernel
2026-03-21 21:14:19 [WARN]  Kernel missed debug_line information. If you need code call stack, please recompile kernel with -g option
2026-03-21 21:14:21 [WARN]  Code call stack is empty
2026-03-21 21:14:21 [WARN]  Lack of code info of files
2026-03-21 21:14:21 [INFO]  Core operator results run in simulator as follow:
core_name           duration_time(us)   running_time(us)    
core0.veccore0      2.89                2.72                
[INFO]  Write output success.
[INFO] Model Stop Time: 2026-03-21 21:14:21
Model RUN TIME: 5304.52 ms
[INFO] Total tick: 25981
[INFO] Model stopped successfully.
[INFO]  Successfully generated output for 'Test_RsqrtGrad_bf16_001' !
2026-03-21 21:14:25 [INFO]  Profiling running finished. All task success.
2026-03-21 21:14:25 [INFO]  Start parse dump file
2026-03-21 21:14:25 [INFO]  Profiling results saved in /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_bf16_001_20260321211346_msprof_op_simulator/OPPROF_20260321211414_UCBJIFECBQUELRQP
2026-03-21 21:14:25 [INFO]  Profiling data parse finished.
2026-03-21 21:14:25 [INFO]  Op profiling finish. Welcome to next use.
case_name: Test_RsqrtGrad_bf16_001, output_name: grad_x  compare passed
************************************************************
************************************************************
run case Test_RsqrtGrad_bf16_001 result:

case_name,name,data_path,golden_path,compare_result
Test_RsqrtGrad_bf16_001, y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_bf16_001_20260321211346/input/y.bin,, Test_RsqrtGrad_bf16_001, grad_y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_bf16_001_20260321211346/input/grad_y.bin,, Test_RsqrtGrad_bf16_001, grad_x, op_test/rsqrtgrad_test_rsqrtgrad_bf16_001_20260321211346/output/grad_x.bin, op_test/rsqrtgrad_test_rsqrtgrad_bf16_001_20260321211346/output/golden_grad_x.bin,pass
************************************************************
************************************************************
end run case Test_RsqrtGrad_bf16_001
start run case Test_RsqrtGrad_float_001
gen data y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_float_001_20260321211346/input/y.bin
gen data grad_y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_float_001_20260321211346/input/grad_y.bin
gen golden data to:  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_float_001_20260321211346/output/golden_grad_x.bin
2026-03-21 21:14:26 [INFO]  Op profiling analysis start.
2026-03-21 21:14:26 [INFO]  Running simulation task: Binary Simulation Running, use simulator in LD_LIBRARY_PATH
[INFO]  Running case: Test_RsqrtGrad_float_001
[INFO] Config file [config_stars.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_float_001_20260321211346_msprof_op_simulator/OPPROF_20260321211426_RPPLCFYFNNXGWCYI/device0/tmp_dump/config/config_stars.json
[INFO] Config file is found, path is /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_float_001_20260321211346_msprof_op_simulator/OPPROF_20260321211426_RPPLCFYFNNXGWCYI/device0/tmp_dump/config/config_stars.json.
[FuncCache]: size:0x20000, line_size:128, way_num:16, line_num:1024, idx_num:64
             idx_lsb:7, idx_mask:0x3f, tag_lsb:13, tag_mask:0xffffffffffffffff, ofst_mask:0x7f

[TmSim]: Run in parallel worker mode, core num is: 24

[INFO] Config file [config.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_float_001_20260321211346_msprof_op_simulator/OPPROF_20260321211426_RPPLCFYFNNXGWCYI/device0/tmp_dump/config/config.json
[INFO] AicWrapper attach AIC 0, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 1, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 2, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 3, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 4, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 5, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 6, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 7, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 8, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 9, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 10, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 11, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 12, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 13, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 14, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 15, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 16, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 17, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 18, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 19, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 20, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 21, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 22, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 23, num_vec_core=2, num_subcore=3
[INFO] Chip 0 AIC / Scheduler / Soc periods: 200.0000 / 200.0000 / 105.0000
[INFO] chip 0 die 0 device created
>> Start ModelParsim with 16 threads for 25 thread units, mode is 0
================================================================================
>>>>                                                                        
>>>>                             " PEM MODEL "                                
>>>>             Total no. of 1 chip(s) Model Init Success!                
>>>>                                                                        
================================================================================
[INFO] Model Start Time: 2026-03-21 21:14:28
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:0 swapbuf_addr:10000000
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:1 swapbuf_addr:10000040
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:2 swapbuf_addr:10000080
[INFO]  Input preparation success.
[INFO]  Output preparation success.
[INFO] <ProfInit> Start profiling on kernel: RsqrtGrad_01888302499f7431ac434b9505bf6ed6_high_performance_0
2026-03-21 21:14:31 [INFO]  Extract 1125 relations from kernel
2026-03-21 21:14:31 [WARN]  Kernel missed debug_line information. If you need code call stack, please recompile kernel with -g option
2026-03-21 21:14:32 [WARN]  Code call stack is empty
2026-03-21 21:14:32 [WARN]  Lack of code info of files
2026-03-21 21:14:32 [INFO]  Core operator results run in simulator as follow:
core_name           duration_time(us)   running_time(us)    
core0.veccore0      2.36                2.07                
[INFO]  Write output success.
[INFO] Model Stop Time: 2026-03-21 21:14:32
Model RUN TIME: 4959.96 ms
[INFO] Total tick: 27462
[INFO] Model stopped successfully.
[INFO]  Successfully generated output for 'Test_RsqrtGrad_float_001' !
2026-03-21 21:14:36 [INFO]  Profiling running finished. All task success.
2026-03-21 21:14:36 [INFO]  Start parse dump file
2026-03-21 21:14:36 [INFO]  Profiling results saved in /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_float_001_20260321211346_msprof_op_simulator/OPPROF_20260321211426_RPPLCFYFNNXGWCYI
2026-03-21 21:14:36 [INFO]  Profiling data parse finished.
2026-03-21 21:14:36 [INFO]  Op profiling finish. Welcome to next use.
case_name: Test_RsqrtGrad_float_001, output_name: grad_x  compare passed
************************************************************
************************************************************
run case Test_RsqrtGrad_float_001 result:

case_name,name,data_path,golden_path,compare_result
Test_RsqrtGrad_float_001, y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_float_001_20260321211346/input/y.bin,, Test_RsqrtGrad_float_001, grad_y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_float_001_20260321211346/input/grad_y.bin,, Test_RsqrtGrad_float_001, grad_x, op_test/rsqrtgrad_test_rsqrtgrad_float_001_20260321211346/output/grad_x.bin, op_test/rsqrtgrad_test_rsqrtgrad_float_001_20260321211346/output/golden_grad_x.bin,pass
************************************************************
************************************************************
end run case Test_RsqrtGrad_float_001
start run case Test_RsqrtGrad_int32_001
gen data y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int32_001_20260321211346/input/y.bin
gen data grad_y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int32_001_20260321211346/input/grad_y.bin
gen golden data to:  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int32_001_20260321211346/output/golden_grad_x.bin
2026-03-21 21:14:37 [INFO]  Op profiling analysis start.
2026-03-21 21:14:37 [INFO]  Running simulation task: Binary Simulation Running, use simulator in LD_LIBRARY_PATH
[INFO]  Running case: Test_RsqrtGrad_int32_001
[INFO] Config file [config_stars.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_int32_001_20260321211346_msprof_op_simulator/OPPROF_20260321211437_TEYEUIDZAHCDZXMQ/device0/tmp_dump/config/config_stars.json
[INFO] Config file is found, path is /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_int32_001_20260321211346_msprof_op_simulator/OPPROF_20260321211437_TEYEUIDZAHCDZXMQ/device0/tmp_dump/config/config_stars.json.
[FuncCache]: size:0x20000, line_size:128, way_num:16, line_num:1024, idx_num:64
             idx_lsb:7, idx_mask:0x3f, tag_lsb:13, tag_mask:0xffffffffffffffff, ofst_mask:0x7f

[TmSim]: Run in parallel worker mode, core num is: 24

[INFO] Config file [config.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_int32_001_20260321211346_msprof_op_simulator/OPPROF_20260321211437_TEYEUIDZAHCDZXMQ/device0/tmp_dump/config/config.json
[INFO] AicWrapper attach AIC 0, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 1, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 2, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 3, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 4, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 5, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 6, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 7, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 8, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 9, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 10, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 11, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 12, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 13, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 14, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 15, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 16, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 17, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 18, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 19, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 20, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 21, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 22, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 23, num_vec_core=2, num_subcore=3
[INFO] Chip 0 AIC / Scheduler / Soc periods: 200.0000 / 200.0000 / 105.0000
[INFO] chip 0 die 0 device created
>> Start ModelParsim with 16 threads for 25 thread units, mode is 0
================================================================================
>>>>                                                                        
>>>>                             " PEM MODEL "                                
>>>>             Total no. of 1 chip(s) Model Init Success!                
>>>>                                                                        
================================================================================
[INFO] Model Start Time: 2026-03-21 21:14:39
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:0 swapbuf_addr:10000000
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:1 swapbuf_addr:10000040
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:2 swapbuf_addr:10000080
[INFO]  Input preparation success.
[INFO]  Output preparation success.
[INFO] <ProfInit> Start profiling on kernel: RsqrtGrad_15daf44559dc82b7326d1a26ad43438d_high_performance_0
2026-03-21 21:14:42 [INFO]  Extract 1078 relations from kernel
2026-03-21 21:14:42 [WARN]  Kernel missed debug_line information. If you need code call stack, please recompile kernel with -g option
2026-03-21 21:14:43 [WARN]  Code call stack is empty
2026-03-21 21:14:43 [WARN]  Lack of code info of files
2026-03-21 21:14:43 [INFO]  Core operator results run in simulator as follow:
core_name           duration_time(us)   running_time(us)    
core0.veccore0      2.32                2.15                
[INFO]  Write output success.
[INFO] Model Stop Time: 2026-03-21 21:14:44
Model RUN TIME: 4680.05 ms
[INFO] Total tick: 25055
[INFO] Model stopped successfully.
[INFO]  Successfully generated output for 'Test_RsqrtGrad_int32_001' !
2026-03-21 21:14:47 [INFO]  Profiling running finished. All task success.
2026-03-21 21:14:47 [INFO]  Start parse dump file
2026-03-21 21:14:47 [INFO]  Profiling results saved in /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_int32_001_20260321211346_msprof_op_simulator/OPPROF_20260321211437_TEYEUIDZAHCDZXMQ
2026-03-21 21:14:48 [INFO]  Profiling data parse finished.
2026-03-21 21:14:48 [INFO]  Op profiling finish. Welcome to next use.
case_name: Test_RsqrtGrad_int32_001, output_name: grad_x  compare passed
************************************************************
************************************************************
run case Test_RsqrtGrad_int32_001 result:

case_name,name,data_path,golden_path,compare_result
Test_RsqrtGrad_int32_001, y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int32_001_20260321211346/input/y.bin,, Test_RsqrtGrad_int32_001, grad_y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int32_001_20260321211346/input/grad_y.bin,, Test_RsqrtGrad_int32_001, grad_x, op_test/rsqrtgrad_test_rsqrtgrad_int32_001_20260321211346/output/grad_x.bin, op_test/rsqrtgrad_test_rsqrtgrad_int32_001_20260321211346/output/golden_grad_x.bin,pass
************************************************************
************************************************************
end run case Test_RsqrtGrad_int32_001
start run case Test_RsqrtGrad_int8_001
gen data y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int8_001_20260321211346/input/y.bin
gen data grad_y  success, data save in  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int8_001_20260321211346/input/grad_y.bin
gen golden data to:  /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int8_001_20260321211346/output/golden_grad_x.bin
2026-03-21 21:14:48 [INFO]  Op profiling analysis start.
2026-03-21 21:14:48 [INFO]  Running simulation task: Binary Simulation Running, use simulator in LD_LIBRARY_PATH
[INFO]  Running case: Test_RsqrtGrad_int8_001
[INFO] Config file [config_stars.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_int8_001_20260321211346_msprof_op_simulator/OPPROF_20260321211448_GDIGZPAZXJSDZZNT/device0/tmp_dump/config/config_stars.json
[INFO] Config file is found, path is /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_int8_001_20260321211346_msprof_op_simulator/OPPROF_20260321211448_GDIGZPAZXJSDZZNT/device0/tmp_dump/config/config_stars.json.
[FuncCache]: size:0x20000, line_size:128, way_num:16, line_num:1024, idx_num:64
             idx_lsb:7, idx_mask:0x3f, tag_lsb:13, tag_mask:0xffffffffffffffff, ofst_mask:0x7f

[TmSim]: Run in parallel worker mode, core num is: 24

[INFO] Config file [config.json] from environment variable [CAMODEL_CONFIG_PATH]. Path: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_int8_001_20260321211346_msprof_op_simulator/OPPROF_20260321211448_GDIGZPAZXJSDZZNT/device0/tmp_dump/config/config.json
[INFO] AicWrapper attach AIC 0, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 1, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 2, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 3, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 4, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 5, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 6, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 7, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 8, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 9, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 10, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 11, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 12, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 13, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 14, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 15, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 16, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 17, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 18, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 19, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 20, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 21, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 22, num_vec_core=2, num_subcore=3
[INFO] AicWrapper attach AIC 23, num_vec_core=2, num_subcore=3
[INFO] Chip 0 AIC / Scheduler / Soc periods: 200.0000 / 200.0000 / 105.0000
[INFO] chip 0 die 0 device created
>> Start ModelParsim with 16 threads for 25 thread units, mode is 0
================================================================================
>>>>                                                                        
>>>>                             " PEM MODEL "                                
>>>>             Total no. of 1 chip(s) Model Init Success!                
>>>>                                                                        
================================================================================
[INFO] Model Start Time: 2026-03-21 21:14:50
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:0 swapbuf_addr:10000000
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:1 swapbuf_addr:10000040
[DRVSTUB_LOG] driver_api.c:556 sendSwapBuf:swapbuf_base_addr:10000000
[DRVSTUB_LOG] driver_api.c:557 sendSwapBuf:sq:2 swapbuf_addr:10000080
[INFO]  Input preparation success.
[INFO]  Output preparation success.
[INFO] <ProfInit> Start profiling on kernel: RsqrtGrad_d118613c23d397fe03358ab167c61bfd_high_performance_0
2026-03-21 21:14:53 [INFO]  Extract 1359 relations from kernel
2026-03-21 21:14:53 [WARN]  Kernel missed debug_line information. If you need code call stack, please recompile kernel with -g option
2026-03-21 21:14:55 [WARN]  Code call stack is empty
2026-03-21 21:14:55 [WARN]  Lack of code info of files
2026-03-21 21:14:55 [INFO]  Core operator results run in simulator as follow:
core_name           duration_time(us)   running_time(us)    
core0.veccore0      2.8                 2.31                
[INFO]  Write output success.
[INFO] Model Stop Time: 2026-03-21 21:14:55
Model RUN TIME: 4939.32 ms
[INFO] Total tick: 26234
[INFO] Model stopped successfully.
[INFO]  Successfully generated output for 'Test_RsqrtGrad_int8_001' !
2026-03-21 21:14:58 [INFO]  Profiling running finished. All task success.
2026-03-21 21:14:58 [INFO]  Start parse dump file
2026-03-21 21:14:58 [INFO]  Profiling results saved in /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/Test_RsqrtGrad_int8_001_20260321211346_msprof_op_simulator/OPPROF_20260321211448_GDIGZPAZXJSDZZNT
2026-03-21 21:14:58 [INFO]  Profiling data parse finished.
2026-03-21 21:14:58 [INFO]  Op profiling finish. Welcome to next use.
case_name: Test_RsqrtGrad_int8_001, output_name: grad_x  compare passed
************************************************************
************************************************************
run case Test_RsqrtGrad_int8_001 result:

case_name,name,data_path,golden_path,compare_result
Test_RsqrtGrad_int8_001, y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int8_001_20260321211346/input/y.bin,, Test_RsqrtGrad_int8_001, grad_y, /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/ascendoptest/op_test/rsqrtgrad_test_rsqrtgrad_int8_001_20260321211346/input/grad_y.bin,, Test_RsqrtGrad_int8_001, grad_x, op_test/rsqrtgrad_test_rsqrtgrad_int8_001_20260321211346/output/grad_x.bin, op_test/rsqrtgrad_test_rsqrtgrad_int8_001_20260321211346/output/golden_grad_x.bin,pass
************************************************************
************************************************************
end run case Test_RsqrtGrad_int8_001
```

## 功能精度测试结果 (ST)

通过 `ascendoptest` 工具生成随机输入数据，并与原生 CPU/TBE 算子的 Golden Data 进行了严格的逐元素比对。所有 5 种核心数据类型均**一次性通过验收**，

| **用例名称**             | **数据类型** | **Shape 测试规模** | **比对结果 (Compare Result)** | **状态** |
| ------------------------ | ------------ | ------------------ | ----------------------------- | -------- |
| Test_RsqrtGrad_float_001 | float32      | `(128, 64)`        | compare passed                | ✅ Pass   |
| Test_RsqrtGrad_fp16_001  | float16      | `(128, 64)`        | compare passed                | ✅ Pass   |
| Test_RsqrtGrad_bf16_001  | bfloat16     | `(128, 64)`        | compare passed                | ✅ Pass   |
| Test_RsqrtGrad_int32_001 | int32        | `(128, 64)`        | compare passed                | ✅ Pass   |
| Test_RsqrtGrad_int8_001  | int8         | `(128, 64)`        | compare passed                | ✅ Pass   |

------

## 4. 性能分析结果 (Profiling)

### 4.1 真实 NPU 上板耗时 (msprof)

- **总耗时 (Task Duration)**：**7.900 us**
- **达标情况**：严格满足官方“**10us 以下**”的验收红线标准。核心 Vector 耗时与 TBE 官方基线基本持平，主要开销由 C++ Host 侧框架固有的 Scalar 地址推导产生

### 4.2 虚拟 NPU 指令级仿真 (TmSim)

为验证纯核心计算（Vector 指令）的极限性能，排除了 CPU 下发等系统级开销，使用 910B 仿真器（24 核并行模式）进行了精准打点测试：

| **数据类型** | **仿真总滴答数 (Total Ticks)** | **AI Core 运行耗时 (running_time)** | **AI Core 总耗时 (duration)** | **指令流水评估** |
| ------------ | ------------------------------ | ----------------------------------- | ----------------------------- | ---------------- |
| **float32**  | 27,462                         | **2.07 us**                         | 2.36 us                       | 极佳 (最优)      |
| **int32**    | 25,055                         | **2.15 us**                         | 2.32 us                       | 极佳             |
| **int8**     | 26,234                         | **2.31 us**                         | 2.80 us                       | 极佳             |
| **float16**  | 26,150                         | **2.68 us**                         | 2.86 us                       | 优异             |
| **bfloat16** | 25,981                         | **2.72 us**                         | 2.89 us                       | 优异             |

**性能结论**：AI Core 内部的核心指令执行时间均被压缩在 **2.1us ~ 2.8us** 之间。







通过AscendOpTest进行TBE测试对比

```
Device_id,Model ID,Task ID,Stream ID,Op Name,OP Type,OP State,Task Type,Task Start Time(us),Task Duration(us),Task Wait Time(us),Block Dim,Mix Block Dim,HF32 Eligible,Input Shapes,Input Data Types,Input Formats,Output Shapes,Output Data Types,Output Formats,Context ID,aicore_time(us),aic_total_cycles,aic_mac_time(us),aic_mac_ratio,aic_scalar_time(us),aic_scalar_ratio,aic_mte1_time(us),aic_mte1_ratio,aic_mte2_time(us),aic_mte2_ratio,aic_fixpipe_time(us),aic_fixpipe_ratio,aic_icache_miss_rate,aiv_time(us),aiv_total_cycles,aiv_vec_time(us),aiv_vec_ratio,aiv_scalar_time(us),aiv_scalar_ratio,aiv_mte2_time(us),aiv_mte2_ratio,aiv_mte3_time(us),aiv_mte3_ratio,aiv_icache_miss_rate,cube_utilization(%)
0,4294967295,0,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577113627.000	,4.580,0,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.729,53700,0.112,0.03,0.744,0.199,0.719,0.193,0.142,0.038,0.169,0.000
0,4294967295,1,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577122750.640	,4.220,9119.170000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.441,24777,0.033,0.01,0.654,0.19,0.789,0.229,0.143,0.041,0.193,0.000
0,4294967295,2,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577123258.020	,13.300,503.030000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,9.87,710605,0.093,0.009,3.32,0.336,0.777,0.079,0.309,0.031,0.197,0.000
0,4294967295,3,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577123472.760	,1.940,201.450000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.152,8295,0.032,0.028,0.187,0.162,0.26,0.226,0.141,0.122,0.223,0.000
0,4294967295,4,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577123616.320	,2.860,141.560000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.797,25880,0.112,0.062,0.212,0.118,0.12,0.067,0.139,0.077,0.175,0.000
0,4294967295,5,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577123742.540	,1.680,123.390000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.028,7402,0.033,0.032,0.318,0.309,0.248,0.241,0.149,0.145,0.158,0.000
0,4294967295,6,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577123856.160	,6.400,112.070000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,4.066,292772,0.086,0.021,1.791,0.44,2.136,0.525,0.29,0.071,0.006,0.000
0,4294967295,7,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577123920.860	,1.720,58.100000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.022,7358,0.032,0.032,0.207,0.202,0.25,0.244,0.14,0.137,0.164,0.000
0,4294967295,8,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577130013.440	,1.940,6091.030000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.13,8134,0.032,0.029,0.184,0.163,0.26,0.23,0.146,0.13,0.215,0.000
0,4294967295,9,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577130127.720	,2.180,112.310000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.073,15455,0.112,0.105,0.232,0.216,0.12,0.111,0.14,0.13,0.094,0.000
0,4294967295,10,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130135.320	,1.720,5.320000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.07,7703,0.033,0.031,0.343,0.321,0.258,0.241,0.141,0.132,0.16,0.000
0,4294967295,11,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577130147.060	,6.760,10.030000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.928,282851,0.085,0.022,2.765,0.704,1.093,0.278,0.228,0.058,0.003,0.000
0,4294967295,12,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130176.400	,1.800,22.740000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.046,7533,0.032,0.031,0.204,0.195,0.249,0.238,0.149,0.142,0.187,0.000
0,4294967295,13,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577130287.580	,1.720,109.200000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.025,7379,0.032,0.031,0.214,0.209,0.257,0.25,0.142,0.139,0.196,0.000
0,4294967295,14,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577130310.100	,1.580,20.780000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.77,11090,0.112,0.146,0.364,0.473,0.12,0.156,0.139,0.18,0.0,0.000
0,4294967295,15,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130311.840	,1.580,0.170000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.987,7103,0.032,0.033,0.498,0.505,0.287,0.29,0.15,0.152,0.0,0.000
0,4294967295,16,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577130339.460	,6.360,26.170000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,4.721,339883,0.085,0.018,3.257,0.69,1.652,0.35,0.209,0.044,0.002,0.000
0,4294967295,17,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130345.980	,1.340,0.140000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.726,5227,0.032,0.044,0.274,0.378,0.25,0.345,0.14,0.192,0.0,0.000
0,4294967295,18,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577130401.120	,1.580,53.660000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.908,6541,0.032,0.035,0.433,0.476,0.261,0.287,0.148,0.163,0.0,0.000
0,4294967295,19,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577130423.180	,1.480,20.670000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.731,10525,0.112,0.154,0.335,0.458,0.119,0.163,0.14,0.192,0.0,0.000
0,4294967295,20,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130424.820	,1.460,0.020000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.86,6194,0.032,0.037,0.424,0.493,0.241,0.281,0.141,0.164,0.0,0.000
0,4294967295,21,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577130459.600	,5.460,33.290000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.247,233800,0.084,0.026,1.668,0.514,1.545,0.476,0.203,0.062,0.0,0.000
0,4294967295,22,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130465.220	,1.420,0.290000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.741,5338,0.032,0.043,0.276,0.372,0.249,0.336,0.148,0.2,0.0,0.000
0,4294967295,23,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577130506.580	,1.340,39.830000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.724,5210,0.032,0.045,0.265,0.366,0.257,0.355,0.142,0.197,0.0,0.000
0,4294967295,24,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577130528.080	,1.540,20.160000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.768,11055,0.112,0.146,0.363,0.472,0.12,0.156,0.138,0.18,0.0,0.000
0,4294967295,25,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130529.920	,1.400,0.460000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.84,6047,0.032,0.038,0.391,0.466,0.246,0.293,0.15,0.179,0.0,0.000
0,4294967295,26,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577130546.940	,6.040,15.600000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.679,264923,0.084,0.023,1.903,0.517,1.742,0.473,0.204,0.055,0.0,0.000
0,4294967295,27,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130563.920	,1.360,10.960000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.748,5389,0.032,0.043,0.296,0.395,0.251,0.335,0.14,0.187,0.0,0.000
0,4294967295,28,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577130603.460	,1.380,38.140000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.733,5274,0.032,0.044,0.258,0.353,0.26,0.355,0.147,0.2,0.0,0.000
0,4294967295,29,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577130617.400	,1.420,12.620000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.709,10210,0.112,0.158,0.312,0.441,0.12,0.169,0.14,0.198,0.0,0.000
0,4294967295,30,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130638.480	,1.520,19.580000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.912,6565,0.032,0.035,0.456,0.5,0.261,0.286,0.141,0.155,0.0,0.000
0,4294967295,31,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577130641.040	,6.200,0.980000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.769,271389,0.084,0.022,1.736,0.461,2.006,0.532,0.197,0.052,0.0,0.000
0,4294967295,32,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130664.840	,1.420,17.550000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.756,5445,0.032,0.043,0.292,0.385,0.248,0.328,0.148,0.196,0.0,0.000
0,4294967295,33,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577130700.940	,1.340,34.830000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.742,5341,0.032,0.043,0.283,0.381,0.258,0.348,0.141,0.19,0.0,0.000
0,4294967295,34,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577130722.140	,1.620,19.910000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.799,11505,0.112,0.14,0.394,0.493,0.12,0.15,0.138,0.173,0.0,0.000
0,4294967295,35,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130739.480	,1.540,15.630000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.935,6730,0.032,0.034,0.46,0.492,0.273,0.292,0.149,0.16,0.0,0.000
0,4294967295,36,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577130741.640	,5.880,0.710000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.636,261816,0.084,0.023,1.717,0.472,1.808,0.497,0.28,0.077,0.0,0.000
0,4294967295,37,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130754.600	,1.380,6.870000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.754,5432,0.032,0.043,0.303,0.401,0.25,0.331,0.14,0.186,0.0,0.000
0,4294967295,38,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577130783.480	,1.460,27.620000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.772,5555,0.032,0.042,0.297,0.385,0.26,0.337,0.147,0.191,0.0,0.000
0,4294967295,39,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577130879.680	,1.500,94.790000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.746,10740,0.112,0.15,0.35,0.469,0.12,0.161,0.14,0.187,0.0,0.000
0,4294967295,40,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130881.520	,1.480,0.250000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.884,6364,0.032,0.036,0.434,0.492,0.255,0.288,0.141,0.159,0.0,0.000
0,4294967295,41,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577130900.900	,6.140,18.020000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.913,281757,0.084,0.022,1.739,0.444,2.099,0.536,0.244,0.062,0.0,0.000
0,4294967295,42,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130915.840	,1.420,8.610000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.765,5509,0.032,0.042,0.3,0.392,0.249,0.325,0.148,0.194,0.0,0.000
0,4294967295,43,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577130925.300	,1.380,8.080000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.777,5591,0.032,0.041,0.317,0.409,0.258,0.332,0.141,0.182,0.0,0.000
0,4294967295,44,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577130935.040	,1.560,8.370000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.763,10987,0.112,0.147,0.358,0.469,0.12,0.157,0.138,0.181,0.0,0.000
0,4294967295,45,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130957.920	,1.540,21.440000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.943,6793,0.032,0.034,0.471,0.5,0.27,0.286,0.15,0.159,0.0,0.000
0,4294967295,46,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577130960.040	,6.820,0.460000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.945,284023,0.084,0.021,2.688,0.681,1.179,0.299,0.247,0.063,0.0,0.000
0,4294967295,47,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577130979.780	,1.380,12.930000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.749,5390,0.032,0.043,0.297,0.396,0.25,0.334,0.14,0.186,0.0,0.000
0,4294967295,48,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577130992.000	,1.440,10.870000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.758,5461,0.032,0.042,0.283,0.374,0.26,0.343,0.147,0.194,0.0,0.000
0,4294967295,49,47,aclnnRsqrt_RsqrtAiCore_Rsqrt,Rsqrt,dynamic,AI_VECTOR_CORE,1774099577131534.360	,1.520,540.810000,8,0,NO,"""128,64""",FLOAT16,ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.776,11173,0.112,0.145,0.38,0.489,0.12,0.154,0.14,0.18,0.0,0.000
0,4294967295,50,47,aclnnMuls_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577131748.560	,1.520,212.730000,4,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.9,6480,0.032,0.036,0.448,0.498,0.257,0.286,0.141,0.157,0.0,0.000
0,4294967295,51,47,aclnnPowTensorScalar_PowsAiCore_Pows,Pows,dynamic,AI_VECTOR_CORE,1774099577131750.120	,6.060,0.000000,40,0,NO,"""128,64;""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.693,265906,0.084,0.023,1.773,0.48,1.887,0.511,0.202,0.055,0.0,0.000
0,4294967295,52,47,aclnnMul_MulAiCore_Mul,Mul,dynamic,AI_VECTOR_CORE,1774099577131765.680	,1.400,9.690000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.738,5312,0.032,0.044,0.272,0.368,0.249,0.338,0.149,0.201,0.0,0.000
0,4294967295,53,47,aclnnAdd_AddAiCore_Add,Add,dynamic,AI_VECTOR_CORE,1774099577131817.080	,1.340,49.850000,4,0,NO,"""128,64;128,64""",FLOAT16;FLOAT16,ND;ND,"""128,64""",FLOAT16,ND,N/A,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.72,5182,0.032,0.045,0.261,0.362,0.258,0.358,0.142,0.197,0.0,0.000

```

抛开前几次有启动开销的“预热”数据，直接看稳定运行的中间阶段（比如 Task 24 到 Task 27）：

- `aclnnRsqrt` (Task 24) = **1.540 us**
- `aclnnMuls` (Task 25) = **1.400 us**
- `aclnnPowTensorScalar` (Task 26) = **6.040 us**
- `aclnnMul` (Task 27) = **1.360 us**

**TBE基线总耗时**：1.54 + 1.40 + 6.04 + 1.36 = **10.34 us**，**AscendC硬件总耗时 (Task Duration)**：**7.900 us**，因此Ascend C性能更优







### UT测试结果

#### Host侧

```
2026-03-21 22:14:14] [----------] 1 test from RsqrtGradTiling
[2026-03-21 22:14:14] RsqrtGradTiling SetUp
[2026-03-21 22:14:14] [ RUN      ] RsqrtGradTiling.ascend9101_test_tiling_fp16_004
[2026-03-21 22:14:14] [INFO] GE(15257,math_op_host_ut):2026-03-21-22:14:14.843.283 [op_context_builder_impl.cc:103]15257 CreateComputeNodeInfoImpl:Node RsqrtGrad, compute_node_info attr_size 48, outputs_ins_info_size:48, offset:608, total_size:712.
[2026-03-21 22:14:14] [       OK ] RsqrtGradTiling.ascend9101_test_tiling_fp16_004 (1 ms)
[2026-03-21 22:14:14] RsqrtGradTiling TearDown 
[2026-03-21 22:14:14] [----------] 1 test from RsqrtGradTiling (1 ms total)
[2026-03-21 22:14:14] 
[2026-03-21 22:14:14] [----------] 1 test from RsqrtGradInfershapeTest
[2026-03-21 22:14:14] RsqrtGradInfershape SetUp
[2026-03-21 22:14:14] [ RUN      ] RsqrtGradInfershapeTest.rsqrt_grad_infershape_test_float
[2026-03-21 22:14:14] [INFO] GE(15257,math_op_host_ut):2026-03-21-22:14:14.844.348 [op_context_builder_impl.cc:103]15257 CreateComputeNodeInfoImpl:Node RsqrtGrad, compute_node_info attr_size 48, outputs_ins_info_size:48, offset:608, total_size:712.
[2026-03-21 22:14:14] [       OK ] RsqrtGradInfershapeTest.rsqrt_grad_infershape_test_float (0 ms)
[2026-03-21 22:14:14] RsqrtGradInfershape TearDown
[2026-03-21 22:14:14] [----------] 1 test from RsqrtGradInfershapeTest (0 ms total)
[2026-03-21 22:14:14] 
[2026-03-21 22:14:14] [----------] Global test environment tear-down
[2026-03-21 22:14:14] Global Environment TearDown
[2026-03-21 22:14:14] [==========] 2 tests from 2 test suites ran. (15 ms total)
[2026-03-21 22:14:14] [  PASSED  ] 2 tests.
[2026-03-21 22:14:14] [INFO] GE(15257,math_op_host_ut):2026-03-21-22:14:14.845.459 [operator_factory_impl.cc:31]15257 ReleaseOpsRegInfo:Release ops proto reg info success.
[2026-03-21 22:14:14] [INFO] GE(15257,math_op_host_ut):2026-03-21-22:14:14.845.481 [op_impl_registry_holder_manager.cc:30]15257 CloseHandle:start close handle, handle[0xaaaaf5bf7340].
[2026-03-21 22:14:14] libgcov profiling error:/mnt/workspace/gitCode/Mrcccuuus/ops-math/build/experimental/math/rsqrt_grad/CMakeFiles/ophost_math_tiling_obj.dir/op_host/rsqrt_grad_tiling.cpp.gcda:overwriting an existing profile data with a different timestamp
[2026-03-21 22:14:14] libgcov profiling error:/mnt/workspace/gitCode/Mrcccuuus/ops-math/build/experimental/math/rsqrt_grad/CMakeFiles/ophost_math_infer_obj.dir/op_host/rsqrt_grad_infershape.cpp.gcda:overwriting an existing profile data with a different timestamp
[2026-03-21 22:14:14] libgcov profiling error:/mnt/workspace/gitCode/Mrcccuuus/ops-math/build/experimental/math/rsqrt_grad/CMakeFiles/math_op_tiling_ut_cases_obj.dir/tests/ut/op_host/test_rsqrt_grad_tiling.cpp.gcda:overwriting an existing profile data with a different timestamp
[2026-03-21 22:14:14] [100%] Built target math_op_host_ut
```

测试通过

#### Kernel侧

```
[2026-03-21 22:16:03] [INFO] GE(16527,math_op_kernel_ut_ascend910B1):2026-03-21-22:16:03.238.473 [operator_factory_impl.cc:31]16562 ReleaseOpsRegInfo:Release ops proto reg info success.
[2026-03-21 22:16:03] [INFO] GE(16527,math_op_kernel_ut_ascend910B1):2026-03-21-22:16:03.238.522 [op_impl_registry_holder_manager.cc:30]16562 CloseHandle:start close handle, handle[0xaaaae4cfbfd0].
[2026-03-21 22:16:03] [TmSim]: Run in serial mode.
[2026-03-21 22:16:03] [SUCCESS][CORE_0][pid 16562] exit success!
[2026-03-21 22:16:03] PASSED!
[2026-03-21 22:16:03] compare result: True
[2026-03-21 22:16:03] [       OK ] RsqrtGradTest.test_case_float_1 (910 ms)
[2026-03-21 22:16:03] rsqrt_grad_test TearDown
[2026-03-21 22:16:03] [----------] 1 test from RsqrtGradTest (910 ms total)
[2026-03-21 22:16:03] 
[2026-03-21 22:16:03] [----------] Global test environment tear-down
[2026-03-21 22:16:03] Global Environment TearDown
[2026-03-21 22:16:03] [==========] 1 test from 1 test suite ran. (947 ms total)
[2026-03-21 22:16:03] [  PASSED  ] 1 test.
[2026-03-21 22:16:03] [INFO] GE(16527,math_op_kernel_ut_ascend910B1):2026-03-21-22:16:03.475.555 [operator_factory_impl.cc:31]16527 ReleaseOpsRegInfo:Release ops proto reg info success.
[2026-03-21 22:16:03] [INFO] GE(16527,math_op_kernel_ut_ascend910B1):2026-03-21-22:16:03.475.591 [op_impl_registry_holder_manager.cc:30]16527 CloseHandle:start close handle, handle[0xaaaae4cfbfd0].
[2026-03-21 22:16:03] [100%] Built target math_op_kernel_ut_ascend910B1
[2026-03-21 22:16:03] [100%] Built target math_op_kernel_ut
```

测试通过



#### Aclnn调用

```
developer@hdspace-32g-outer-106:.../math/rsqrt_grad/examples$ bash run.sh 
-- The C compiler identification is GNU 9.4.0
-- The CXX compiler identification is GNU 9.4.0
-- Detecting C compiler ABI info
-- Detecting C compiler ABI info - done
-- Check for working C compiler: /usr/bin/cc - skipped
-- Detecting C compile features
-- Detecting C compile features - done
-- Detecting CXX compiler ABI info
-- Detecting CXX compiler ABI info - done
-- Check for working CXX compiler: /usr/bin/g++ - skipped
-- Detecting CXX compile features
-- Detecting CXX compile features - done
-- Configuring done
-- Generating done
-- Build files have been written to: /mnt/workspace/gitCode/Mrcccuuus/ops-math/experimental/math/rsqrt_grad/examples/build
[ 50%] Building CXX object CMakeFiles/test_aclnn_rsqrt_grad.dir/test_aclnn_rsqrt_grad.cpp.o
[100%] Linking CXX executable bin/test_aclnn_rsqrt_grad
[100%] Built target test_aclnn_rsqrt_grad
aclnnRsqrtGrad result[0] is: -0.108032
aclnnRsqrtGrad result[1] is: -0.216064
aclnnRsqrtGrad result[2] is: -0.324219
aclnnRsqrtGrad result[3] is: -0.432129

```

###  输入数据 (Input)

从你的代码中可以看出，这批数据的长度是 4：

- **反向传入的梯度 `grad_y` (对应 `gradOutputHostData`)**：

  `[1.0, 2.0, 3.0, 4.0]`

- **前向计算的输出 `y` (对应 `rsqrtOutputHostData`)**：

  `[0.6, 0.6, 0.6, 0.6]`

###  计算过程 (Step-by-Step)

因为你的 $y$ 都是固定的 `0.6`，我们可以先把常数项算出来：

- $y^3 = 0.6 \times 0.6 \times 0.6 = 0.216$
- 乘以 $-0.5$ 系数：$-0.5 \times 0.216 = -0.108$

所以，针对这组特定的输入，公式简化为了：$grad\_x = -0.108 \cdot grad\_y$

接下来就是对 4 个元素分别相乘：

- 第 1 个元素：$-0.108 \times 1.0 = \mathbf{-0.108}$

- 第 2 个元素：$-0.108 \times 2.0 = \mathbf{-0.216}$

- 第 3 个元素：$-0.108 \times 3.0 = \mathbf{-0.324}$

- 第 4 个元素：$-0.108 \times 4.0 = \mathbf{-0.432}$

  测试通过