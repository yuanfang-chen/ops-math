import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension

import torch_npu
from torch_npu.utils.cpp_extension import NpuExtension

PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))

ext_modules = [
    NpuExtension(
        name="custom_ops_lib",
        sources=["./extension/custom_op.cpp"],
        extra_compile_args=[
            "-I" + os.path.join(PYTORCH_NPU_INSTALL_PATH, "include/third_party/acl/inc"),
        ],
    )
]

setup(
    name="custom_ops",
    version="1.0",
    keywords="reduce_std_with_mean",
    ext_modules=ext_modules,
    packages=find_packages(),
    cmdclass={"build_ext": BuildExtension},
)

