from __future__ import annotations

import py_compile
import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parents[2]
LOCAL_TESTS_DIR = ROOT_DIR / "tests" / "local"
if str(LOCAL_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_TESTS_DIR))

from common.reduce_std_with_mean_test_utils import BUILD_OUT_DIR


class TestReduceStdWithMeanOpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.extension_file = ROOT_DIR / "tests" / "local" / "extension" / "custom_op.cpp"
        self.eager_file = ROOT_DIR / "tests" / "local" / "test_op.py"
        self.graph_file = ROOT_DIR / "tests" / "local" / "test_graph.py"
        self.profile_file = ROOT_DIR / "tests" / "local" / "profile_suite.py"
        self.utils_file = ROOT_DIR / "tests" / "local" / "common" / "reduce_std_with_mean_test_utils.py"

    def test_autogen_aclnn_files_exist(self):
        autogen_dir = BUILD_OUT_DIR / "autogen"
        header = autogen_dir / "aclnn_reduce_std_with_mean_custom.h"
        source = autogen_dir / "aclnn_reduce_std_with_mean_custom.cpp"
        self.assertTrue(header.exists(), f"未生成 {header}")
        self.assertTrue(source.exists(), f"未生成 {source}")
        header_text = header.read_text(encoding="utf-8")
        self.assertIn("aclnnReduceStdWithMeanCustom", header_text)
        self.assertIn("aclnnReduceStdWithMeanCustomGetWorkspaceSize", header_text)

    def test_build_outputs_contain_op_api_artifacts(self):
        header = BUILD_OUT_DIR / "op_api" / "include" / "aclnn_reduce_std_with_mean_custom.h"
        library = BUILD_OUT_DIR / "op_api" / "lib" / "libcust_opapi.so"
        self.assertTrue(header.exists(), f"未找到 {header}")
        self.assertTrue(library.exists(), f"未找到 {library}")

    def test_extension_wrapper_uses_generated_symbol(self):
        source = self.extension_file.read_text(encoding="utf-8")
        self.assertIn("EXEC_NPU_CMD(aclnnReduceStdWithMeanCustom", source)
        self.assertIn("TORCH_LIBRARY(reduce_std_with_mean_ops, m)", source)
        self.assertIn("当前测试脚手架阶段仅支持 mean 与 x 同 shape", source)

    def test_runtime_scripts_cover_dual_eager_and_graph_paths(self):
        eager_source = self.eager_file.read_text(encoding="utf-8")
        graph_source = self.graph_file.read_text(encoding="utf-8")
        utils_source = self.utils_file.read_text(encoding="utf-8")
        self.assertIn('EAGER_CALL_MODES', eager_source)
        self.assertIn('DYNAMIC_CALL_MODES', eager_source)
        self.assertIn('DEFAULT_GRAPH_CASES', graph_source)
        self.assertIn('torch.ops.reduce_std_with_mean_ops.reduce_std_with_mean', utils_source)
        self.assertIn('torch.ops.reduce_std_with_mean_graph.builtin', utils_source)

    def test_runtime_python_scripts_have_valid_syntax(self):
        py_compile.compile(str(self.eager_file), doraise=True)
        py_compile.compile(str(self.graph_file), doraise=True)
        py_compile.compile(str(self.profile_file), doraise=True)


if __name__ == "__main__":
    unittest.main()
