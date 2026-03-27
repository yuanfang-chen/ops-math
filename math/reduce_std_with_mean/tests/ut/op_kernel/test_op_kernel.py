from __future__ import annotations

import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parents[2]
LOCAL_TESTS_DIR = ROOT_DIR / "tests" / "local"
if str(LOCAL_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_TESTS_DIR))

from common.reduce_std_with_mean_test_utils import BUILD_OUT_DIR


class TestReduceStdWithMeanOpKernel(unittest.TestCase):
    def setUp(self) -> None:
        self.kernel_file = ROOT_DIR / "op_kernel" / "reduce_std_with_mean.cpp"
        self.tiling_file = ROOT_DIR / "op_host" / "reduce_std_with_mean_tiling.h"

    def test_kernel_source_has_expected_entry_and_fast_path(self):
        source = self.kernel_file.read_text(encoding="utf-8")
        self.assertIn('extern "C" __global__ __aicore__ void reduce_std_with_mean', source)
        self.assertIn("ProcessContiguous", source)
        self.assertIn("ProcessPrefix", source)
        self.assertIn("ProcessMiddleContiguous", source)
        self.assertIn("ProcessGenericTail", source)
        self.assertIn("ProcessGenericTailSmallGrouped", source)
        self.assertIn("ProcessGeneric", source)
        self.assertIn("RoundToBf16RneFloat", source)
        self.assertIn("PipeBarrier<PIPE_ALL>()", source)
        self.assertIn("DataCopyPad", source)
        self.assertIn("bulk > 0U", source)
        self.assertIn("done = bulk", source)
        self.assertIn("CanProcessGenericTailSmallGrouped", source)
        self.assertIn("middleSmallWorkspace", source)
        self.assertIn("for (uint32_t phase = 0U; phase < coreNum; ++phase)", source)
        self.assertIn("SyncAll()", source)
        self.assertIn("KERNEL_TYPE_MIX_AIV_1_0", source)

    def test_kernel_source_contains_vector_reduce_primitives(self):
        source = self.kernel_file.read_text(encoding="utf-8")
        self.assertIn("ReduceSum<float>", source)
        self.assertIn("Cast(calc0, xLocal", source)
        self.assertIn("Mul(calc1, calc0, calc0", source)
        self.assertIn("Rsqrt(calc1, calc0, 1)", source)
        self.assertIn("Sqrt(calc1, calc0, 1)", source)

    def test_tiling_header_contains_required_fields(self):
        header = self.tiling_file.read_text(encoding="utf-8")
        self.assertIn("TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);", header)
        self.assertIn("TILING_DATA_FIELD_DEF(uint64_t, outputElems);", header)
        self.assertIn("TILING_DATA_FIELD_DEF(uint64_t, reduceElems);", header)
        self.assertIn("TILING_DATA_FIELD_DEF(uint32_t, isReducePrefix);", header)
        self.assertIn("TILING_DATA_FIELD_DEF(uint32_t, isReduceMiddleContiguous);", header)
        self.assertIn("TILING_DATA_FIELD_DEF(uint64_t, outerElems);", header)
        self.assertIn("TILING_DATA_FIELD_DEF(uint64_t, innerElems);", header)
        self.assertIn("TILING_DATA_FIELD_DEF(uint32_t, middleSmallWorkspace);", header)
        self.assertIn("TILING_DATA_FIELD_DEF(uint64_t, workspaceStrideElems);", header)
        self.assertIn("TILING_DATA_FIELD_DEF(uint64_t, workspaceTotalElems);", header)
        self.assertIn("TILING_DATA_FIELD_DEF_ARR(uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS, reduceStride);", header)

    def test_build_outputs_contain_kernel_artifacts(self):
        self.assertTrue(BUILD_OUT_DIR.exists(), f"未找到构建目录: {BUILD_OUT_DIR}")
        object_files = list(BUILD_OUT_DIR.rglob("reduce_std_with_mean.cpp.o"))
        self.assertTrue(object_files, "未找到 reduce_std_with_mean.cpp.o，说明 kernel 尚未完成编译")
        binary_objects = list((BUILD_OUT_DIR / "op_kernel" / "kernel" / "library").glob("*reduce_std_with_mean_custom*.o"))
        self.assertTrue(binary_objects, "未找到 kernel binary 目标文件")


if __name__ == "__main__":
    unittest.main()
