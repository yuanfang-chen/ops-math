from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parents[2]
LOCAL_TESTS_DIR = ROOT_DIR / "tests" / "local"
if str(LOCAL_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_TESTS_DIR))

from common.reduce_std_with_mean_test_utils import infer_output_shape


class TestReduceStdWithMeanOpHost(unittest.TestCase):
    def setUp(self) -> None:
        self.host_file = ROOT_DIR / "op_host" / "reduce_std_with_mean.cpp"
        self.graph_proto_file = ROOT_DIR / "op_graph" / "reduce_std_with_mean_proto.h"
        self.graph_infer_file = ROOT_DIR / "op_graph" / "reduce_std_with_mean_graph_infer.cpp"
        self.json_file = ROOT_DIR / "build_backend" / "spec" / "ReduceStdWithMean.json"

    def test_proto_json_matches_official_signature(self):
        data = json.loads(self.json_file.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 1)
        op = data[0]
        self.assertEqual(op["op"], "ReduceStdWithMeanCustom")
        self.assertEqual(op["input_desc"][0]["name"], "x")
        self.assertEqual(op["input_desc"][1]["name"], "mean")
        self.assertEqual(op["output_desc"][0]["name"], "y")
        self.assertEqual([attr["name"] for attr in op["attr"]], ["dim", "unbiased", "keepdim", "invert", "epsilon", "correction"])
        self.assertEqual(set(op["input_desc"][0]["type"]), {"fp16", "float", "bfloat16"})
        self.assertEqual(set(op["output_desc"][0]["format"]), {"ND", "NCHW", "NHWC"})

    def test_host_source_contains_route_and_core_logic(self):
        source = self.host_file.read_text(encoding="utf-8")
        self.assertIn("NormalizeDims", source)
        self.assertIn("IsReduceSuffix", source)
        self.assertIn("IsReducePrefix", source)
        self.assertIn("IsReduceContiguousInterval", source)
        self.assertIn("GetCoreNumAiv", source)
        self.assertIn("GetCoreNumAic", source)
        self.assertIn("REDUCE_STD_WITH_MEAN_FORCE_MAX_CORE", source)
        self.assertIn("forceMaxCoreApplied", source)
        self.assertIn("cacheLineElems", source)
        self.assertIn("middleSmallWorkspace", source)
        self.assertIn("workspaceStrideElems", source)
        self.assertIn("workspaceTotalElems", source)
        self.assertIn("SetOutputShape", source)
        self.assertIn("context->GetWorkspaceSizes(1)", source)
        self.assertIn("workspaceSize[0] = 0;", source)
        self.assertIn("TILING_KEY_CONTIGUOUS_STREAM", source)
        self.assertIn("invDenom", source)

    def test_graph_mode_files_exist_and_match_signature(self):
        proto = self.graph_proto_file.read_text(encoding="utf-8")
        infer = self.graph_infer_file.read_text(encoding="utf-8")

        self.assertIn("REG_OP(ReduceStdWithMeanCustom)", proto)
        self.assertIn(".INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))", proto)
        self.assertIn(".INPUT(mean, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))", proto)
        self.assertIn(".OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))", proto)
        self.assertIn(".ATTR(dim, ListInt, {})", proto)
        self.assertIn(".ATTR(unbiased, Bool, true)", proto)
        self.assertIn(".ATTR(keepdim, Bool, false)", proto)
        self.assertIn(".ATTR(invert, Bool, false)", proto)
        self.assertIn(".ATTR(epsilon, Float, 0.001)", proto)
        self.assertIn(".ATTR(correction, Int, 1)", proto)
        self.assertIn(".OP_END_FACTORY_REG(ReduceStdWithMeanCustom)", proto)

        self.assertIn("IMPL_OP(ReduceStdWithMeanCustom)", infer)
        self.assertIn("GetInputDataType(0)", infer)
        self.assertIn("SetOutputDataType(0, xDataType)", infer)

    def test_python_shape_reference_matches_semantics(self):
        self.assertEqual(infer_output_shape((2, 3), (1,), False), (2,))
        self.assertEqual(infer_output_shape((2, 3), (0,), True), (1, 3))
        self.assertEqual(infer_output_shape((2, 3, 4), (-1,), False), (2, 3))
        self.assertEqual(infer_output_shape((2, 3, 4), (0, 2), True), (1, 3, 1))
        self.assertEqual(infer_output_shape((2, 3, 4), tuple(), False), tuple())
        self.assertEqual(infer_output_shape((2, 3, 4, 5), (3, -3, 3, 1), False), (2, 4))
        self.assertEqual(infer_output_shape((513,), (0,), True), (1,))


if __name__ == "__main__":
    unittest.main()
