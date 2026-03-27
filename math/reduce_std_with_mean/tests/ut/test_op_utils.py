from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parents[1]
LOCAL_TESTS_DIR = ROOT_DIR / "tests" / "local"
if str(LOCAL_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_TESTS_DIR))

from common.reduce_std_with_mean_test_utils import (
    CASE_LIST,
    DEFAULT_GRAPH_CASES,
    DEFAULT_PROFILE_CASES,
    CASE_MAP,
    builtin_graph_is_supported,
    canonicalize_dims,
    random_dynamic_cases,
    resolve_call_modes,
)


class TestReduceStdWithMeanOpUtils(unittest.TestCase):
    def test_canonicalize_dims_handles_negative_unsorted_and_duplicate_values(self):
        self.assertEqual(canonicalize_dims(4, (3, -3, 3, 1)), [1, 3])
        self.assertEqual(canonicalize_dims(6, (-1, -6, 5, 0, 5)), [0, 5])

    def test_resolve_call_modes_supports_both_alias_and_dedup(self):
        self.assertEqual(resolve_call_modes("both"), ["pybind", "torch_ops"])
        self.assertEqual(resolve_call_modes("torchops,pybind,torch_ops"), ["torch_ops", "pybind"])
        self.assertEqual(resolve_call_modes("", default=("pybind", "torch_ops")), ["pybind", "torch_ops"])

    def test_random_dynamic_cases_cover_multiple_rank_dtype_and_dim_patterns(self):
        cases = random_dynamic_cases(24, 20260326)
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({case.name for case in cases}), 24)
        self.assertTrue({1, 2, 3, 4, 5, 6}.issubset({len(case.shape) for case in cases}))
        self.assertEqual({torch.float16, torch.float32, torch.bfloat16}, {case.dtype for case in cases})
        self.assertTrue(any(len(case.dim) == 0 for case in cases))
        self.assertTrue(any(any(dim < 0 for dim in case.dim) for case in cases if case.dim))
        self.assertTrue(any(len(case.dim) != len(set(case.dim)) for case in cases if case.dim))
        self.assertTrue(any(case.invert for case in cases))
        self.assertTrue(any(case.keepdim for case in cases))

    def test_default_graph_cases_are_subset_of_static_cases(self):
        case_names = {case.name for case in CASE_LIST}
        self.assertTrue(DEFAULT_GRAPH_CASES)
        self.assertTrue(set(DEFAULT_GRAPH_CASES).issubset(case_names))

    def test_default_profile_cases_are_subset_of_static_cases(self):
        case_names = {case.name for case in CASE_LIST}
        self.assertTrue(DEFAULT_PROFILE_CASES)
        self.assertTrue(set(DEFAULT_PROFILE_CASES).issubset(case_names))
        self.assertGreaterEqual(len(DEFAULT_PROFILE_CASES), 12)
        self.assertIn("case20", DEFAULT_PROFILE_CASES)
        self.assertIn("case24", DEFAULT_PROFILE_CASES)

    def test_builtin_graph_support_detection_handles_reduce_equals_correction(self):
        self.assertFalse(builtin_graph_is_supported(CASE_MAP["case13"]))
        self.assertTrue(builtin_graph_is_supported(CASE_MAP["case20"]))
        self.assertTrue(builtin_graph_is_supported(CASE_MAP["case24"]))


if __name__ == "__main__":
    unittest.main()
