from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common.reduce_std_with_mean_test_utils import CASE_MAP, DEFAULT_GRAPH_CASES, ensure_graph_components, run_graph_correctness


GRAPH_CASES = DEFAULT_GRAPH_CASES


def main() -> None:
    ensure_graph_components()

    if len(sys.argv) < 2:
        selected = [CASE_MAP[name] for name in GRAPH_CASES]
    else:
        arg = str(sys.argv[1]).strip().lower()
        if arg in ("all", "graph"):
            selected = [CASE_MAP[name] for name in GRAPH_CASES]
        elif arg.startswith("case"):
            selected = [CASE_MAP[arg]]
        else:
            selected = [CASE_MAP[f"case{int(arg)}"]]

    for case in selected:
        print(f"\n[Graph] {case.name}: shape={case.shape}, dim={list(case.dim)}")
        run_graph_correctness(case)
        print(f"{case.name} graph 模式正确性通过")


if __name__ == "__main__":
    main()
