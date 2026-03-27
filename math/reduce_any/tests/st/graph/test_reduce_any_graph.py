from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    root_dir = Path(__file__).resolve().parents[3]
    vendor_root = "/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize"
    vendor_opapi = f"{vendor_root}/op_api/lib"
    os.environ["LD_LIBRARY_PATH"] = f"{vendor_opapi}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = f"{vendor_root}:{os.environ.get('ASCEND_CUSTOM_OPP_PATH', '')}"
    script = root_dir / "Tests" / "test_graph.py"
    args = sys.argv[1:] if len(sys.argv) > 1 else ["all"]
    sys.argv = [str(script), *args]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
