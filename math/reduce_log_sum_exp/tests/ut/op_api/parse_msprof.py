# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
import csv
import statistics
from pathlib import Path


def find_latest_summary(search_root: Path) -> Path:
    summary_files = sorted(
        search_root.glob("PROF_*/mindstudio_profiler_output/op_summary*.csv"),
        key=lambda p: p.stat().st_mtime,
    )
    if not summary_files:
        raise FileNotFoundError(f"在 {search_root} 下未找到 op_summary*.csv")
    return summary_files[-1]


def as_float(value: str) -> float:
    text = (value or "").strip().replace("\t", "")
    if not text or text == "N/A":
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="解析 msprof 生成的 ReduceLogSumExp 摘要")
    parser.add_argument("--search-root", default=".", help="搜索 PROF_* 的目录")
    parser.add_argument("--prof-dir", default="", help="直接指定 PROF_* 目录")
    parser.add_argument("--op-name", default="ReduceLogSumExp", help="待筛选的算子名关键字")
    args = parser.parse_args()

    if args.prof_dir:
        prof_dir = Path(args.prof_dir).resolve()
        summary_candidates = sorted(
            prof_dir.glob("mindstudio_profiler_output/op_summary*.csv"),
            key=lambda p: p.stat().st_mtime,
        )
        if not summary_candidates:
            summary_candidates = sorted(
                prof_dir.rglob("op_summary*.csv"),
                key=lambda p: p.stat().st_mtime,
            )
        if not summary_candidates:
            raise FileNotFoundError(f"在 {prof_dir} 下未找到 op_summary*.csv")
        summary_file = summary_candidates[-1]
    else:
        summary_file = find_latest_summary(Path(args.search_root).resolve())

    rows = []
    with summary_file.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            op_name = (row.get("Op Name") or "").strip()
            if args.op_name not in op_name:
                continue
            rows.append(
                {
                    "op_name": op_name,
                    "dur": as_float(row.get("Task Duration(us)") or ""),
                    "aiv": as_float(row.get("aiv_time(us)") or ""),
                    "aic": as_float(row.get("aicore_time(us)") or ""),
                    "aiv_vec": as_float(row.get("aiv_vec_time(us)") or ""),
                    "aiv_scalar": as_float(row.get("aiv_scalar_time(us)") or ""),
                    "aiv_mte2": as_float(row.get("aiv_mte2_time(us)") or ""),
                    "aic_scalar": as_float(row.get("aic_scalar_time(us)") or ""),
                    "aic_fixpipe": as_float(row.get("aic_fixpipe_time(us)") or ""),
                    "shape": (row.get("Input Shapes") or "").strip(),
                    "block_dim": (row.get("Block Dim") or "").strip(),
                    "mix_block_dim": (row.get("Mix Block Dim") or "").strip(),
                }
            )

    if not rows:
        raise RuntimeError(f"{summary_file} 中未找到算子 {args.op_name}")

    durations = sorted(item["dur"] for item in rows)
    best = min(rows, key=lambda item: item["dur"])
    avg = sum(durations) / len(durations)
    median = statistics.median(durations)

    print(f"[PROF] summary={summary_file}")
    print(
        f"[PROF] count={len(rows)} min={durations[0]:.3f}us max={durations[-1]:.3f}us "
        f"avg={avg:.3f}us median={median:.3f}us"
    )
    print(
        "[PROF] best_record:",
        f"op={best['op_name']}",
        f"dur={best['dur']:.3f}us",
        f"aiv={best['aiv']:.3f}us",
        f"aiv_vec={best['aiv_vec']:.3f}us",
        f"aiv_scalar={best['aiv_scalar']:.3f}us",
        f"aiv_mte2={best['aiv_mte2']:.3f}us",
        f"aicore={best['aic']:.3f}us",
        f"aic_scalar={best['aic_scalar']:.3f}us",
        f"aic_fixpipe={best['aic_fixpipe']:.3f}us",
        f"block/mix={best['block_dim']}/{best['mix_block_dim']}",
        f"shape={best['shape']}",
    )


if __name__ == "__main__":
    main()
