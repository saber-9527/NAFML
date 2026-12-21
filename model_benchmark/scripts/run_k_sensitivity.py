"""
Phase 1 — Top-K sensitivity driver.

Runs the frozen benchmark at K = 30 / 60 / 120 / 240 / 480 and merges the results.

Everything except K is frozen: same rules, same feature sets, same splits
(pair_stratified_splits.json, 5 x 10, seed 42, 411 pairs), same ranking, same
clipping/scaling, same models and grids. `identity_only` is NOT re-run per K because
it has no K-dependent flux columns — its single result is carried alongside.

Each K writes its own `results/main_pair_5rep_k<K>.json`; the merged tables are

    results/k_sensitivity.csv          per rule x feature_set x model x K metrics
    results/k_sensitivity.json         the same plus per-pair scores per K
    results/K_SENSITIVITY_SUMMARY.md   written by make_k_summary.py

This is a ROBUSTNESS analysis. It does not re-select the main experiment's K.

Run:  python run_k_sensitivity.py --jobs -1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
RESULTS = BENCH / "results"
PY = sys.executable
K_VALUES = [30, 60, 120, 240, 480]
FEATURE_SETS = ["flux_only", "identity_flux"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    runner = HERE / "run_benchmark.py"

    for k in K_VALUES:
        out = f"main_pair_5rep_k{k}.json"
        target = RESULTS / out
        if target.exists():
            print(f"[K={k}] already present, skipping ({out})")
            continue
        cmd = [PY, str(runner), "--protocol", "pair",
               "--repeats", str(args.repeats), "--jobs", str(args.jobs),
               "--k", str(k), "--cells", ",".join(FEATURE_SETS),
               "--out", out]
        print(f"[K={k}] running: {' '.join(cmd[-5:])}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(HERE))
        if r.returncode != 0:
            print(f"[K={k}] FAILED with code {r.returncode} — stopping")
            sys.exit(r.returncode)
        print(f"[K={k}] done in {time.time()-t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- merge
    rows, per_sample = [], {}
    for k in K_VALUES:
        f = RESULTS / f"main_pair_5rep_k{k}.json"
        if not f.exists():
            print(f"! missing {f.name}, skipping")
            continue
        d = json.loads(f.read_text())
        for rec in d["records"]:
            rows.append({**rec, "K": k})
        for key, p in d["per_sample"].items():
            per_sample[f"{key}|K{k}"] = p

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "k_sensitivity.csv", index=False)
    (RESULTS / "k_sensitivity.json").write_text(json.dumps({
        "k_values": K_VALUES, "feature_sets": FEATURE_SETS,
        "repeats": args.repeats, "seed": 42,
        "pairs_file": "splits/pair_stratified_splits.json",
        "note": "only Top-K varies; rules, splits, ranking, clipping/scaling, models "
                "and grids are frozen",
        "records": rows, "per_sample": per_sample,
    }), encoding="utf-8")

    print(f"\nmerged {len(df)} cell rows over K={K_VALUES} -> k_sensitivity.csv")


if __name__ == "__main__":
    main()
