# -*- coding: utf-8 -*-
"""
Representation comparison — raw flux vs perturbation flux vs non-additive flux.

DESIGN
------
  conditions : six (representation x scaling route)

      nonadd__l1      non-additive   + in-fold L1 row normalisation   [current]
      delta__l1       perturbation   + in-fold L1 row normalisation
      raw__l1         absolute flux  + in-fold L1 row normalisation
      nonadd__rawscale            non-additive, NO row normalisation
      delta__rawscale             perturbation, NO row normalisation
      raw__rawscale               absolute flux, NO row normalisation

    The two routes separated here are the two things Methods actually fixes:
    WHICH quantity is fed to the model, and WHETHER that quantity is row-
    normalised inside the fold. `l1` uses run_fold(select_mode="all"), which
    filters on the raw values, then divides each row by its L1 norm over the
    surviving columns (computed on the training fold only). `rawscale` uses
    select_mode="topk", which filters and ranks the values as they are.

    delta__rawscale is included as a built-in check: raw = delta + v_ref with
    v_ref constant across pairs, so after the same monotone transforms the two
    must agree to numerical noise. Any difference between delta__l1 and raw__l1
    is therefore attributable to the normalisation denominator alone.

  models     : LR, RF, XGB, SVM  (identical grids to the rule comparison)
  K          : 580 for all conditions
  outer CV   : pair_stratified_splits.json, first 5 repeats = 25 folds (seed 42)
  inner CV   : StratifiedKFold(5, shuffle, seed 66), scoring roc_auc
  metrics    : RE, SP, ACC, MCC, ROC-AUC, PR-AUC
  statistics : every condition vs nonadd__l1 (5 comparisons per model x metric).
               ROC-AUC -> DeLong; others -> paired bootstrap (N=2,000, seed 42);
               BH-FDR within (model, metric).

Nothing frozen is touched: run_benchmark.py is imported read-only.

Usage:
    python run_representation_comparison.py                          # all 6
    python run_representation_comparison.py --reps nonadd__l1 --tag a
    python run_representation_comparison.py --aggregate-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                     # representation_comparison/
BENCH = ROOT.parent                                    # model_benchmark/
sys.path.insert(0, str(BENCH / "scripts"))
sys.path.insert(0, str(BENCH / "rule_comparison_4models" / "scripts"))

import run_benchmark as RB                             # noqa: E402
import run_rule_comparison as RRC                      # noqa: E402  (metrics/stats)

# ---------------------------------------------------------------- conditions
# (block key in representations.npz, run_fold select_mode, human label)
CONDITIONS = {
    "nonadd__l1":       ("nonadd",   "all",   "non-additive flux, L1-normalised"),
    "delta__l1":        ("delta",    "all",   "perturbation flux, L1-normalised"),
    "raw__l1":          ("raw_flux", "all",   "absolute flux, L1-normalised"),
    "nonadd__rawscale": ("nonadd",   "topk",  "non-additive flux, raw scale"),
    "delta__rawscale":  ("delta",    "topk",  "perturbation flux, raw scale"),
    "raw__rawscale":    ("raw_flux", "topk",  "absolute flux, raw scale"),
    "concat__l1":       ("concat",   "all",   "combination + two single drugs (v), L1"),
    "concat__rawscale": ("concat",   "topk",  "combination + two single drugs (v), raw scale"),
    "concatd__l1":      ("concat_delta", "all", "combination + two single drugs (delta), L1"),
}
ORDER = list(CONDITIONS)
REF = "nonadd__l1"                 # current pipeline = the reference condition

MODELS = RRC.MODELS                # LR, RF, XGB, SVM
K = RRC.K
N_REPEATS = RRC.N_REPEATS
INNER_SEED = RRC.INNER_SEED
METRICS = RRC.METRICS

RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOGS / "run_representation_comparison.log"


def log(msg: str, path: Path | None = None) -> None:
    print(msg, flush=True)
    with (path or LOG_PATH).open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def ckpt_load_all() -> dict:
    """Merge every checkpoint in THIS directory.

    RRC.ckpt_load(None) would scan the rule-comparison directory instead — its
    glob root is bound to that module's RESULTS — so the glob is redone here.
    """
    store = {}
    for f in sorted(RESULTS.glob("fold_predictions*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            store[(o["cell"], o["fold"])] = o
    return store


# ---------------------------------------------------------------- data / folds
def load_data():
    z = np.load(ROOT / "features" / "representations.npz", allow_pickle=True)
    y = z["y"].astype(int)
    pairs = list(z["pairs"])
    blocks = {k: z[k].astype(np.float64) for k in ("raw_flux", "delta", "nonadd")}
    cpath = ROOT / "features" / "representations_concat.npz"
    if cpath.exists():
        zc = np.load(cpath, allow_pickle=True)
        assert [str(x) for x in zc["pairs"]] == [str(x) for x in pairs], \
            "concat row order differs from representations.npz"
        blocks["concat"] = zc["concat"].astype(np.float64)
        blocks["concat_delta"] = zc["concat_delta"].astype(np.float64)
        print("concat blocks loaded:", blocks["concat"].shape,
              blocks["concat_delta"].shape)
    n_rxn = blocks["raw_flux"].shape[1]
    n_cols = max(b.shape[1] for b in blocks.values())
    spec = json.loads((BENCH / "splits" / "pair_stratified_splits.json").read_text())
    folds, n = [], len(y)
    for ri, te_list in enumerate(spec["repeats"][:N_REPEATS]):
        for fi, te in enumerate(te_list):
            tr = sorted(set(range(n)) - set(te))
            folds.append((f"rep{ri}_f{fi}", np.asarray(tr), np.asarray(te)))
    return y, pairs, blocks, np.arange(n_cols), folds


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default=None,
                    help="comma list of conditions, e.g. nonadd__l1,raw__l1")
    ap.add_argument("--tag", default=None, help="checkpoint suffix (parallel runs)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    global LOG_PATH
    if args.tag:
        LOG_PATH = LOGS / f"run_{args.tag}.log"

    y, pairs, blocks, flux_cols, folds = load_data()
    specs = RRC.build_specs(jobs=args.threads)

    reps = list(ORDER)
    if args.reps:
        want = {c.strip() for c in args.reps.split(",") if c.strip()}
        reps = [r for r in ORDER if r in want]
    if args.smoke:
        reps = [REF]
        folds = folds[:1]
    if args.aggregate_only:
        reps = []

    ckpt = RESULTS / (f"fold_predictions_{args.tag}.jsonl" if args.tag
                      else "fold_predictions.jsonl")
    store = ckpt_load_all() if args.resume else {}

    log("=" * 78)
    log("  REPRESENTATION COMPARISON — conditions x 4 models, K=%d" % K)
    log("=" * 78)
    log("  pairs=%d (syn=%d, ant=%d)  folds=%d  conditions=%d"
        % (len(y), int(y.sum()), int((1 - y).sum()), len(folds), len(reps)))
    for r in ORDER:
        log("    %-18s %s" % (r, CONDITIONS[r][2]))

    t0 = time.time()
    done = 0
    total = len(reps) * len(MODELS) * len(folds)
    for rep in reps:
        block, mode, _ = CONDITIONS[rep]
        X = blocks[block]
        fc = np.arange(X.shape[1])
        for model in MODELS:
            spec = specs[model]
            cell = f"{rep}__{model}"
            for fid, tr, te in folds:
                if (cell, fid) in store:
                    done += 1
                    continue
                t1 = time.time()
                res = RB.run_fold(X[tr], y[tr], X[te], y[te], spec,
                                  k=K, seed=INNER_SEED, select_mode=mode,
                                  flux_cols=fc)
                rec = {"cell": cell, "rep": rep, "model": model, "fold": fid,
                       "proba": np.asarray(res["proba"]).round(10).tolist(),
                       "n_candidates": res["n_candidates"],
                       "n_selected": res["n_selected"],
                       "best_params": res["best_params"],
                       "secs": round(time.time() - t1, 2)}
                RRC.ckpt_append(ckpt, rec)
                store[(cell, fid)] = rec
                done += 1
                if done % 10 == 0 or done == total:
                    el = time.time() - t0
                    eta = el / done * (total - done) if done else 0
                    log("  [%4d/%4d] %-28s %-10s %6.1fs  elapsed %.1f min  "
                        "eta %.1f min" % (done, total, cell, fid, rec["secs"],
                                          el / 60, eta / 60))

    log("  folds complete: %d in %.1f min" % (len(store), (time.time() - t0) / 60))
    if args.smoke:
        log("  smoke mode: aggregation skipped")
        return

    # ------------------------------------------------------------ aggregation
    store_all = ckpt_load_all()
    all_cells = [(r, m) for r in ORDER for m in MODELS]
    complete = [c for c in all_cells
                if all((f"{c[0]}__{c[1]}", f[0]) in store_all for f in folds)]
    if len(complete) < len(all_cells):
        log("  aggregation deferred: %d/%d cells complete"
            % (len(complete), len(all_cells)))
        return

    fold_rows, pooled_rows, oof = [], [], {}
    test_of = {f[0]: f[2] for f in folds}
    for rep, model in all_cells:
        cell = f"{rep}__{model}"
        p_sum, p_cnt = np.zeros(len(y)), np.zeros(len(y))
        for f in folds:
            rec = store_all[(cell, f[0])]
            te = test_of[rec["fold"]]
            proba = np.asarray(rec["proba"])
            p_sum[te] += proba
            p_cnt[te] += 1
            fold_rows.append({"cell": cell, "rep": rep, "model": model,
                              "fold": rec["fold"], **RRC.metrics6(y[te], proba)})
        pooled = p_sum / np.maximum(p_cnt, 1)
        oof[cell] = pooled
        pooled_rows.append({"cell": cell, "rep": rep, "model": model,
                            **RRC.metrics6(y, pooled)})

    fold_df = pd.DataFrame(fold_rows)
    pooled_df = pd.DataFrame(pooled_rows)

    def write_csv(df: pd.DataFrame, path: Path) -> None:
        tmp = path.with_suffix(f".{os.getpid()}.csv.tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)

    write_csv(fold_df, RESULTS / "fold_metrics.csv")
    write_csv(pooled_df, RESULTS / "pooled_metrics.csv")

    # ------------------------------------------------------------ paired stats
    rows = []
    for model in MODELS:
        for metric in METRICS:
            fam = []
            for rep in ORDER:
                if rep == REF:
                    continue
                pa = oof.get(f"{rep}__{model}")
                pb = oof.get(f"{REF}__{model}")
                if pa is None or pb is None:
                    continue
                if metric == "ROC_AUC":
                    d, p = RRC.delong_test(y, pa, pb)
                    lo = hi = np.nan
                else:
                    d, lo, hi, p = RRC.paired_bootstrap(y, pa, pb, metric)
                fam.append({"rep": rep, "ref": REF, "model": model,
                            "metric": metric, "diff": d, "ci_lo": lo,
                            "ci_hi": hi, "p_raw": p,
                            "test": "DeLong" if metric == "ROC_AUC"
                                    else "paired_bootstrap"})
            if fam:
                q = RRC.bh_fdr([r["p_raw"] for r in fam])
                for r, qq in zip(fam, q):
                    r["q_bh"] = float(qq)
                rows.extend(fam)
    comp_df = pd.DataFrame(rows)
    write_csv(comp_df, RESULTS / "paired_comparisons.csv")

    # ------------------------------------------------------------ report
    lines = ["# Flux representation comparison — %d conditions x %d models"
             % (len(ORDER), len(MODELS)),
             "",
             "Reference condition: **%s** (%s) — the current pipeline."
             % (REF, CONDITIONS[REF][2]), "",
             "Outer 25 folds (5x5, seed 42), inner StratifiedKFold(5, seed %d, "
             "roc_auc), K=%d, identical folds across all conditions."
             % (INNER_SEED, K), "",
             "## Pooled out-of-fold metrics", ""]
    piv = pooled_df.pivot_table(index="rep", columns="model", values=METRICS)
    lines.append("| condition | " + " | ".join(f"{m} ({mod})"
                                               for mod in MODELS for m in METRICS) + " |")
    lines.append("|" + "---|" * (1 + len(MODELS) * len(METRICS)))
    for r in ORDER:
        vals = []
        for mod in MODELS:
            for m in METRICS:
                try:
                    vals.append("%.4f" % float(piv.loc[r, (m, mod)]))
                except Exception:
                    vals.append("—")
        lines.append(f"| {r} | " + " | ".join(vals) + " |")

    lines += ["", "## Mean across the four models", ""]
    avg = pooled_df.groupby("rep")[METRICS].mean()
    for r in avg.sort_values("ROC_AUC", ascending=False).index:
        lines.append("- **%s** (%s): ROC-AUC %.4f | PR-AUC %.4f | ACC %.4f | MCC %.4f"
                     % (r, CONDITIONS[r][2], avg.loc[r, "ROC_AUC"],
                        avg.loc[r, "PR_AUC"], avg.loc[r, "ACC"], avg.loc[r, "MCC"]))

    lines += ["", "## Paired differences vs %s (q < 0.05, BH within model x metric)"
              % REF, ""]
    sig = comp_df[comp_df.q_bh < 0.05].sort_values(["model", "metric"])
    if len(sig) == 0:
        lines.append("- none")
    else:
        for _, s in sig.iterrows():
            lines.append("- %s | %s | %s | diff=%+.4f | q=%.4g"
                         % (s["rep"], s["model"], s["metric"], s["diff"], s["q_bh"]))
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    log("  wrote results/{pooled_metrics,fold_metrics,paired_comparisons}.csv "
        "+ summary.md")


if __name__ == "__main__":
    main()
