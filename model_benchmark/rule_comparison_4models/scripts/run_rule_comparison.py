# -*- coding: utf-8 -*-
"""
Rule comparison — 5 combination rules x 4 models (2026-11-07, user specification).

DESIGN (frozen by the user, 2026-11-07)
---------------------------------------
  rules          : current / dominant / additive / mean / interpolation_0.5
  representation : non-additive flux only (nonadd_raw, 2,583 reactions).
                   The identity / identity+flux representations are NOT used here:
                   they were internal consistency checks, never part of the paper.
  models         : LR, RF, XGB, SVM  (SVM added; the other three keep the
                   conventional grids already declared in run_benchmark.model_specs)
  K              : 580 for ALL models (the frozen final-model K; see
                   final_model_selection/config.json).  Feature survival after
                   zero-variance + frequency filtering is 965-976 for every rule,
                   so Top-580 never degenerates.
  outer CV       : pair_stratified_splits.json, first 5 repeats = 5 folds x 5
                   repeats = 25 folds (seed 42, label-stratified).  The SAME folds
                   are used for every rule and every model.
  inner CV       : StratifiedKFold(5, shuffle=True, seed 66), scoring = roc_auc.
                   The grids are DECLARED AND FROZEN before the run; nothing is
                   re-tuned between rules.  The rule is the only experimental
                   factor; model family is a repeated condition, so conventional
                   (not optimal) hyperparameters are appropriate by design.
  metrics        : RE, SP, ACC, MCC, ROC-AUC, PR-AUC  (the six metrics defined in
                   Methods 2.3; F1 / balanced accuracy are not reported)
  statistics     : 10 rule pairs x 4 models x 6 metrics.
                   ROC-AUC  -> DeLong test for two correlated ROC curves.
                   all others -> paired bootstrap over the 411 pairs
                                 (N = 2,000, seed 42).
                   BH-FDR within each family = (model, metric): 10 comparisons.
  unit           : pooled out-of-fold predictions — each pair's probability is
                   averaged over the 5 repeats in which it was held out once,
                   then the metric is computed on the 411 averaged values.

NOTHING frozen is modified: run_benchmark.py is imported read-only, and
phase1_45cells / final_model_selection / final_model_freeze are untouched.

Usage:
    python run_rule_comparison.py --smoke            # 1 fold, 1 rule, 4 models
    python run_rule_comparison.py --resume           # resume from checkpoint
    python run_rule_comparison.py --cells current__XGB,mean__LR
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
from scipy import stats as st

warnings.filterwarnings("ignore")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # rule_comparison_4models/
BENCH = ROOT.parent                                  # model_benchmark/
sys.path.insert(0, str(BENCH / "scripts"))

import run_benchmark as RB                            # noqa: E402
from sklearn.svm import SVC                           # noqa: E402
from sklearn.metrics import (                         # noqa: E402
    average_precision_score, matthews_corrcoef, roc_auc_score,
)

# ---------------------------------------------------------------- frozen config
RULES = ["current", "dominant", "additive", "mean", "interpolation_0.5"]
MODELS = ["LR", "RF", "XGB", "SVM"]
K = 580
N_REPEATS = 5                     # 5 folds x 5 repeats = 25 folds
OUTER_SEED = 42                   # the frozen splits are seed 42
INNER_SEED = 66                   # user specification (2026-11-07)
MODEL_SEED = 42
N_BOOT = 2000
BOOT_SEED = 42
METRICS = ["RE", "SP", "ACC", "MCC", "ROC_AUC", "PR_AUC"]

RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

LOG_PATH = LOGS / "run_rule_comparison.log"


def log(msg: str, path: Path | None = None) -> None:
    print(msg, flush=True)
    with (path or LOG_PATH).open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


# ---------------------------------------------------------------- model specs
def build_specs(seed: int = MODEL_SEED, jobs: int = 1) -> dict:
    """The three existing specs + SVM (new, conventional grid).

    `jobs` only feeds the ESTIMATOR's internal threads (RF/XGB tree building,
    joblib threading backend — no process pipes needed). The GridSearchCV itself
    stays single-process so the run works in any sandbox.
    """
    specs = RB.model_specs(seed, jobs=jobs)
    for s in specs.values():
        s["search_jobs"] = 1
    specs["SVM"] = {
        "build": lambda **kw: SVC(kernel="rbf", probability=True,
                                  random_state=seed, **kw),
        "grid": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.1]},
        "scaled": True,           # SVM requires standardisation (same path as LR)
        "search_jobs": 1,
    }
    return specs


# ---------------------------------------------------------------- metrics
def metrics6(y: np.ndarray, proba: np.ndarray, thr: float = 0.5) -> dict:
    pred = (proba >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "RE": tp / (tp + fn) if (tp + fn) else np.nan,
        "SP": tn / (tn + fp) if (tn + fp) else np.nan,
        "ACC": (tp + tn) / len(y),
        "MCC": float(matthews_corrcoef(y, pred)),
        "ROC_AUC": float(roc_auc_score(y, proba)),
        "PR_AUC": float(average_precision_score(y, proba)),
    }


def bh_fdr(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return q
    order = idx[np.argsort(p[idx])]
    m = len(order)
    prev = 1.0
    for rank, i in enumerate(order[::-1], start=1):
        prev = min(prev, p[i] * m / (m - rank + 1))
        q[i] = prev
    return q


def delong_test(y, p1, p2):
    """DeLong's test for two correlated ROC curves (midrank implementation)."""
    y = np.asarray(y).astype(int)

    def midrank(x):
        J = np.argsort(x)
        Z = x[J]
        N = len(x)
        T = np.zeros(N)
        i = 0
        while i < N:
            j = i
            while j < N and Z[j] == Z[i]:
                j += 1
            T[i:j] = 0.5 * (i + j - 1) + 1
            i = j
        T2 = np.empty(N)
        T2[J] = T
        return T2

    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan
    aucs, v10, v01 = [], [], []
    for p in (p1, p2):
        r = midrank(p)
        pos, neg = r[y == 1], r[y == 0]
        gt = (pos[:, None] > neg[None, :])
        eq = (pos[:, None] == neg[None, :])
        aucs.append(gt.mean() + 0.5 * eq.mean())
        v10.append(gt.mean(axis=1) + 0.5 * eq.mean(axis=1))
        v01.append(gt.mean(axis=0) + 0.5 * eq.mean(axis=0))
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    S = s10 / n1 + s01 / n0
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return float(aucs[0] - aucs[1]), np.nan
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0] - aucs[1]), float(2 * (1 - st.norm.cdf(abs(z))))


def paired_bootstrap(y, pa, pb, metric, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired bootstrap over pairs; returns (mean diff, lo, hi, two-sided p)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    disc = {"RE", "SP", "ACC", "MCC"}
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() == 0 or (1 - yy).sum() == 0:
            deltas[b] = np.nan
            continue
        if metric in disc:
            a, c = (pa[idx] >= 0.5).astype(int), (pb[idx] >= 0.5).astype(int)

            # discrete metrics need the confusion-matrix path
            def disc_metric(yt, pr):
                tp = int(((pr == 1) & (yt == 1)).sum())
                fn = int(((pr == 0) & (yt == 1)).sum())
                tn = int(((pr == 0) & (yt == 0)).sum())
                fp = int(((pr == 1) & (yt == 0)).sum())
                if metric == "RE":
                    return tp / (tp + fn) if (tp + fn) else np.nan
                if metric == "SP":
                    return tn / (tn + fp) if (tn + fp) else np.nan
                if metric == "ACC":
                    return (tp + tn) / len(yt)
                return float(matthews_corrcoef(yt, pr))
            deltas[b] = disc_metric(yy, a) - disc_metric(yy, c)
        else:
            f = (roc_auc_score if metric == "ROC_AUC"
                 else average_precision_score)
            deltas[b] = f(yy, pa[idx]) - f(yy, pb[idx])
    d = deltas[np.isfinite(deltas)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return float(d.mean()), float(lo), float(hi), float(max(p, 1.0 / len(d)))


# ---------------------------------------------------------------- data / folds
def load_data():
    z = np.load(BENCH / "features" / "feature_blocks.npz", allow_pickle=True)
    y = z["y"].astype(int)
    pairs = list(z["pairs"])
    blocks = {r: z[f"{r}__nonadd_raw"].astype(np.float64) for r in RULES}
    n_flux = blocks[RULES[0]].shape[1]
    spec = json.loads((BENCH / "splits" / "pair_stratified_splits.json")
                      .read_text())
    reps = spec["repeats"][:N_REPEATS]
    folds = []
    n = len(y)
    for ri, te_list in enumerate(reps):
        for fi, te in enumerate(te_list):
            tr = sorted(set(range(n)) - set(te))
            folds.append((f"rep{ri}_f{fi}", np.asarray(tr), np.asarray(te)))
    return y, pairs, blocks, np.arange(n_flux), folds


# ---------------------------------------------------------------- checkpoint
def ckpt_load(path: Path | None = None) -> dict:
    """Load one checkpoint file, or every fold_predictions*.jsonl when path is
    None (the parallel-launch mode writes one file per rule)."""
    store = {}
    if path is not None and path.exists():
        files = [path]
    else:
        files = sorted(RESULTS.glob("fold_predictions*.jsonl"))
    for f in files:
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


def ckpt_append(path: Path, obj: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=None,
                    help="comma list rule__MODEL, e.g. current__XGB,mean__LR")
    ap.add_argument("--smoke", action="store_true", help="1 rule x 1 fold, 4 models")
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--threads", type=int, default=4,
                    help="estimator-internal threads (RF/XGB tree building)")
    ap.add_argument("--tag", default=None,
                    help="checkpoint suffix; lets several OS processes run "
                         "different rules in parallel without sharing a file")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="skip fitting; aggregate whatever checkpoints exist")
    ap.add_argument("--k", type=int, default=K,
                    help="override K (only for the Phase-1 equivalence check)")
    ap.add_argument("--inner-seed", type=int, default=INNER_SEED,
                    help="override inner-CV seed (only for validation)")
    args = ap.parse_args()

    global LOG_PATH
    if args.tag:
        LOG_PATH = LOGS / f"run_{args.tag}.log"

    y, pairs, blocks, flux_cols, folds = load_data()
    folds = folds[: args.repeats * 5]
    specs = build_specs(jobs=args.threads)

    cells = [(r, m) for r in RULES for m in MODELS]
    if args.cells:
        want = {c.strip() for c in args.cells.split(",") if c.strip()}
        cells = [(r, m) for (r, m) in cells if f"{r}__{m}" in want]
    if args.smoke:
        cells = [("current", m) for m in MODELS]
        folds = folds[:1]
    if args.aggregate_only:
        cells = []

    ckpt = RESULTS / (f"fold_predictions_{args.tag}.jsonl" if args.tag
                      else "fold_predictions.jsonl")
    store = ckpt_load(ckpt) if args.resume else {}

    log("=" * 78)
    log("  RULE COMPARISON — 5 rules x 4 models, K=%d, non-additive flux only"
        % K)
    log("=" * 78)
    log("  pairs=%d (syn=%d, ant=%d)  folds=%d  cells=%d  inner seed=%d"
        % (len(y), int(y.sum()), int((1 - y).sum()), len(folds), len(cells),
           INNER_SEED))
    log("  grids: LR C(logspace21) | RF {300,800}x{None,8} | "
        "XGB {300,800}x{3,6} | SVM rbf {0.1,1,10}x{scale,0.1}")

    t0 = time.time()
    done = 0
    total = len(cells) * len(folds)
    for (rule, model) in cells:
        X = blocks[rule]
        spec = specs[model]
        cell = f"{rule}__{model}"
        for fid, tr, te in folds:
            key = (cell, fid)
            if key in store:
                done += 1
                continue
            t1 = time.time()
            res = RB.run_fold(X[tr], y[tr], X[te], y[te], spec,
                              k=args.k, seed=args.inner_seed, select_mode="all",
                              flux_cols=flux_cols)
            rec = {"cell": cell, "rule": rule, "model": model, "fold": fid,
                   "proba": np.asarray(res["proba"]).round(10).tolist(),
                   "n_candidates": res["n_candidates"],
                   "n_selected": res["n_selected"],
                   "best_params": res["best_params"],
                   "secs": round(time.time() - t1, 2)}
            ckpt_append(ckpt, rec)
            store[key] = rec
            done += 1
            if done % 10 == 0 or done == total:
                el = time.time() - t0
                eta = el / done * (total - done)
                log("  [%4d/%4d] %-22s %-10s %6.1fs  elapsed %.1f min  "
                    "eta %.1f min" % (done, total, cell, fid, rec["secs"],
                                      el / 60, eta / 60))

    log("  folds complete: %d/%d in %.1f min"
        % (len(store), total, (time.time() - t0) / 60))

    # ------------------------------------------------------------ aggregation
    if args.smoke:
        log("  smoke mode: aggregation skipped")
        return

    store_all = ckpt_load(None)          # every checkpoint file on disk
    all_cells = [(r, m) for r in RULES for m in MODELS]
    complete = [c for c in all_cells
                if all((f"{c[0]}__{c[1]}", f[0]) in store_all for f in folds)]
    if len(complete) < len(all_cells):
        log("  aggregation deferred: %d/%d cells complete "
            "(run the remaining rules, then aggregate)"
            % (len(complete), len(all_cells)))
        return

    fold_rows, pooled_rows, oof = [], [], {}
    test_of = {f[0]: f[2] for f in folds}
    for (rule, model) in all_cells:
        cell = f"{rule}__{model}"
        recs = [store_all[(cell, f[0])] for f in folds]
        p_sum = np.zeros(len(y))
        p_cnt = np.zeros(len(y))
        for rec in recs:
            te = test_of[rec["fold"]]
            proba = np.asarray(rec["proba"])
            p_sum[te] += proba
            p_cnt[te] += 1
            m = metrics6(y[te], proba)
            fold_rows.append({"cell": cell, "rule": rule, "model": model,
                              "fold": rec["fold"], **m})
        pooled = p_sum / np.maximum(p_cnt, 1)
        oof[cell] = pooled
        pm = metrics6(y, pooled)
        pooled_rows.append({"cell": cell, "rule": rule, "model": model, **pm})

    fold_df = pd.DataFrame(fold_rows)
    pooled_df = pd.DataFrame(pooled_rows)

    def write_csv(df: pd.DataFrame, path: Path) -> None:
        tmp = path.with_suffix(f".{os.getpid()}.csv.tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)

    write_csv(fold_df, RESULTS / "fold_metrics.csv")
    write_csv(pooled_df, RESULTS / "pooled_metrics.csv")

    # ------------------------------------------------------------ paired stats
    rule_pairs = [(a, b) for i, a in enumerate(RULES)
                  for b in RULES[i + 1:]]
    rows = []
    for model in MODELS:
        for metric in METRICS:
            fam = []
            for (ra, rb) in rule_pairs:
                pa = oof.get(f"{ra}__{model}")
                pb = oof.get(f"{rb}__{model}")
                if pa is None or pb is None:
                    continue
                if metric == "ROC_AUC":
                    d, p = delong_test(y, pa, pb)
                    lo = hi = np.nan
                else:
                    d, lo, hi, p = paired_bootstrap(y, pa, pb, metric)
                fam.append({"rule_a": ra, "rule_b": rb, "model": model,
                            "metric": metric, "diff": d,
                            "ci_lo": lo, "ci_hi": hi, "p_raw": p,
                            "test": "DeLong" if metric == "ROC_AUC"
                                    else "paired_bootstrap"})
            if fam:
                q = bh_fdr([r["p_raw"] for r in fam])
                for r, qq in zip(fam, q):
                    r["q_bh"] = float(qq)
                rows.extend(fam)

    comp_df = pd.DataFrame(rows)
    write_csv(comp_df, RESULTS / "paired_comparisons.csv")

    # ------------------------------------------------------------ report
    lines = ["# Rule comparison — 5 rules x 4 models (K=%d, non-additive flux)"
             % K, "",
             "Frozen design: outer 5x5 = 25 folds (seed 42), inner "
             "StratifiedKFold(5, seed %d, roc_auc), grids pre-declared." %
             INNER_SEED, ""]
    lines.append("## Pooled out-of-fold metrics")
    lines.append("")
    piv = pooled_df.pivot_table(index="rule", columns="model",
                                values=METRICS)
    lines.append("| rule | " + " | ".join(
        f"{m} ({mod})" for mod in MODELS for m in METRICS) + " |")
    lines.append("|" + "---|" * (1 + len(MODELS) * len(METRICS)))
    for r in RULES:
        vals = []
        for mod in MODELS:
            for m in METRICS:
                try:
                    v = float(piv.loc[r, (m, mod)])
                    vals.append("%.4f" % v)
                except Exception:
                    vals.append("—")
        lines.append(f"| {r} | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("## Mean ROC-AUC across the four models (composite score)")
    lines.append("")
    avg = pooled_df.groupby("rule")[METRICS].mean()
    for r in avg.sort_values("ROC_AUC", ascending=False).index:
        lines.append("- **%s**: ROC-AUC %.4f | PR-AUC %.4f | ACC %.4f | "
                     "MCC %.4f" % (r, avg.loc[r, "ROC_AUC"],
                                   avg.loc[r, "PR_AUC"], avg.loc[r, "ACC"],
                                   avg.loc[r, "MCC"]))
    lines.append("")
    lines.append("## Significant rule differences (q < 0.05, BH within "
                 "model x metric)")
    lines.append("")
    sig = comp_df[(comp_df.q_bh < 0.05)].sort_values(["model", "metric"])
    if len(sig) == 0:
        lines.append("- none")
    else:
        for _, s in sig.iterrows():
            lines.append("- %s vs %s | %s | %s | diff=%+.4f | q=%.4g"
                         % (s["rule_a"], s["rule_b"], s["model"], s["metric"],
                            s["diff"], s["q_bh"]))
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    log("  wrote results/pooled_metrics.csv, fold_metrics.csv, "
        "paired_comparisons.csv, summary.md")


if __name__ == "__main__":
    main()
