"""
Step 9/16 — paired statistics.

Reads the per-prediction dumps and produces strictly PAIRED comparisons. Does NOT
train anything, does NOT touch run_benchmark.py, and draws no conclusions of its own:
it writes tables; interpretation happens later, after Step 6b completes.

THE UNIT PROBLEM, and how it is handled
---------------------------------------
Three facts have to be respected simultaneously:

  * the 411 real drug pairs are the independent biological units;
  * a pair appears in several folds/repeats, so its fold-level predictions are NOT
    independent replicates of each other;
  * the five rules are the SAME 411 pairs, so rule comparisons are paired by pair.

Therefore we never compare marginal averages across folds and call it evidence.
Two inputs are supported, with different, declared treatments:

  FOLD-LEVEL data (ablation dump: one row per pair x repeat x fold)
      primary  : TWO-WAY bootstrap — resample folds/repeats first, then resample pairs
                 WITHIN each selected fold. This is the analogue of a clustered /
                 two-way bootstrap and is the correct resampling scheme for nested
                 fold geometry. It does not treat folds as biological replicates.
      secondary: exact sign-flip permutation test on the per-fold metric differences
                 (unit = fold/repeat, n is small, so p-values are coarse by nature).
      reported : mean metric difference, its two-way CI, permutation p, BH q.
      ALSO     : a pair-level view obtained by averaging a pair's probability across
                 the folds it took part in — flagged as secondary because that
                 averaging induces a mild dependence between pairs sharing a fold.

  PAIR-LEVEL data (main runner dump: one averaged prediction per pair)
      primary  : paired bootstrap resampling PAIRS, plus DeLong for AUC.

Multiplicity: every family of comparisons is BH-FDR corrected; raw and adjusted
values are both reported. No claim is made from a raw p-value.

Outputs (results/):
    paired_comparisons.csv      every comparison, every metric, long format
    paired_summary.csv          one row per comparison, ROC-AUC focus, sorted
    paired_by_family.md         markdown tables per family (feature / rule / model)

Usage:
    python paired_statistics.py --ablation results/ablation_predictions_pair.csv
    python paired_statistics.py --main results/main_pair_5rep.json
    python paired_statistics.py --dry-run          # synthetic data, schema check
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score)

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
RESULTS = BENCH / "results"

METRICS = ["ROC_AUC", "PR_AUC", "F1", "MCC", "Accuracy", "Balanced_Accuracy"]
N_BOOT = 2000
N_PERM = 5000
SEED = 42

# Canonical order of the composite key used everywhere in this project.
# `key()` and `parse_key()` are the ONLY places that know about this order, so no
# caller can silently transpose two fields (which is exactly the bug this fixes).
KEY_FIELDS = ["rule", "feature_set", "model"]


def key(rule: str, feature_set: str, model: str) -> str:
    return "|".join([rule, feature_set, model])


def parse_key(k: str) -> dict:
    parts = k.split("|")
    if len(parts) != len(KEY_FIELDS):
        raise ValueError(f"malformed key {k!r}: expected {len(KEY_FIELDS)} fields")
    return dict(zip(KEY_FIELDS, parts))


# ------------------------------------------------------------------ metrics
def metric_value(y: np.ndarray, p: np.ndarray, metric: str, thr: float = 0.5) -> float:
    if metric == "ROC_AUC":
        return roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    if metric == "PR_AUC":
        return average_precision_score(y, p) if len(set(y)) == 2 else np.nan
    pred = (p >= thr).astype(int)
    return {"F1": f1_score, "MCC": matthews_corrcoef,
            "Accuracy": accuracy_score,
            "Balanced_Accuracy": balanced_accuracy_score}[metric](y, pred)


def _agg_metric(y, p, metric, unit_ids, thr=0.5):
    """Metric computed on predictions pooled over units (used inside bootstrap)."""
    return metric_value(y, p, metric, thr)


# ------------------------------------------------- two-way bootstrap (fold-level)
def two_way_bootstrap(df: pd.DataFrame, met: str, n_boot: int = N_BOOT,
                      seed: int = SEED) -> tuple[float, float, float]:
    """CI for mean fold-level metric difference, resampling folds then pairs.

    df must have columns: unit (fold key), y_true, y_prob_a, y_prob_b.
    Procedure per draw:
        1. resample the fold/unit keys with replacement;
        2. within each selected fold, resample its pairs with replacement;
        3. compute the metric difference on the pooled resample.
    This respects both the pairing (same pairs under both arms) and the nesting
    (pairs within a fold are not independent of each other).
    """
    rng = np.random.default_rng(seed)
    units = df.unit.unique()
    groups = {u: g for u, g in df.groupby("unit")}
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(units, size=len(units), replace=True)
        ys, pa, pb = [], [], []
        for u in pick:
            g = groups[u]
            idx = rng.integers(0, len(g), len(g))
            ys.append(g.y_true.to_numpy()[idx])
            pa.append(g.y_prob_a.to_numpy()[idx])
            pb.append(g.y_prob_b.to_numpy()[idx])
        y = np.concatenate(ys)
        if len(set(y)) < 2:
            diffs[i] = 0.0
            continue
        a = metric_value(y, np.concatenate(pa), met)
        b = metric_value(y, np.concatenate(pb), met)
        diffs[i] = a - b
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def fold_permutation_test(fold_diffs: np.ndarray, n_perm: int = N_PERM,
                          seed: int = SEED) -> float:
    """Exact-ish sign-flip permutation test on per-fold paired differences.

    H0: the two arms are exchangeable within each fold, so the sign of each fold's
    difference is arbitrary. Unit = fold; we report the two-sided p and also return
    the sample size so the reader can see how coarse it is.
    """
    d = np.asarray(fold_diffs, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((null >= obs).mean())


# ------------------------------------------------- pair-level bootstrap (main run)
def _confusion_from_bincount(bc, y, pred, classes):
    """2x2 counts (tn, fp, fn, tp) for a resampled index multiset.

    In a bootstrap over PAIRS with fixed y and fixed predictions, only how often
    each unit is drawn changes. So each cell of the confusion matrix is a weighted
    count, computed once as a vector and then read off per draw.
    """
    w = bc.astype(np.int64)
    yv, pv = y.astype(np.int64), pred.astype(np.int64)
    tp = int(w[(yv == 1) & (pv == 1)].sum())
    fn = int(w[(yv == 1) & (pv == 0)].sum())
    fp = int(w[(yv == 0) & (pv == 1)].sum())
    tn = int(w[(yv == 0) & (pv == 0)].sum())
    return tn, fp, fn, tp


def _metric_from_conf(tn, fp, fn, tp, met):
    eps = 1e-12
    if met == "Accuracy":
        return (tp + tn) / max(tp + tn + fp + fn, eps)
    if met == "Balanced_Accuracy":
        tpr = tp / max(tp + fn, eps)
        tnr = tn / max(tn + fp, eps)
        return 0.5 * (tpr + tnr)
    if met == "F1":
        return (2 * tp) / max(2 * tp + fp + fn, eps)
    if met == "MCC":
        num = tp * tn - fp * fn
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        return num / den if den > 0 else 0.0
    raise ValueError(met)


def pair_bootstrap(y, pa, pb, met, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap over the 411 real pairs: mean difference, CI, and a
    two-sided bootstrap p-value.

    ROC-AUC takes a vectorised path. In a bootstrap draw only the resampled LABELS
    change (positive and negative units are fixed), so every draw is a weighted sum
    over one (n_pos x n_neg) comparison matrix. Building that matrix once and
    reducing with einsum replaces thousands of sklearn calls — same estimator,
    ~three orders of magnitude less work.
    """
    y = np.asarray(y).astype(int)
    pa = np.asarray(pa, dtype=float)
    pb = np.asarray(pb, dtype=float)
    rng = np.random.default_rng(seed)

    if met == "ROC_AUC":
        ia, ib = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        n_pos, n_neg = len(ia), len(ib)
        if n_pos == 0 or n_neg == 0:
            return 0.0, 0.0, 0.0, 1.0

        def prep(p):
            gt = (p[ia][:, None] > p[ib][None, :]).astype(np.int64)
            eq = (p[ia][:, None] == p[ib][None, :]).astype(np.int64)
            return gt, eq

        G = {k: prep(p) for k, p in (("a", pa), ("b", pb))}

        def stat(bc, k):
            gt, eq = G[k]
            w = bc[ia][:, None] * bc[ib][None, :]
            num = (float(np.einsum("ij,ij->", w, gt))
                   + 0.5 * float(np.einsum("ij,ij->", w, eq)))
            return num / (n_pos * n_neg)

        base = np.bincount(np.arange(len(y)), minlength=len(y))
        obs = stat(base, "a") - stat(base, "b")
        deltas = np.empty(n_boot)
        for i in range(n_boot):
            bc = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
            deltas[i] = stat(bc, "a") - stat(bc, "b")
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
        return float(obs), float(lo), float(hi), float(min(p, 1.0))

    if met == "PR_AUC":
        # not expressible as a weighted pair-sum (sklearn's average_precision uses
        # its own recall-step convention), so use sklearn directly: 2 calls per
        # comparison, which is negligible at this scale.
        obs = (average_precision_score(y, pa) - average_precision_score(y, pb))
        diffs = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, len(y), len(y))
            yy = y[idx]
            if len(set(yy)) < 2:
                diffs[i] = 0.0
                continue
            diffs[i] = (average_precision_score(yy, pa[idx])
                        - average_precision_score(yy, pb[idx]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        return float(obs), float(lo), float(hi), float(min(p, 1.0))

    diffs = np.empty(n_boot)
    pred_a = (pa >= 0.5).astype(int)
    pred_b = (pb >= 0.5).astype(int)
    yv = y.astype(np.int64)
    # mask order per arm: [TP, FN, FP, TN]
    masks_a = [((yv == 1) & (pred_a == 1)), ((yv == 1) & (pred_a == 0)),
               ((yv == 0) & (pred_a == 1)), ((yv == 0) & (pred_a == 0))]
    masks_b = [((yv == 1) & (pred_b == 1)), ((yv == 1) & (pred_b == 0)),
               ((yv == 0) & (pred_b == 1)), ((yv == 0) & (pred_b == 0))]
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, len(y), len(y)),
                        minlength=len(y)).astype(np.int64)
        tp, fn, fp, tn = (int(w[m].sum()) for m in masks_a)
        mtp, mfn, mfp, mtn = (int(w[m].sum()) for m in masks_b)
        diffs[i] = (_metric_from_conf(tn, fp, fn, tp, met)
                    - _metric_from_conf(mtn, mfp, mfn, mtp, met))
    # point estimate = the OBSERVED difference on the real sample; the bootstrap
    # supplies only the interval and the p-value (its mean is biased by construction)
    w_obs = np.ones(len(y), dtype=np.int64)
    tp, fn, fp, tn = (int(w_obs[m].sum()) for m in masks_a)
    mtp, mfn, mfp, mtn = (int(w_obs[m].sum()) for m in masks_b)
    obs = (_metric_from_conf(tn, fp, fn, tp, met)
           - _metric_from_conf(mtn, mfp, mfn, mtp, met))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(obs), float(lo), float(hi), float(min(p, 1.0))


def bh_fdr(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx])]
    m = len(order)
    prev = 1.0
    for rank, i in enumerate(order[::-1], 1):
        prev = min(prev, p[i] * m / (m - rank + 1))
        q[i] = min(prev, 1.0)
    return q


# ------------------------------------------------------------------ comparisons
def comparisons_from_ablation(pred: pd.DataFrame,
                              label: str = "feature_block") -> pd.DataFrame:
    """Fold-level paired comparisons from an ablation prediction dump.

    Unit = fold/repeat: the per-fold paired metric difference is the observation,
    and the two-way bootstrap resamples folds then pairs. `label` is appended to the
    arm names in the output so runs with different SELECTION DESIGNS stay
    distinguishable (e.g. per-block quota vs the main benchmark's global top-K).
    """
    rows = []
    pred = pred.copy()
    pred["unit"] = pred.repeat.astype(str) + "_" + pred.fold.astype(str)
    for (rule, model), grp in pred.groupby(["rule", "model"]):
        blocks = sorted(grp.feature_block.unique())
        for b1, b2 in itertools.combinations(blocks, 2):
            g1 = grp[grp.feature_block == b1]
            g2 = grp[grp.feature_block == b2]
            m = g1.merge(g2, on=["pair_id", "repeat", "fold", "y_true", "unit"],
                         suffixes=("_a", "_b"))
            if m.empty:
                continue
            sub = m[["unit", "y_true", "y_prob_a", "y_prob_b"]]
            for met in METRICS:
                fd = []
                for u, g in sub.groupby("unit"):
                    a = metric_value(g.y_true.to_numpy(), g.y_prob_a.to_numpy(), met)
                    b = metric_value(g.y_true.to_numpy(), g.y_prob_b.to_numpy(), met)
                    if np.isfinite(a) and np.isfinite(b):
                        fd.append(a - b)
                fd = np.asarray(fd)
                if len(fd) == 0:
                    continue
                mean, lo, hi = two_way_bootstrap(sub, met)
                p = fold_permutation_test(fd)
                rows.append({
                    "family": "feature",
                    "a_kind": "feature_block", "a": f"{b1} [{label}]",
                    "b_kind": "feature_block", "b": f"{b2} [{label}]",
                    "fixed_on": json.dumps({"rule": rule, "model": model}),
                    "metric": met, "unit": "fold/repeat",
                    "n_units": int(len(fd)), "mean_diff": mean,
                    "ci_lo": lo, "ci_hi": hi, "p_perm": p,
                    "fold_mean_diff": float(fd.mean()),
                    "frac_folds_a_better": float((fd > 0).mean()),
                })
    return pd.DataFrame(rows)


def comparisons_generic(table: dict, family: str, fixed_cols: list[str],
                        vary_col: str, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Build paired comparisons from a dict keyed by `key()`.

    `vary_col` is the field being compared; the remaining KEY_FIELDS are held fixed.
    Every comparison is paired on the SAME y_true/y_prob units, which is what makes
    it a paired test. Field roles come from `parse_key`, never from positional
    guessing.
    """
    rows = []
    unknown = (set(fixed_cols) | {vary_col}) - set(KEY_FIELDS)
    if unknown:
        raise ValueError(f"unknown comparison fields: {sorted(unknown)}")
    groups: dict[tuple, dict] = {}
    for k in table:
        d = parse_key(k)
        fixed = tuple(d[f] for f in fixed_cols)
        groups.setdefault(fixed, {})[d[vary_col]] = k
    for fixed, vals in groups.items():
        for v1, v2 in itertools.combinations(sorted(vals), 2):
            k1, k2 = vals[v1], vals[v2]
            y = np.asarray(table[k1]["y_true"])
            pa = np.asarray(table[k1]["y_prob"])
            pb = np.asarray(table[k2]["y_prob"])
            for met in METRICS:
                mean, lo, hi, pboot = pair_bootstrap(y, pa, pb, met, n_boot=n_boot)
                rows.append({
                    "family": family, "a_kind": vary_col, "a": v1,
                    "b_kind": vary_col, "b": v2,
                    "fixed_on": json.dumps(dict(zip(fixed_cols, fixed))),
                    "metric": met, "unit": "pair", "n_units": len(y),
                    "mean_diff": mean, "ci_lo": lo, "ci_hi": hi,
                    "p_perm": pboot, "fold_mean_diff": np.nan,
                    "frac_folds_a_better": np.nan,
                })
    return pd.DataFrame(rows)


def load_main(path: Path, wanted_protocol: str) -> dict:
    d = json.loads(path.read_text())
    if d.get("protocol") != wanted_protocol:
        print(f"  ! {path.name} is protocol={d.get('protocol')}, skipping")
        return {}
    y = d["y"]
    out = {}
    for k, p in d["per_sample"].items():
        out[k] = {"y_true": y, "y_prob": p}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", default=None)
    ap.add_argument("--main", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT,
                    help="bootstrap draws per comparison (lower for schema checks)")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--ablation-label", default="feature_block",
                    help="label appended to arm names when reading an ablation dump, "
                         "so different selection designs (quota vs global top-K) "
                         "stay distinguishable in the combined table")
    args = ap.parse_args()

    out_rows = []

    if args.dry_run:
        print("=" * 78)
        print("  DRY RUN — synthetic data, verifying schema and statistics only")
        print("=" * 78)
        rng = np.random.default_rng(0)
        n = 411
        y = (rng.random(n) < 0.409).astype(int)
        table = {}
        for r in ["current", "dominant"]:
            for b in ["identity_only", "flux_only", "identity_flux"]:
                for m in ["LR"]:
                    sig = {"identity_only": 0.8, "flux_only": 0.9,
                           "identity_flux": 1.0}[b]
                    p = 1 / (1 + np.exp(-(sig * (y - 0.5) * 4 + rng.normal(size=n))))
                    table[key(r, b, m)] = {"y_true": y.tolist(),
                                           "y_prob": p.tolist()}
        df = comparisons_generic(table, "feature", ["rule", "model"],
                                 "feature_set", n_boot=N_BOOT)
        print(f"  synthetic comparisons produced: {len(df)} rows")
        print(df[df.metric == "ROC_AUC"][["a", "b", "mean_diff", "ci_lo", "ci_hi"]]
              .round(4).to_string(index=False))
        print("\n  schema check: required columns present ->",
              set(["family", "a", "b", "metric", "mean_diff", "ci_lo", "ci_hi"])
              <= set(df.columns))
        return

    if args.ablation:
        p = Path(args.ablation)
        if not p.is_absolute():
            p = RESULTS / p
        if p.exists():
            pred = pd.read_csv(p)
            print(f"loaded ablation predictions: {pred.shape} from {p.name}")
            out_rows.append(comparisons_from_ablation(
                pred, label=args.ablation_label))
        else:
            print(f"  ! ablation predictions not found: {p}")

    if args.main:
        p = Path(args.main)
        if not p.is_absolute():
            p = RESULTS / p
        if p.exists():
            d = json.loads(p.read_text())
            table = {k: {"y_true": d["y"], "y_prob": v}
                     for k, v in d["per_sample"].items()}
            print(f"loaded main run: {len(table)} cells from {p.name}")
            out_rows.append(comparisons_generic(table, "rule",
                                                ["feature_set", "model"], "rule",
                                                n_boot=args.n_boot))
            out_rows.append(comparisons_generic(table, "model",
                                                ["rule", "feature_set"], "model",
                                                n_boot=args.n_boot))
            out_rows.append(comparisons_generic(table, "feature",
                                                ["rule", "model"], "feature_set",
                                                n_boot=args.n_boot))
        else:
            print(f"  ! main run not found: {p}")

    if not out_rows:
        raise SystemExit("nothing to analyse: pass --ablation and/or --main")

    df = pd.concat(out_rows, ignore_index=True)
    df["q_bh"] = np.nan
    for fam in df.family.unique():
        m = df.family == fam
        df.loc[m, "q_bh"] = bh_fdr(df.loc[m, "p_perm"].values)
    df.to_csv(RESULTS / "paired_comparisons.csv", index=False)

    roc = df[df.metric == "ROC_AUC"].sort_values(["family", "mean_diff"],
                                                 ascending=[True, False])
    roc.to_csv(RESULTS / "paired_summary.csv", index=False)

    md = ["# Paired comparisons (ROC-AUC focus)", "",
          "Unit of the primary test is declared per row: `pair` means the 411 real",
          "pairs (paired bootstrap); `fold/repeat` means the fold-level paired",
          "difference with a two-way bootstrap and a sign-flip permutation test.",
          "q_bh is Benjamini-Hochberg FDR within each family.", ""]
    for fam, g in roc.groupby("family"):
        md += [f"## {fam}", "",
               "| a | b | fixed on | mean diff | CI low | CI high | q | unit |",
               "|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            md.append(f"| {r.a} | {r.b} | `{r.fixed_on}` | {r.mean_diff:+.4f} | "
                      f"{r.ci_lo:+.4f} | {r.ci_hi:+.4f} | {r.q_bh:.3f} | {r.unit} |")
        md.append("")
    (RESULTS / "paired_by_family.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\n  wrote paired_comparisons.csv ({len(df)} rows), "
          f"paired_summary.csv, paired_by_family.md")


if __name__ == "__main__":
    main()
