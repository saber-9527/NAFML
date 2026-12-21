# -*- coding: utf-8 -*-
"""Final Model Selection — formal nested CV with inner-CV selection of K + model.

GOAL: produce ONE final model = nonadd_raw + fixed K + (RF or XGB).

CANDIDATE SET (fixed BEFORE running, from `phase3_K_fine`)
  The fine search showed K ~580-660 is a PERFORMANCE PLATEAU:
    * adjacent-K paired differences: 0 / 14 significant (min q = 0.721)
    * plateau spread 0.0038 (RF) / 0.0029 (XGB) = only 22% / 16% of cross-fold SD
    * per-fold argmax scattered over 6-8 different K values
  520-560 were shown to sit below the plateau (RF 520/540 not even significantly
  better than 480; XGB 560 clearly lower), and 660-900 was already rejected as a
  plateau by the coarse search.

  => retained candidate K = {580, 600, 620, 640, 660}
     candidate models       = {RF, XGB}
     => 10 candidate pipelines.   LR / combo_raw / MOMA arms are NOT included.

SELECTION RULE (fixed BEFORE running)
  1. rank candidates by mean inner-CV ROC-AUC over the 5 inner folds
  2. keep every candidate within 0.001 of the best
  3. among those prefer the LOWEST K (parsimony: fewer features)
  4. then the higher mean inner-CV ROC-AUC
  5. then RF (deterministic final tie-break)
  Rationale for step 3: the fine search established that differences inside the
  plateau are not resolvable, so the simpler (smaller-K) option is preferred
  rather than chasing an unresolvable AUC difference.

Outer test is used ONLY to evaluate this selection procedure. It never influences
the choice of K, model or hyperparameters. No MOMA is run; preprocessing is the
frozen fold-contained chain imported from run_benchmark.py.

Run:
    python run_final_selection.py --workers 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                    # final_model_selection/
BENCH = ROOT.parent
SCRIPTS = BENCH / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_benchmark as RB                            # noqa: E402 (never modified)

FEATURES = BENCH / "phase3_leakage_free_ml" / "features" / "phase3_feature_blocks.npz"
SPLITS = BENCH / "splits"
P3_DIR = BENCH / "phase3_flux_ml_optimization"        # read-only, for the comparison
CKPT = ROOT / "checkpoints"
LOGS = ROOT / "logs"
for d in (CKPT, LOGS):
    d.mkdir(parents=True, exist_ok=True)

SEED = RB.SEED
N_REPEATS_USED = 5
REPRESENTATION = "nonadd_raw"
FINAL_K_CANDIDATES = [580, 600, 620, 640, 660]
MODELS = ["RF", "XGB"]
INNER_SPLITS = 5
TOL = 0.001
METRICS = ["ROC_AUC", "PR_AUC", "MCC", "F1", "Accuracy", "Balanced_Accuracy"]
N_CAND = len(FINAL_K_CANDIDATES) * len(MODELS)


def load_data():
    z = np.load(FEATURES, allow_pickle=True)
    pairs = [str(p) for p in z["pairs"]]
    y = z["y"].astype(int)
    X = z[f"REF__{REPRESENTATION}"].astype(np.float64)
    return pairs, y, X


def build_folds(y):
    sp = json.loads((SPLITS / "pair_stratified_splits.json").read_text())
    n = len(y)
    out = []
    for ri, fl in enumerate(sp["repeats"][:N_REPEATS_USED]):
        for fi, te in enumerate(fl):
            out.append({"repeat": ri, "fold": fi, "fid": f"rep{ri}_f{fi}",
                        "train": sorted(set(range(n)) - set(te)), "test": list(te)})
    return out


def inner_splits_for(tr, ytr):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True,
                                random_state=SEED).split(np.zeros(len(tr)), ytr))


def select_candidate(cand_rows):
    """Pre-declared rule. Returns the selected row."""
    best = max(cand_rows, key=lambda r: r["inner_mean"])
    within = [r for r in cand_rows if best["inner_mean"] - r["inner_mean"] <= TOL]
    within.sort(key=lambda r: (r["K"], -r["inner_mean"],
                               0 if r["model"] == "RF" else 1))
    return within[0], best


def run_outer_fold(job):
    fd, X, y = job["fd"], job["X"], job["y"]
    tr = np.array(fd["train"])
    te = np.array(fd["test"])
    ytr, yte = y[tr], y[te]
    Xtr_all, Xte_all = X[tr], X[te]
    splits = inner_splits_for(tr, ytr)
    specs = RB.model_specs(SEED, jobs=1)
    flux_cols = np.arange(Xtr_all.shape[1])
    t0 = time.time()

    cand_rows = []
    for K in FINAL_K_CANDIDATES:
        for m in MODELS:
            spec = specs[m]
            aucs, prs, mccs, f1s, accs, bals = [], [], [], [], [], []
            for itr, iva in splits:
                try:
                    res = RB.run_fold(Xtr_all[itr], ytr[itr], Xtr_all[iva], ytr[iva],
                                      spec, K, SEED, select_mode="all",
                                      flux_cols=flux_cols)
                    mm = RB.metrics(ytr[iva], res["proba"])
                    aucs.append(mm["ROC_AUC"]); prs.append(mm["PR_AUC"])
                    mccs.append(mm["MCC"]); f1s.append(mm["F1"])
                    accs.append(mm["Accuracy"]); bals.append(mm["Balanced_Accuracy"])
                except Exception:                            # noqa: BLE001
                    aucs.append(np.nan); prs.append(np.nan); mccs.append(np.nan)
                    f1s.append(np.nan); accs.append(np.nan); bals.append(np.nan)
            cand_rows.append({
                "fid": fd["fid"], "repeat": fd["repeat"], "fold": fd["fold"],
                "representation": REPRESENTATION, "K": K, "model": m,
                "inner_mean": float(np.nanmean(aucs)),
                "inner_sd": float(np.nanstd(aucs)),
                "inner_ROC_AUC": float(np.nanmean(aucs)),
                "inner_PR_AUC": float(np.nanmean(prs)),
                "inner_MCC": float(np.nanmean(mccs)),
                "inner_F1": float(np.nanmean(f1s)),
                "inner_Accuracy": float(np.nanmean(accs)),
                "inner_Balanced_Accuracy": float(np.nanmean(bals)),
                "inner_folds_scored": int(np.isfinite(aucs).sum()),
            })

    sel, best = select_candidate(cand_rows)

    # refit the SELECTED pipeline on the FULL outer train, predict outer test ONCE
    spec = specs[sel["model"]]
    res = RB.run_fold(Xtr_all, ytr, Xte_all, yte, spec, sel["K"], SEED,
                      select_mode="all", flux_cols=flux_cols)
    outer = RB.metrics(yte, res["proba"])

    return {
        "fid": fd["fid"], "repeat": fd["repeat"], "fold": fd["fold"],
        "status": "completed",
        "selected_K": int(sel["K"]), "selected_model": sel["model"],
        "selected_hyperparameters": res["best_params"],
        "selected_inner_mean": sel["inner_mean"],
        "best_inner_mean": best["inner_mean"],
        "best_K": int(best["K"]), "best_model": best["model"],
        "n_within_tol": int(sum(1 for r in cand_rows
                                if best["inner_mean"] - r["inner_mean"] <= TOL)),
        "n_candidates": N_CAND,
        "n_selected_features": res["n_selected"],
        "n_candidate_features": res["n_candidates"],
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "inner_results": cand_rows,
        "outer_metrics": {k: float(v) for k, v in outer.items()},
        "proba": np.asarray(res["proba"]).tolist(),
        "test_idx": [int(i) for i in te],
        "runtime_s": time.time() - t0,
    }


# ------------------------------------------------------------ checkpointing
def validate_ckpt(o):
    if not isinstance(o, dict):
        return False, "not a dict"
    for k in ("fid", "repeat", "fold"):
        if k not in o:
            return False, f"missing {k}"          # lesson from phase3_K_fine defect D1
    if o.get("status") != "completed":
        return False, f"status={o.get('status')!r}"
    if not isinstance(o.get("selected_K"), int):
        return False, "bad selected_K"
    if o.get("selected_model") not in MODELS:
        return False, "bad selected_model"
    om = o.get("outer_metrics")
    if not isinstance(om, dict):
        return False, "no outer_metrics"
    for m in METRICS:
        v = om.get(m)
        if v is None or not np.isfinite(float(v)):
            return False, f"non-finite outer {m}"
    inn = o.get("inner_results")
    if not isinstance(inn, list) or len(inn) != N_CAND:
        return False, f"inner_results len != {N_CAND}"
    for r in inn:
        if r.get("inner_mean") is None or not np.isfinite(float(r["inner_mean"])):
            return False, "non-finite inner_mean"
    pr = o.get("proba")
    if not isinstance(pr, list) or len(pr) != o.get("n_test"):
        return False, "proba length mismatch"
    return True, "ok"


def ckpt_path(fid):
    return CKPT / f"{fid}.json"


def write_ckpt(o):
    p = ckpt_path(o["fid"])
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(o), encoding="utf-8")
    os.replace(tmp, p)


def load_done(folds):
    done, pending, invalid = {}, [], []
    for fd in folds:
        p = ckpt_path(fd["fid"])
        if not p.exists():
            pending.append(fd); continue
        try:
            o = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:                            # noqa: BLE001
            invalid.append((fd["fid"], f"unreadable: {exc}")); pending.append(fd); continue
        ok, why = validate_ckpt(o)
        if ok:
            done[fd["fid"]] = o
        else:
            invalid.append((fd["fid"], why))
            try: p.rename(p.with_suffix(".json.invalid"))
            except OSError: pass
            pending.append(fd)
    return done, pending, invalid


def write_progress(folds, done, invalid, t0, workers):
    (ROOT / "progress.json").write_text(json.dumps({
        "total_folds": len(folds), "completed": len(done),
        "pending": len(folds) - len(done),
        "invalid_checkpoints": [{"fid": f, "reason": r} for f, r in invalid],
        "completed_fids": sorted(done.keys()), "workers": workers,
        "elapsed_s": time.time() - t0,
        "candidates": {"K": FINAL_K_CANDIDATES, "models": MODELS, "n": N_CAND,
                       "selection_tolerance": TOL},
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=1), encoding="utf-8")


# ------------------------------------------------------------ summary
def summarise():
    recs = []
    for p in sorted(CKPT.glob("rep*_f*.json")):
        o = json.loads(p.read_text(encoding="utf-8"))
        if o.get("status") == "completed":
            recs.append(o)
    if not recs:
        raise SystemExit("no completed checkpoints")

    outer = pd.DataFrame([{
        "fid": o["fid"], "repeat": o["repeat"], "fold": o["fold"],
        "selected_K": o["selected_K"], "selected_model": o["selected_model"],
        "hyperparameters": json.dumps(o["selected_hyperparameters"], sort_keys=True),
        "selected_inner_mean": o["selected_inner_mean"],
        "best_inner_mean": o["best_inner_mean"], "best_K": o["best_K"],
        "best_model": o["best_model"], "n_within_tol": o["n_within_tol"],
        "n_selected_features": o["n_selected_features"],
        **{k: o["outer_metrics"][k] for k in METRICS},
    } for o in recs]).sort_values(["repeat", "fold"]).reset_index(drop=True)
    outer.to_csv(ROOT / "outer_results.csv", index=False)

    inner = pd.concat([pd.DataFrame(o["inner_results"]) for o in recs],
                      ignore_index=True)
    inner.to_csv(ROOT / "inner_selection_results.csv", index=False)

    y = np.load(FEATURES, allow_pickle=True)["y"].astype(int)
    n = len(y)
    accum = np.zeros(n); counts = np.zeros(n, dtype=int)
    for o in recs:
        idx = np.array(o["test_idx"])
        accum[idx] += np.asarray(o["proba"], dtype=float)
        counts[idx] += 1
    if not (counts > 0).all():
        raise RuntimeError(f"{(counts==0).sum()} pairs never tested")
    P = accum / counts

    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, f1_score,
                                 matthews_corrcoef, roc_auc_score)
    pred = (P >= 0.5).astype(int)
    pooled = {"ROC_AUC": roc_auc_score(y, P), "PR_AUC": average_precision_score(y, P),
              "MCC": matthews_corrcoef(y, pred), "F1": f1_score(y, pred),
              "Accuracy": accuracy_score(y, pred),
              "Balanced_Accuracy": balanced_accuracy_score(y, pred)}
    rows = []
    for k in METRICS:
        v = outer[k].to_numpy(dtype=float)
        rows.append({"metric": k, "pooled_OOF": float(pooled[k]),
                     "fold_mean": float(np.nanmean(v)),
                     "fold_sd": float(np.nanstd(v, ddof=1)),
                     "fold_min": float(np.nanmin(v)), "fold_max": float(np.nanmax(v))})
    pd.DataFrame(rows).to_csv(ROOT / "nested_cv_summary.csv", index=False)

    freq = (outer.groupby(["selected_K", "selected_model"]).size()
            .rename("n_folds").reset_index().sort_values("n_folds", ascending=False))
    freq.to_csv(ROOT / "selection_frequency.csv", index=False)
    axis = []
    for col, space in [("selected_K", FINAL_K_CANDIDATES), ("selected_model", MODELS)]:
        vc = outer[col].value_counts()
        for val in space:
            axis.append({"axis": col, "value": val,
                         "n_folds": int(vc.get(val, 0)),
                         "fraction": float(vc.get(val, 0) / len(outer))})
    pd.DataFrame(axis).to_csv(ROOT / "selection_frequency_axis.csv", index=False)

    # paired comparison vs the Phase 3 optimization procedure (narrowed candidate set?)
    p3_path = P3_DIR / "results" / "phase3_optimization_oof.npy"
    cmp_rows = []
    if p3_path.exists():
        P3 = np.load(p3_path)
        rng = np.random.default_rng(42)
        d = np.array([roc_auc_score(y[i], P[i]) - roc_auc_score(y[i], P3[i])
                      for i in (rng.integers(0, n, n) for _ in range(2000))])
        d = d[np.isfinite(d)]
        obs = roc_auc_score(y, P) - roc_auc_score(y, P3)
        lo, hi = np.percentile(d, [2.5, 97.5])
        from scipy import stats
        per = np.array([roc_auc_score(y[o["test_idx"]], np.asarray(o["proba"]))
                        - roc_auc_score(y[o["test_idx"]],
                                        np.asarray(P3[o["test_idx"]])) for o in recs])
        cmp_rows.append({"comparison": "final_selection_vs_phase3_optimization_procedure",
                         "final_ROC_AUC": float(pooled["ROC_AUC"]),
                         "phase3_ROC_AUC": float(roc_auc_score(y, P3)),
                         "mean_diff": float(obs), "ci_lo": float(lo), "ci_hi": float(hi),
                         "p_paired_folds": float(stats.ttest_rel(
                             [roc_auc_score(y[o["test_idx"]], np.asarray(o["proba"])) for o in recs],
                             [roc_auc_score(y[o["test_idx"]], np.asarray(P3[o["test_idx"]])) for o in recs]).pvalue),
                         "n_folds": len(recs)})
    pd.DataFrame(cmp_rows).to_csv(ROOT / "paired_comparisons.csv", index=False)
    np.save(ROOT / "final_oof.npy", P)
    return outer, inner, pd.DataFrame(rows), freq, P, pooled


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    total = os.cpu_count() or 4
    workers = args.workers or max(1, min(6, int(total * 0.3)))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"

    pairs, y, X = load_data()
    folds = build_folds(y)

    print("=" * 78)
    print("  Final Model Selection — formal nested CV")
    print("=" * 78)
    print(f"  representation {REPRESENTATION} (frozen)")
    print(f"  candidate K   {FINAL_K_CANDIDATES}   models {MODELS}   -> {N_CAND} pipelines")
    print(f"  selection rule: best inner mean; within {TOL} -> lowest K, then")
    print(f"                  higher inner mean, then RF")
    print(f"  outer {len(folds)} folds (5x5, seed {SEED}) | inner StratifiedKFold({INNER_SPLITS})")
    print(f"  workers {workers} | cores {total} | all BLAS threads = 1")
    print(flush=True)

    t0 = time.time()
    done, pending, invalid = load_done(folds)
    print(f"  RESUME SCAN: {len(done)} completed, {len(pending)} pending, {len(invalid)} invalid")
    for f, why in invalid:
        print(f"    INVALID {f}: {why}")
    write_progress(folds, done, invalid, t0, workers)

    if pending:
        print(f"  fitting {len(pending)} folds x {N_CAND} candidates x {INNER_SPLITS} "
              f"inner = {len(pending)*N_CAND*INNER_SPLITS} model fits ...\n", flush=True)
        with Pool(workers) as pool:
            for o in pool.imap_unordered(
                    run_outer_fold, [{"fd": fd, "X": X, "y": y} for fd in pending],
                    chunksize=1):
                write_ckpt(o)
                done[o["fid"]] = o
                m = o["outer_metrics"]
                print(f"  [{len(done):>2d}/{len(folds)}] {o['fid']:<9} "
                      f"K={o['selected_K']:<4}{o['selected_model']:<4} "
                      f"inner={o['selected_inner_mean']:.4f} "
                      f"outer AUC={m['ROC_AUC']:.4f} ({o['runtime_s']:.0f}s)", flush=True)
                write_progress(folds, done, invalid, t0, workers)

    write_progress(folds, done, invalid, t0, workers)
    print("\n  summarising ...", flush=True)
    outer, inner, summ, freq, P, pooled = summarise()

    print("\n=== nested CV summary (pooled OOF + fold mean±SD) ===")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== selection frequency (K, model) ===")
    print(freq.to_string(index=False))
    print("\n=== selection frequency by axis ===")
    print(pd.read_csv(ROOT / "selection_frequency_axis.csv").to_string(index=False))
    print(f"\n  elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
