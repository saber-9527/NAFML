# -*- coding: utf-8 -*-
"""Part 2 — train the FROZEN final model on all 411 labelled pairs.

FROZEN CONFIGURATION (from final_model_selection/):
    representation = nonadd_raw   (REF production MOMA flux, 2583 reactions)
    K              = 580
    model          = XGB

NOTHING here re-selects K, the model family, the representation or the
preprocessing. The only thing fitted at this step is the XGB hyperparameter
combination inside the frozen grid, by the SAME inner-CV protocol
(GridSearchCV, StratifiedKFold(5, shuffle, seed=42), scoring=roc_auc), now on the
full 411-pair training set. This mirrors the validated in-fold behaviour — it is
the standard final-fit step, not a new search: the grid, the seed and the
protocol are all unchanged.

The preprocessing chain is byte-identical to `run_benchmark.run_fold`
(imported, never reimplemented):
    zero-variance filter -> frequency filter (thr = max(5, round(0.1*n)))
    -> row-wise L1 over the SURVIVING columns -> F-test ranking -> top-K
    -> (XGB has scaled=False, so NO clip and NO scaler)

Artifact written to final_model_freeze/ so it is fully reproducible.

Run: python train_final_model.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                    # final_model_freeze/
BENCH = ROOT.parent
SCRIPTS = BENCH / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_benchmark as RB                            # noqa: E402

FEATURES = BENCH / "phase3_leakage_free_ml" / "features" / "phase3_feature_blocks.npz"
SPLITS = BENCH / "splits"
CKPTS = BENCH / "final_model_selection" / "checkpoints"
OUT = ROOT / "artifact"
LOGS = ROOT / "logs"
for d in (OUT, LOGS):
    d.mkdir(parents=True, exist_ok=True)

REPRESENTATION = "nonadd_raw"
K = 580
MODEL = "XGB"
FROZEN_SEED = 42

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    t0 = time.time()
    print("=" * 78)
    print("  Final Model Freeze — train on all 411 pairs")
    print("=" * 78)
    print(f"  representation = {REPRESENTATION}")
    print(f"  K              = {K}")
    print(f"  model          = {MODEL}")
    print(f"  seed           = {FROZEN_SEED}")
    print(flush=True)

    z = np.load(FEATURES, allow_pickle=True)
    pairs = [str(p) for p in z["pairs"]]
    y = z["y"].astype(int)
    reactions = [str(r) for r in z["reactions"]]
    X = z[f"REF__{REPRESENTATION}"].astype(np.float64)
    n = len(pairs)
    assert X.shape == (n, len(reactions)), (X.shape, len(reactions))
    print(f"  pairs {n}  synergy {int(y.sum())}  antagonism {int((y==0).sum())}")
    print(f"  raw features {X.shape[1]}")

    # ---- frozen preprocessing, fitted on ALL 411 ----
    keep = RB.fold_keep_mask(X)
    keep = RB.fold_freq_mask(X, keep)
    kept_cols = np.flatnonzero(keep)
    thr = max(RB.MIN_FREQUENCY_ABSOLUTE, round(RB.MIN_FREQUENCY_RATIO * n))
    print(f"  zero-var + frequency filter (thr={thr}) -> {len(kept_cols)} columns")

    Xk = X.copy()
    den = np.abs(Xk[:, kept_cols]).sum(axis=1, keepdims=True)
    den[den == 0] = 1.0
    Xk[:, kept_cols] = Xk[:, kept_cols] / den

    ranked = RB.fold_rank(Xk, y, kept_cols)
    sel = ranked[:min(K, len(ranked))]
    if len(sel) != K:
        raise RuntimeError(f"only {len(sel)} features available, K={K} requested")
    print(f"  F-test ranking -> top-{K} selected")

    A = Xk[:, sel]
    assert not RB.model_specs(FROZEN_SEED, jobs=1)[MODEL]["scaled"], \
        "MODEL is expected to have scaled=False; the chain below assumes no clip/scaler"

    # ---- hyperparameters: frozen grid + frozen inner-CV protocol, on all 411 ----
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    spec = RB.model_specs(FROZEN_SEED, jobs=1)[MODEL]
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=FROZEN_SEED)
    gs = GridSearchCV(spec["build"](), spec["grid"], scoring="roc_auc",
                      cv=inner, n_jobs=1, refit=True)
    gs.fit(A, y)
    best = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in gs.best_params_.items()}
    print(f"  GridSearchCV over {spec['grid']} -> best {best}  (CV ROC-AUC {gs.best_score_:.4f})")

    # final fitted estimator
    model = spec["build"](**gs.best_params_)
    model.fit(A, y)

    # in-sample reference (optimistic by construction — recorded only as a sanity check)
    from sklearn.metrics import roc_auc_score
    in_sample = float(roc_auc_score(y, model.predict_proba(A)[:, 1]))
    print(f"  in-sample ROC-AUC (optimistic, sanity only) = {in_sample:.4f}")

    # ---- which hyperparameters did the 25-fold development procedure prefer? ----
    dev_counts = {}
    for p in sorted(CKPTS.glob("rep*_f*.json")):
        o = json.loads(p.read_text(encoding="utf-8"))
        if o.get("status") == "completed" and o.get("selected_model") == MODEL:
            kk = json.dumps(o["selected_hyperparameters"], sort_keys=True)
            dev_counts[kk] = dev_counts.get(kk, 0) + 1

    # ---- save artifact ----
    feature_names = [reactions[i] for i in sel]
    pd.DataFrame({"rank": np.arange(1, len(sel) + 1),
                  "reaction": feature_names}).to_csv(
        OUT / "final_feature_list.csv", index=False)

    pd.DataFrame({"reaction": reactions,
                  "kept_by_zerovar_and_frequency": keep}).to_csv(
        OUT / "reaction_filter_status.csv", index=False)

    art = {
        "model_kind": MODEL,
        "representation": REPRESENTATION,
        "K": K,
        "fitted_model": model,
        "selected_columns_index": sel.astype(int),          # into the 2583 reaction index
        "selected_features": feature_names,
        "kept_columns_index": kept_cols.astype(int),
        "hyperparameters": gs.best_params_,
        "grid_searched": {k: list(map(float, v)) if isinstance(v, list) else float(v)
                          for k, v in spec["grid"].items()},
        "scaled": bool(spec["scaled"]),
    }
    joblib.dump(art, OUT / "FINAL_MODEL.joblib")

    (OUT / "reaction_index.json").write_text(
        json.dumps(reactions, indent=1), encoding="utf-8")

    cfg = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frozen_configuration": {"representation": REPRESENTATION, "K": K, "model": MODEL},
        "seeds": {"frozen_seed": FROZEN_SEED,
                  "inner_cv": f"StratifiedKFold(5, shuffle=True, random_state={FROZEN_SEED})"},
        "training_data": {"n_pairs": n, "n_synergy": int(y.sum()),
                          "n_antagonism": int((y == 0).sum()),
                          "labels_source": "metadata_merged.csv INTERSECT non_additive_matrix",
                          "feature_source": str(FEATURES),
                          "row_order": "sorted drug_pair"},
        "preprocessing": {
            "order": "zero-variance -> frequency(RAW) -> row-wise L1 over survivors -> F-test ranking -> top-K",
            "zero_var_tol": RB.ZERO_VAR_TOL,
            "change_threshold": RB.CHANGE_THRESHOLD,
            "min_frequency_ratio": RB.MIN_FREQUENCY_RATIO,
            "min_frequency_absolute": RB.MIN_FREQUENCY_ABSOLUTE,
            "frequency_threshold_used": int(thr),
            "n_raw_features": int(X.shape[1]),
            "n_after_filter": int(len(kept_cols)),
            "K": K,
            "clip_and_scaler": "NOT applied (XGB spec has scaled=False)",
        },
        "hyperparameter_search": {
            "grid": {k: (list(map(float, v)) if isinstance(v, list) else v)
                     for k, v in spec["grid"].items()},
            "protocol": "GridSearchCV(StratifiedKFold(5, shuffle, seed=42), scoring=roc_auc)",
            "best": best, "best_cv_roc_auc": float(gs.best_score_),
            "note": "the grid, seed and protocol are the FROZEN ones; only the final fit "
                    "on all 411 pairs is new (the standard deployment step)",
        },
        "development_selection_counts_for_this_model": dev_counts,
        "in_sample_roc_auc_sanity_only": in_sample,
        "checksums_sha256_16": {
            "FINAL_MODEL.joblib": sha16(OUT / "FINAL_MODEL.joblib"),
            "final_feature_list.csv": sha16(OUT / "final_feature_list.csv"),
            "reaction_index.json": sha16(OUT / "reaction_index.json"),
            "run_benchmark.py": sha16(SCRIPTS / "run_benchmark.py"),
            "phase3_feature_blocks.npz": sha16(FEATURES),
            "pair_stratified_splits.json": sha16(SPLITS / "pair_stratified_splits.json"),
        },
    }
    (OUT / "final_model_config.json").write_text(json.dumps(cfg, indent=1),
                                                encoding="utf-8")
    print(f"\n  wrote {OUT/'FINAL_MODEL.joblib'}")
    print(f"  wrote {OUT/'final_feature_list.csv'} ({len(feature_names)} features)")
    print(f"  wrote {OUT/'final_model_config.json'}")
    print(f"  elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
