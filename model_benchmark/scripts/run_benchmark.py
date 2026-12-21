"""
Step 6b — the leakage-free (fold-contained) benchmark engine.

Every cell of the design is `rule x feature-set x model`. For every cell, and for
every fold, ALL data-dependent steps are fitted on the TRAINING fold only:

    train fold -> zero-variance filter
               -> frequency filter
               -> feature ranking (label-aware)
               -> Top-K selection
               -> ClipOutliers percentiles
               -> StandardScaler
               -> model fit
    val fold   -> apply the SAME frozen transforms -> predict

This is the only substantive difference from the legacy pipeline, whose filters,
ranking and Top-K were computed once on all 411 samples (see README_411_baseline.md
section 3, leakage items L1-L4).

Hard rules honoured here:
  * Splits are read from `splits/*.json`; they are defined on the 411 REAL pairs.
    The five rules share the identical fold assignment. A (pair, rule) record can
    never land in train and test simultaneously, because folds are keyed by pair.
  * MOMA parameters, fitness->activity mapping and the gene rules are NOT touched.
  * Unlabelled combinations are not used anywhere.

ENVIRONMENT NOTE: this sandbox forbids multiprocessing pipes, so every estimator
and search runs with `n_jobs=1`. That is a constraint of the environment, not a
methodological choice; it does not affect the numbers.

Usage:
    python run_benchmark.py --protocol pair --out results/main_pair.json
    python run_benchmark.py --protocol drug --out results/main_drug.json
    python run_benchmark.py --protocol pair --smoke      # 1 repeat, few cells
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

# Thread budget. Default 1 so that a run WITHOUT the wider sandbox permission still
# works (joblib's threading backend needs named pipes, which the restricted sandbox
# denies with WinError 5). Pass --jobs -1 (or set BENCH_JOBS) to use all cores when
# the environment allows it. Measured on the real workload (222 cols, RF 4 combos x
# 5 folds): fold-level parallelism 5.2x, LR 9.4x, tree-level RF 3.2x, XGB 1.9x.
JOBS = int(os.environ.get("BENCH_JOBS", "1") or "1")
if JOBS != 1:
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = str(os.cpu_count() or 4)

from sklearn.ensemble import RandomForestClassifier          # noqa: E402
from sklearn.linear_model import LogisticRegression          # noqa: E402
from sklearn.metrics import (                                # noqa: E402
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, matthews_corrcoef, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler             # noqa: E402
from xgboost import XGBClassifier                            # noqa: E402

HERE = Path(__file__).resolve().parent          # model_benchmark/scripts/
BENCH = HERE.parent
SPLITS = BENCH / "splits"
FEATURES = BENCH / "features"
RESULTS = BENCH / "results"
LOGS = BENCH / "logs"

RULES = ["current", "dominant", "additive", "mean", "interpolation_0.5"]
SEED = 42
COMPACT_K = 120                 # legacy K, kept so "legacy vs clean" is like-for-like

# --- fold-contained preprocessing constants (mirror step3_only.py) ------------
ZERO_VAR_TOL = 0.0
CHANGE_THRESHOLD = 1e-6
MIN_FREQUENCY_RATIO = 0.1
MIN_FREQUENCY_ABSOLUTE = 5


# ============================================================ data-dependent steps
def fold_keep_mask(Xtr: np.ndarray) -> np.ndarray:
    """Zero-variance filter, fitted on train only (legacy step3_only.py:119-120)."""
    return Xtr.std(axis=0) > ZERO_VAR_TOL


def fold_freq_mask(Xtr: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Frequency filter, fitted on train only (legacy step3_only.py:123-125).

    Threshold reproduced from legacy: max(MIN_FREQUENCY_ABSOLUTE, 0.1 * n_train).
    """
    n = Xtr.shape[0]
    thr = max(MIN_FREQUENCY_ABSOLUTE, round(MIN_FREQUENCY_RATIO * n))
    freq = (np.abs(Xtr[:, keep]) > CHANGE_THRESHOLD).sum(axis=0)
    out = np.zeros_like(keep)
    out[np.flatnonzero(keep)] = freq >= thr
    return out


def fold_rank(Xtr: np.ndarray, ytr: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Rank candidate features by univariate F-statistic, computed on train only.

    DEVIATION FROM LEGACY, declared: legacy ranked by an L1-coefficient stability
    score from a nested-CV sweep over all 411 samples. Reimplementing that inside
    every fold is prohibitive, and it is itself a label-aware ranking. We use the
    one-way ANOVA F (absolute point-biserial correlation for a binary target),
    which is cheap, deterministic and fold-contained. Because ALL rules and models
    share this ranking procedure and the identical splits, the rule comparison is
    unaffected by this choice; an absolute-level comparison against legacy is
    affected and is reported as such.
    """
    A = Xtr[:, cols]
    y = ytr.astype(bool)
    mu = A.mean(axis=0)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return cols
    m1, m0 = A[y].mean(axis=0), A[~y].mean(axis=0)
    ss_b = n1 * (m1 - mu) ** 2 + n0 * (m0 - mu) ** 2
    ss_t = ((A - mu) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(ss_t > ss_b, (ss_b / 1) / ((ss_t - ss_b) / max(len(y) - 2, 1)), 0.0)
    f = np.nan_to_num(f, nan=0.0, posinf=0.0)
    order = np.argsort(-f, kind="stable")
    return cols[order]


def clip_percentiles(Xtr: np.ndarray, lo_pct=0.1, hi_pct=99.9):
    """Percentile clip bounds, fitted on train only (legacy ClipOutliers)."""
    return (np.percentile(Xtr, lo_pct, axis=0),
            np.percentile(Xtr, hi_pct, axis=0))


# ============================================================ models
def model_specs(seed: int, jobs: int = 1) -> dict:
    """Model families and their grids.

    `jobs` controls parallelism. Measured speedups on the real workload:
      * fold-level parallelism (`jobs=-1` on the search) dominates: RF 5.2x, LR 9.4x
      * tree-level parallelism (`jobs=-1` on the estimator): RF 3.2x, XGB 1.9x
    We use BOTH when jobs != 1 so the 20-core box is actually used for the
    grid search, not just the tree building.
    """
    tree_jobs = jobs
    search_jobs = jobs
    return {
        "LR": {
            "build": lambda **kw: LogisticRegression(
                penalty="l2", solver="lbfgs", max_iter=5000,
                random_state=seed, **kw),
            "grid": {"C": np.logspace(-3, 2, 21)},
            "scaled": True,
            "search_jobs": search_jobs,
        },
        "RF": {
            "build": lambda **kw: RandomForestClassifier(
                random_state=seed, n_jobs=tree_jobs, **kw),
            # trimmed from the legacy 972-combo grid for cost; trees are not the
            # emphasis of this study (the rule is), so the grid keeps the two axes
            # that matter most (depth, size)
            "grid": {"n_estimators": [300, 800], "max_depth": [None, 8]},
            "scaled": False,
            "search_jobs": search_jobs,
        },
        "XGB": {
            "build": lambda **kw: XGBClassifier(
                random_state=seed, n_jobs=tree_jobs, verbosity=0,
                eval_metric="logloss", tree_method="hist", **kw),
            "grid": {"n_estimators": [300, 800], "max_depth": [3, 6]},
            "scaled": False,
            "search_jobs": search_jobs,
        },
    }


def metrics(y: np.ndarray, proba: np.ndarray, thr: float = 0.5) -> dict:
    pred = (proba >= thr).astype(int)
    out = {
        "ROC_AUC": roc_auc_score(y, proba),
        "PR_AUC": average_precision_score(y, proba),
        "F1": f1_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
        "Accuracy": accuracy_score(y, pred),
        "Balanced_Accuracy": balanced_accuracy_score(y, pred),
    }
    return out


# ============================================================ one fold
def run_fold(Xtr_raw, ytr, Xte_raw, yte, spec, k: int, seed: int,
             select_mode: str = "topk",
             flux_cols: np.ndarray | None = None,
             preselected: np.ndarray | None = None,
             identity_cols: np.ndarray | None = None) -> dict:
    """One fold of the fold-contained pipeline, in the LEGACY ORDER.

    select_mode:
        "topk"   — filter/rank the whole matrix as given (identity_only, combo_raw).
        "all"    — flux path: `flux_cols` names the flux columns; the zero-variance
                   and frequency filters run on the RAW values, the surviving flux
                   columns are L1-normalised with the TRAIN row sum over exactly
                   those columns, then the F-rank picks the top-k from the flux
                   candidates (plus any non-flux columns).
        "quota"  — `identity_cols` (and only those) are appended AFTER the flux
                   top-k is chosen, so the identity block never competes in the
                   flux ranking. This defines identity_flux = top-K flux + 102
                   identity, exactly as specified.
    """

    if select_mode not in ("topk", "all", "quota"):
        raise ValueError(f"unknown select_mode {select_mode!r}")

    Xtr = Xtr_raw.astype(np.float64, copy=True)
    Xte = Xte_raw.astype(np.float64, copy=True)

    if preselected is not None:
        # The caller already chose the candidate columns on the RAW training fold
        # (used by the ablation, which needs per-block quotas). We only apply the
        # flux L1 here — the caller must NOT have normalised anything yet.
        cand = np.asarray(preselected)
        n_candidates = int(len(cand))
        if flux_cols is not None and len(flux_cols):
            den_tr = np.abs(Xtr[:, flux_cols]).sum(axis=1, keepdims=True)
            den_tr[den_tr == 0] = 1.0
            Xtr[:, flux_cols] = Xtr[:, flux_cols] / den_tr
            den_te = np.abs(Xte_raw.astype(np.float64)[:, flux_cols]).sum(
                axis=1, keepdims=True)
            den_te[den_te == 0] = 1.0
            Xte[:, flux_cols] = Xte[:, flux_cols] / den_te
    elif select_mode in ("all", "quota"):
        # self-selecting flux path: run the legacy chain on the raw values
        if flux_cols is None:
            raise ValueError("select_mode='all'/'quota' needs flux_cols")
        sub = Xtr[:, flux_cols]
        kp = fold_keep_mask(sub)
        kp = fold_freq_mask(sub, kp)
        kept_flux = flux_cols[np.flatnonzero(kp)]
        if len(kept_flux) == 0:
            kept_flux = np.asarray(flux_cols)
        den_tr = np.abs(Xtr[:, kept_flux]).sum(axis=1, keepdims=True)
        den_tr[den_tr == 0] = 1.0
        Xtr[:, kept_flux] = Xtr[:, kept_flux] / den_tr
        den_te = np.abs(Xte_raw.astype(np.float64)[:, kept_flux]).sum(
            axis=1, keepdims=True)
        den_te[den_te == 0] = 1.0
        Xte[:, kept_flux] = Xte[:, kept_flux] / den_te
        if select_mode == "all":
            non_flux = np.setdiff1d(np.arange(Xtr.shape[1]), flux_cols)
            cand = np.concatenate([kept_flux, non_flux])
            nz = Xtr[:, cand].std(axis=0) > ZERO_VAR_TOL
            cand = cand[nz] if nz.any() else cand
        else:
            cand = kept_flux           # identity is NOT a candidate here
        n_candidates = int(len(cand))
    elif select_mode == "topk":
        keep = fold_keep_mask(Xtr)
        keep = fold_freq_mask(Xtr, keep)
        cand = np.flatnonzero(keep)
        if len(cand) == 0:
            cand = np.arange(Xtr.shape[1])
        n_candidates = int(len(cand))
    else:
        # self-selecting flux path: run the legacy chain on the raw values
        if flux_cols is None:
            raise ValueError("select_mode='all' needs flux_cols")
        sub = Xtr[:, flux_cols]
        kp = fold_keep_mask(sub)
        kp = fold_freq_mask(sub, kp)
        kept_flux = flux_cols[np.flatnonzero(kp)]
        if len(kept_flux) == 0:
            kept_flux = np.asarray(flux_cols)
        den_tr = np.abs(Xtr[:, kept_flux]).sum(axis=1, keepdims=True)
        den_tr[den_tr == 0] = 1.0
        Xtr[:, kept_flux] = Xtr[:, kept_flux] / den_tr
        den_te = np.abs(Xte_raw.astype(np.float64)[:, kept_flux]).sum(
            axis=1, keepdims=True)
        den_te[den_te == 0] = 1.0
        Xte[:, kept_flux] = Xte[:, kept_flux] / den_te
        non_flux = np.setdiff1d(np.arange(Xtr.shape[1]), flux_cols)
        cand = np.concatenate([kept_flux, non_flux])
        nz = Xtr[:, cand].std(axis=0) > ZERO_VAR_TOL
        cand = cand[nz] if nz.any() else cand
        n_candidates = int(len(cand))

    ranked = fold_rank(Xtr, ytr, cand)
    sel = ranked[:min(k, len(ranked))]
    if select_mode == "quota":
        # identity columns join AFTER the flux top-k: they never enter the ranking,
        # so they can neither be crowded out nor displace a flux feature.
        if identity_cols is None or len(identity_cols) == 0:
            raise ValueError("select_mode='quota' needs identity_cols")
        sel = np.concatenate([np.asarray(identity_cols), sel])
    A, B = Xtr[:, sel], Xte[:, sel]
    if spec["scaled"]:
        lo, hi = clip_percentiles(A)
        A = np.clip(np.nan_to_num(A), lo, hi)
        B = np.clip(np.nan_to_num(B), lo, hi)
        sc = StandardScaler().fit(A)
        A, B = sc.transform(A), sc.transform(B)

    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(spec["build"](), spec["grid"], scoring="roc_auc",
                      cv=inner, n_jobs=spec.get("search_jobs", 1), refit=True)
    gs.fit(A, ytr)
    proba = gs.predict_proba(B)[:, 1]

    return {
        "proba": proba,
        "n_candidates": n_candidates,
        "n_selected": int(len(sel)),
        "best_params": {k2: (float(v) if isinstance(v, (int, float, np.floating))
                             else v) for k2, v in gs.best_params_.items()},
    }


# ============================================================ checkpointing
# A run of this benchmark costs hours. Writing only at the end (the original
# design) means any interruption — crash, shutdown, Ctrl-C — loses everything.
# So every FOLD result is appended to a JSONL checkpoint and flushed+fsynced as
# soon as it is produced. A 5-fold cell therefore risks ~one fold (~12 s), not
# the whole cell, and `--resume` picks up from the last completed fold.

def ckpt_append(path: Path, obj: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def ckpt_load(path: Path) -> tuple[dict, set, set]:
    """Return (fold_records, completed_folds, completed_cells)."""
    folds: dict = {}
    cells: set = set()
    if not path.exists():
        return folds, set(), cells
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:      # torn last line after a hard kill
            continue
        if not isinstance(o, dict):       # a valid JSON scalar is not a record
            continue
        if o.get("t") == "fold":
            folds[(o["key"], o["fold"])] = o
        elif o.get("t") == "cell":
            cells.add(o["key"])
    return folds, set(folds), cells


def write_json_atomic(path: Path, payload: dict) -> None:
    """Never leave a truncated file behind if the machine dies mid-write."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


# ============================================================ driver
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["pair", "drug"], default="pair")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--k", type=int, default=COMPACT_K)
    ap.add_argument("--cells", default=None,
                    help="comma-separated feature sets to run, e.g. "
                         "'identity_only,flux_only,identity_flux' (default: all)")
    ap.add_argument("--limit-cells", type=int, default=None,
                    help="run only the first N (rule, feature_set) cells — for tests")
    ap.add_argument("--resume", action="store_true",
                    help="reuse the checkpoint that sits next to --out and skip "
                         "folds already computed")
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="disable incremental checkpointing (not recommended)")
    ap.add_argument("--jobs", type=int, default=JOBS,
                    help="threads for estimator + grid search (-1 = all cores). "
                         "Needs the wider sandbox permission; 1 (default) always works")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else RESULTS / f"main_{args.protocol}.json"
    if not out_path.is_absolute():
        s = str(out_path).replace("\\", "/")
        if s.startswith("results/"):
            s = s[len("results/"):]
        out_path = RESULTS / s
    out_path.parent.mkdir(parents=True, exist_ok=True)

    z = np.load(FEATURES / "feature_blocks.npz", allow_pickle=True)
    pairs = list(z["pairs"])
    y = z["y"].astype(int)
    didx_a, didx_b = z["drug_a_idx"], z["drug_b_idx"]
    n_drugs = len(z["drugs"])
    n = len(pairs)

    # ---- feature sets: reuses ONLY the representations that already existed ----
    def identity() -> np.ndarray:
        E = np.zeros((n, 2 * n_drugs), dtype=np.float32)
        E[np.arange(n), didx_a] = 1.0
        E[np.arange(n), n_drugs + didx_b] = 1.0
        return E

    IDENT = identity()
    FEATURE_SETS = {}
    # Selection must see RAW values (legacy order: filter on raw, normalise after),
    # so the flux sources here are the UN-normalised non-additive deltas. The
    # identity block is 0/1 and is never normalised.
    N_FLUX = int(z[f"{RULES[0]}__nonadd_raw"].shape[1])
    N_IDENT = int(IDENT.shape[1])
    # which columns of each feature set are flux (and therefore normalised)
    FLUX_COLS = {
        "flux_only": np.arange(N_FLUX),
        "identity_flux": np.arange(N_IDENT, N_IDENT + N_FLUX),
    }
    IDENT_COLS = np.arange(N_IDENT)
    for r in RULES:
        raw = z[f"{r}__nonadd_raw"].astype(np.float64)
        FEATURE_SETS[(r, "identity_only")] = IDENT.astype(np.float64)
        FEATURE_SETS[(r, "flux_only")] = raw
        FEATURE_SETS[(r, "identity_flux")] = np.hstack(
            [IDENT.astype(np.float64), raw])
        FEATURE_SETS[(r, "combo_raw")] = z[f"{r}__combo_raw"].astype(np.float64)

    specs = model_specs(SEED, jobs=args.jobs)

    if args.protocol == "pair":
        spec = json.loads((SPLITS / "pair_stratified_splits.json").read_text())
        reps = spec["repeats"]
        if args.smoke:
            reps = reps[:1]
        elif args.repeats:
            reps = reps[:args.repeats]
        fold_iter = [("rep%d_f%d" % (ri, fi), tr, te)
                     for ri, folds in enumerate(reps)
                     for fi, te in enumerate(folds)
                     for tr in [sorted(set(range(n)) - set(te))]]
    else:
        spec = json.loads((SPLITS / "drug_disjoint_splits.json").read_text())
        pidx = {p: i for i, p in enumerate(pairs)}
        fold_iter = []
        for f in spec["folds"]:
            te = [pidx[p] for p in f["test_pairs"]]
            tr = [pidx[p] for p in f["train_pairs"]]
            fold_iter.append((f"fold{f['fold']}", tr, te))

    cells = [(r, fs) for r in RULES
             for fs in ["identity_only", "flux_only", "identity_flux",
                        "flux_raw_l1norm", "combo_raw"]]
    if args.cells:
        want = {c.strip() for c in args.cells.split(",") if c.strip()}
        cells = [(r, fs) for (r, fs) in cells if fs in want]
    models = list(specs)
    if args.smoke:
        cells = [("current", "flux_only"), ("current", "identity_only")]
        models = ["LR"]

    if args.limit_cells:
        cells = cells[:args.limit_cells]

    total = len(cells) * len(models) * len(fold_iter)
    ckpt_path = out_path.with_suffix(".partial.jsonl")
    use_ckpt = not args.no_checkpoint

    print("=" * 78)
    print(f"  LEAKAGE-FREE BENCHMARK — protocol={args.protocol}")
    print("=" * 78)
    print(f"  pairs={n}  labels syn={int(y.sum())} ant={int((y==0).sum())}")
    print(f"  cells={len(cells)}  models={models}  folds={len(fold_iter)}")
    print(f"  total fits={total}   Top-K={args.k}   seed={SEED}   n_jobs=1")
    print(f"  in-fold steps: zero-var -> freq -> F-rank -> topK -> clip -> scale -> fit")
    print(f"  checkpoint : {ckpt_path.name} "
          f"({'on' if use_ckpt else 'OFF'}, fsync per fold)")

    # ---------------- resume ----------------
    done_folds: set = set()
    done_cells: set = set()
    fold_store: dict = {}
    if use_ckpt and args.resume:
        fold_store, done_folds, done_cells = ckpt_load(ckpt_path)
        print(f"  RESUME     : {len(done_cells)} cells / {len(done_folds)} folds "
              f"already on disk")

    records, per_sample = [], {}
    t0 = time.time()
    done = 0
    skipped_folds = 0
    skipped_cells = 0
    for (rule, fs_name) in cells:
        X = FEATURE_SETS[(rule, fs_name)].astype(np.float64)
        for model_name in models:
            s = specs[model_name]
            key = f"{rule}|{fs_name}|{model_name}"
            if key in done_cells:
                skipped_cells += 1
                print(f"  [ skip ] {key:45s} (cell already complete)")
                continue

            probs = {fid: np.full(len(te), np.nan) for fid, _, te in fold_iter}
            diag = []
            for fid, tr, te in fold_iter:
                if len(set(y[tr])) < 2 or len(te) == 0:
                    continue
                prev = fold_store.get((key, fid))
                if prev is not None:
                    # already computed in an earlier session: reuse verbatim so a
                    # resumed run produces exactly the same numbers
                    probs[fid] = np.asarray(prev["proba"], dtype=float)
                    diag.append({"fold": fid, "n_cand": prev["n_cand"],
                                 "n_sel": prev["n_sel"],
                                 "best_params": prev["best_params"]})
                    skipped_folds += 1
                    continue
                # Legacy order, applied per feature set:
                #   flux_only / identity_flux -> keep the raw frequency survivors,
                #     L1-normalise them with the TRAINING row sum over exactly those
                #     columns, then let run_fold rank and take the top-k.
                #   identity_only -> 0/1, never normalised.
                #   combo_raw -> raw combination flux, normalised for consistency.
                Atr, Ate = X[tr], X[te]
                if fs_name == "identity_flux":
                    # quota mode: 102 identity + top-120 flux = 222, with identity
                    # excluded from the flux ranking entirely (per the fixed spec)
                    res = run_fold(Atr, y[tr], Ate, y[te], s, args.k, SEED,
                                   select_mode="quota",
                                   flux_cols=FLUX_COLS["identity_flux"],
                                   identity_cols=IDENT_COLS)
                elif fs_name == "flux_only":
                    res = run_fold(Atr, y[tr], Ate, y[te], s, args.k, SEED,
                                   select_mode="all",
                                   flux_cols=FLUX_COLS["flux_only"])
                elif fs_name == "combo_raw":
                    res = run_fold(Atr, y[tr], Ate, y[te], s, args.k, SEED,
                                   select_mode="all",
                                   flux_cols=np.arange(Atr.shape[1]))
                else:
                    res = run_fold(Atr, y[tr], Ate, y[te], s, args.k, SEED)
                del Atr, Ate
                probs[fid] = res["proba"]
                diag.append({"fold": fid, "n_cand": res["n_candidates"],
                             "n_sel": res["n_selected"],
                             "best_params": res["best_params"]})
                done += 1
                if use_ckpt:
                    ckpt_append(ckpt_path, {
                        "t": "fold", "key": key, "rule": rule,
                        "feature_set": fs_name, "model": model_name,
                        "fold": fid, "proba": res["proba"].tolist(),
                        "n_cand": res["n_candidates"], "n_sel": res["n_selected"],
                        "best_params": res["best_params"], "n_test": len(te),
                    })

            # aggregate per pair: mean over only the folds that pair took part in
            accum = np.zeros(n)
            counts = np.zeros(n, dtype=int)
            for fid, tr, te in fold_iter:
                p = probs[fid]
                if len(p) == len(te) and np.isfinite(p).all():
                    accum[te] += p
                    counts[te] += 1
            assert (counts > 0).all(), (
                f"{key}: {(counts == 0).sum()} pairs were never in any test fold")
            P = accum / counts
            m_ = metrics(y, P)
            # per-fold metrics for mean +- SD
            per_fold = []
            for fid, tr, te in fold_iter:
                if len(te) and len(set(y[te])) == 2:
                    per_fold.append(metrics(y[te], probs[fid]))
            for kk in list(m_.keys()):
                vals = np.array([p[kk] for p in per_fold])
                m_[f"{kk}_fold_mean"] = float(vals.mean())
                m_[f"{kk}_fold_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

            rec = {"rule": rule, "feature_set": fs_name, "model": model_name,
                   "protocol": args.protocol, "K": args.k, "seed": SEED,
                   "n_folds": len(per_fold), "n_features_in": int(X.shape[1]),
                   "median_n_selected": int(np.median([d["n_sel"] for d in diag]))
                   if diag else 0, **m_}
            records.append(rec)
            per_sample[key] = P
            if use_ckpt:
                ckpt_append(ckpt_path, {"t": "cell", "key": key, "record": rec,
                                        "proba": P.tolist()})
            print(f"  [{done:>5d}/{total}] {key:45s} "
                  f"ROC={m_['ROC_AUC']:.4f} MCC={m_['MCC']:+.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    # ---------------- rebuild the full payload from the checkpoint ----------------
    # Doing this from disk (not from memory) means a resumed run produces exactly
    # the same final file as an uninterrupted one.
    if use_ckpt and ckpt_path.exists():
        records, per_sample = [], {}
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(o, dict):
                continue
            if o.get("t") == "cell":
                records.append(o["record"])
                per_sample[o["key"]] = o["proba"]
        seen = set()
        uniq = []
        for r in records:
            k = f"{r['rule']}|{r['feature_set']}|{r['model']}"
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        records = uniq
        print(f"\n  rebuilt from checkpoint: {len(records)} cells")

    payload = {
        "protocol": args.protocol, "K": args.k, "seed": SEED,
        "n_pairs": n, "records": records,
        "per_sample": per_sample,
        "pairs": pairs, "y": y.tolist(),
        "elapsed_s": time.time() - t0, "n_fits": done,
        "checkpoint": str(ckpt_path.name) if use_ckpt else None,
    }
    write_json_atomic(out_path, payload)
    print(f"\n  wrote {out_path}  ({out_path.stat().st_size/1e6:.2f} MB, "
          f"{len(records)} cells, {done} fits this session, "
          f"{skipped_folds} folds reused, {skipped_cells} cells skipped, "
          f"{time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
