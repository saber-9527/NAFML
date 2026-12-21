# -*- coding: utf-8 -*-
"""Structural baseline #4 — c_ECFP4: bitwise OR of the two drugs' ECFP4.

Per drug : 1024-bit ECFP4 (Morgan radius 2, fpSize 1024)
Per pair : fp(A) OR fp(B)  -> 1024 bits (NOT the 2048-bit concatenation)
Protocol : identical to struct_maccs_or_xgb_baseline
           (4:1 stratified split SEED=60, same regularised XGB, no test-set
            hyper-parameter search, same metrics).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

RDLogger.DisableLog("rdApp.*")

# ----------------------------------------------------------------------------
SEED = 60
RADIUS = 2
NBITS = 1024
TEST_SIZE = 0.2
N_FOLDS = 5
N_REPEATS = 5

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "data"
DRUG_CSV = DATA / "411_51drugs_smiles.csv"
MATRIX = DATA / "non_additive_matrix" / "non_additive_normalized.csv"
OUTDIR = DATA / "outputs" / "ecfp4_baseline"
OUTDIR.mkdir(parents=True, exist_ok=True)

# Same regularised configuration as the MACCS OR baseline (no retuning).
PARAMS = dict(
    max_depth=1,
    learning_rate=0.1,
    n_estimators=150,
    min_child_weight=20,
    subsample=0.8,
    colsample_bytree=0.5,
    reg_lambda=50.0,
    reg_alpha=1.0,
    gamma=1.0,
    tree_method="hist",
    n_jobs=4,
    eval_metric="auc",
    random_state=SEED,
)


def build_features():
    drugs = pd.read_csv(DRUG_CSV, encoding="utf-8-sig")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=NBITS)
    fp = {}
    for name, smi in zip(drugs["Drug"], drugs["SMILES"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"unparsable SMILES: {name}")
        fp[name] = gen.GetFingerprintAsNumPy(mol).astype(np.int8)

    drug_fp = pd.DataFrame(np.vstack([fp[n] for n in drugs["Drug"]]), index=drugs["Drug"],
                           columns=[f"ecfp4_{i}" for i in range(NBITS)])

    pairs = pd.read_csv(MATRIX, usecols=["drug_pair", "label"])
    X, meta = [], []
    for _, r in pairs.iterrows():
        a, b = r["drug_pair"].split("__", 1)
        X.append(drug_fp.loc[a].values | drug_fp.loc[b].values)   # bitwise OR
        meta.append({"drug_pair": r["drug_pair"], "label": int(r["label"]),
                     "drug_a": a, "drug_b": b})
    return np.vstack(X).astype(np.float32), pd.DataFrame(meta), drug_fp


def score(y_true, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yhat, labels=[0, 1]).ravel()
    return {"n": int(len(y_true)), "auroc": float(roc_auc_score(y_true, p)),
            "auprc": float(average_precision_score(y_true, p)),
            "mcc": float(matthews_corrcoef(y_true, yhat)),
            "accuracy": float(accuracy_score(y_true, yhat)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, yhat)),
            "f1": float(f1_score(y_true, yhat)),
            "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
            "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
            "precision": float(tp / (tp + fp)) if tp + fp else float("nan"),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def bootstrap_ci(y_true, p, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    a, m = [], []
    for _ in range(n):
        s = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[s])) < 2:
            continue
        a.append(roc_auc_score(y_true[s], p[s]))
        m.append(matthews_corrcoef(y_true[s], (p[s] >= 0.5).astype(int)))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"auroc_ci95": q(a), "mcc_ci95": q(m)}


def main():
    X, meta, drug_fp = build_features()
    y = meta["label"].values
    print(f"per-drug ECFP4 bits kept: {drug_fp.shape[1]}/{NBITS} -> pair features {X.shape[1]}")
    print(f"features {X.shape}  pos {int(y.sum())} / neg {int((y == 0).sum())}")
    dup = X.shape[0] - np.unique(X, axis=0).shape[0]
    print(f"duplicate pair vectors: {dup}")

    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      stratify=y, random_state=SEED)
    print(f"train {len(idx_tr)} (pos {int(y[idx_tr].sum())})  "
          f"test {len(idx_te)} (pos {int(y[idx_te].sum())})")

    model = XGBClassifier(**PARAMS)
    model.fit(X[idx_tr], y[idx_tr])
    p_tr = model.predict_proba(X[idx_tr])[:, 1]
    p_te = model.predict_proba(X[idx_te])[:, 1]

    rep = []
    for r in range(N_REPEATS):
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + r)
        oof = np.zeros(len(y))
        for a, b in skf.split(X, y):
            oof[b] = XGBClassifier(**PARAMS).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        rep.append({"repeat": r, "auroc": float(roc_auc_score(y, oof)),
                    "mcc": float(matthews_corrcoef(y, (oof >= 0.5).astype(int)))})
    rep = pd.DataFrame(rep)

    seeds = []
    for s in range(10):
        a, b = train_test_split(np.arange(len(y)), test_size=TEST_SIZE, stratify=y, random_state=s)
        m = XGBClassifier(**{**PARAMS, "random_state": s}).fit(X[a], y[a])
        seeds.append({"seed": s,
                      "train_auroc": float(roc_auc_score(y[a], m.predict_proba(X[a])[:, 1])),
                      "test_auroc": float(roc_auc_score(y[b], m.predict_proba(X[b])[:, 1]))})
    seeds = pd.DataFrame(seeds)
    seeds["gap"] = seeds.train_auroc - seeds.test_auroc

    fpr, tpr, thr = roc_curve(y[idx_tr], p_tr)
    t_youden = float(thr[int(np.argmax(tpr - fpr))])
    res_test_youden = score(y[idx_te], p_te, thr=t_youden)

    res = {
        "seed": SEED, "representation": "c_ECFP4 = fp(A) OR fp(B), 1024-bit",
        "n_features": int(X.shape[1]), "n_total": int(len(y)),
        "n_train": int(len(idx_tr)), "n_test": int(len(idx_te)), "n_pos": int(y.sum()),
        "duplicate_pair_vectors": int(dup),
        "params": PARAMS,
        "params_source": "same as MACCS OR baseline (no retuning)",
        "threshold_youden_train": t_youden,
        "test_at_youden_threshold": res_test_youden,
        "train": score(y[idx_tr], p_tr), "test": score(y[idx_te], p_te),
        "test_bootstrap": bootstrap_ci(y[idx_te], p_te),
        "repeated_cv": {"auroc_mean": float(rep.auroc.mean()), "auroc_sd": float(rep.auroc.std(ddof=1)),
                        "mcc_mean": float(rep.mcc.mean()), "mcc_sd": float(rep.mcc.std(ddof=1))},
        "overfit_gap": {
            "train_minus_test_auroc": float(score(y[idx_tr], p_tr)["auroc"] - score(y[idx_te], p_te)["auroc"]),
            "train_minus_cv_auroc": float(score(y[idx_tr], p_tr)["auroc"] - rep.auroc.mean()),
            "seed10_gap_mean": float(seeds.gap.mean()),
            "seed10_gap_sd": float(seeds.gap.std(ddof=1)),
            "seed10_gap_max": float(seeds.gap.max()),
        },
    }

    joblib.dump(model, OUTDIR / f"model_xgb_ecfp4or_seed{SEED}.joblib")
    json.dump(PARAMS, open(OUTDIR / "params.json", "w", encoding="utf-8"), indent=1)
    json.dump(res, open(OUTDIR / "metrics.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print(json.dumps({k: res[k] for k in ("train", "test", "test_bootstrap",
                                          "repeated_cv", "overfit_gap",
                                          "threshold_youden_train", "test_at_youden_threshold")},
                     ensure_ascii=False, indent=1))
    print("saved ->", OUTDIR)


if __name__ == "__main__":
    main()
