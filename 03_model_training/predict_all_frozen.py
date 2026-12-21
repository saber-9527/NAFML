# -*- coding: utf-8 -*-
"""
predict_all_frozen.py —— 用冻结模型 FINAL_MODEL.joblib 对全部非训练 MOMA 组合打分

范围：continuous_bounded_moma_all 中两药单药 profile 齐全的组合（5,565 对）
      排除 411 训练集 -> 5,154 个非训练对
模型：直接加载 models/FINAL_MODEL.joblib（XGB, K=580, nonadd_raw），不重训。
特征：nonadd_raw = combo_delta_flux - single_a - single_b（2,583 反应）
预处理：按 joblib 内冻结索引执行 —— 取 kept_columns_index 列 -> 行 L1 归一化
        -> 取 selected_columns_index 列（XGB scaled=False，无 clip/scaler）。
输出：pred_all_frozen.csv（全部非训练对，按 P(synergy) 降序，保留分数列）
只读训练资产，不修改任何冻结文件。
"""
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "data"
MODELS = REPO / "models"
OUT = DATA / "outputs" / "predictions"
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "predict_all_frozen_report.txt", "w", encoding="utf-8")


def w(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")
    LOG.flush()


def norm(x):
    return re.sub(r"[\s\-\._]", "", str(x).strip().lower())


NAME_FIX = {"CLARITHROMYCIN": "CLARYTHROMYCIN"}

# ---------- 加载冻结产物 ----------
art = joblib.load(MODELS / "FINAL_MODEL.joblib")
assert art["model_kind"] == "XGB" and art["K"] == 580
assert not art["scaled"], "frozen XGB expects no clip/scaler"
model = art["fitted_model"]
kept = np.asarray(art["kept_columns_index"], dtype=int)
sel = np.asarray(art["selected_columns_index"], dtype=int)
rx = json.loads((MODELS / "reaction_index.json").read_text())
w("frozen model loaded | kept %d | selected %d | reactions %d" % (len(kept), len(sel), len(rx)))

# ---------- 特征构建 ----------


def flux_map(d):
    return {f.name.replace("_FLUX.csv", "").upper(): f for f in d.glob("*_FLUX.csv")}


singles = {}
for drug, f in flux_map(DATA / "continuous_bounded_moma_single").items():
    dd = pd.read_csv(f, usecols=["Reaction", "ΔFlux"])
    singles[drug] = dd.set_index("Reaction")["ΔFlux"].reindex(rx).to_numpy(dtype=np.float64)
combos = flux_map(DATA / "continuous_bounded_moma_all")
w("singles %d | combos %d" % (len(singles), len(combos)))

pairs, X = [], []
for key, f in combos.items():
    if "__" not in key:
        continue
    a, b = key.split("__", 1)
    fa = singles.get(NAME_FIX.get(a, a))
    fb = singles.get(NAME_FIX.get(b, b))
    if fa is None or fb is None:
        continue
    dd = pd.read_csv(f, usecols=["Reaction", "ΔFlux"])
    c = dd.set_index("Reaction")["ΔFlux"].reindex(rx).to_numpy(dtype=np.float64)
    if not (np.isfinite(c).all() and np.isfinite(fa).all() and np.isfinite(fb).all()):
        continue
    pairs.append(key)
    X.append(c - fa - fb)
X = np.vstack(X)
w("成功构建特征: %d 对 | 形状 %s" % (len(pairs), X.shape))

# ---------- 排除 411 ----------
nz = pd.read_csv(DATA / "non_additive_matrix" / "non_additive_normalized.csv", usecols=["drug_pair"])
TR = {frozenset([norm(x) for x in str(k).split("__")]) for k in nz["drug_pair"]}
keys = [frozenset([norm(x) for x in p.split("__")]) for p in pairs]
is_tr = np.array([k in TR for k in keys])
w("411 训练对命中: %d | 非训练: %d" % (int(is_tr.sum()), int((~is_tr).sum())))
Xnt = X[~is_tr]
pairs_nt = [p for p, m in zip(pairs, ~is_tr) if m]

# ---------- 冻结预处理 + 打分 ----------
pos = {int(c): i for i, c in enumerate(kept)}
sel_pos = [pos[int(c)] for c in sel]


def transform(Xin):
    Xk = Xin[:, kept]
    den = np.abs(Xk).sum(axis=1, keepdims=True)
    den[den == 0] = 1.0
    Xk = Xk / den
    return Xk[:, sel_pos]


proba = model.predict_proba(transform(Xnt))[:, 1]
res = pd.DataFrame({"moma_pair": pairs_nt,
                    "drugA": [p.split("__")[0] for p in pairs_nt],
                    "drugB": [p.split("__")[1] for p in pairs_nt],
                    "proba_frozen": proba})
res = res.sort_values("proba_frozen", ascending=False).reset_index(drop=True)
res.insert(0, "rank", range(1, len(res) + 1))
res.to_csv(OUT / "pred_all_frozen.csv", index=False, encoding="utf-8-sig")
w("")
w("已写出 pred_all_frozen.csv: %d 行（按 P(synergy) 降序）" % len(res))
for thr in [0.99, 0.95, 0.9]:
    w("  proba_frozen >= %.2f : %d 对" % (thr, int((res["proba_frozen"] >= thr).sum())))
LOG.close()
print("DONE")