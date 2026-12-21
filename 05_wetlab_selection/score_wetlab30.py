# -*- coding: utf-8 -*-
"""
score_wetlab30.py —— 用 M0–M4 五个模型给 Wetlab_30_star_design_v5 打分

输入: data/wetlab/Wetlab_30_star_design_v5_CN.csv  (30 对, 含旧模型分)
模型: M0..M4, 定义与 fit_full/transform 逐字复制自 multi_model_candidates.py
      (同一冻结框架: nonadd_raw, K=580, XGB max_depth=6/n_estimators=300, seed=42)
      M0 = 纯411 ; M1..M4 = 411+157 @ w=0.1/0.2/0.3/1.0 (157 对为标注真阴性)

特征: nonadd_raw = combo - single_a - single_b, 反应顺序 = models/reaction_index.json
输出: data/outputs/predictions/wetlab30_scored.csv + wetlab30_scored_report.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from xgboost import XGBClassifier

sys.stdout.reconfigure(line_buffering=True)
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "data"
MODEL_DIR = REPO / "models"
BENCH = REPO / "model_benchmark"
OUT = DATA / "outputs" / "predictions"
OUT.mkdir(parents=True, exist_ok=True)
SRC = DATA / "wetlab" / "Wetlab_30_star_design_v5_CN.csv"
LOG = open(OUT / "wetlab30_scored_report.txt", "w", encoding="utf-8")


def w(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")
    LOG.flush()


def norm(x):
    return re.sub(r"[\s\-\._]", "", str(x).strip().lower())


SEED, K = 42, 580
CHANGE_THR, MIN_FREQ_RATIO, MIN_FREQ_ABS = 1e-6, 0.1, 5
NAME_FIX = {"CLARITHROMYCIN": "CLARYTHROMYCIN"}

# ---------------- 特征构建 ----------------
rx = json.loads((MODEL_DIR / "reaction_index.json").read_text())


def flux_map(d):
    return {f.name.replace("_FLUX.csv", "").upper(): f for f in d.glob("*_FLUX.csv")}


singles = {}
for drug, f in flux_map(DATA / "continuous_bounded_moma_single").items():
    d = pd.read_csv(f, usecols=["Reaction", "ΔFlux"])
    singles[drug] = d.set_index("Reaction")["ΔFlux"].reindex(rx).to_numpy(dtype=np.float64)
combos = flux_map(DATA / "continuous_bounded_moma_all")
w("singles %d | combos %d | reactions %d" % (len(singles), len(combos), len(rx)))


def build(a, b):
    fa = singles.get(NAME_FIX.get(a.upper(), a.upper()))
    fb = singles.get(NAME_FIX.get(b.upper(), b.upper()))
    cf = combos.get("%s__%s" % (a.upper(), b.upper())) or combos.get("%s__%s" % (b.upper(), a.upper()))
    if fa is None or fb is None or cf is None:
        return None
    d = pd.read_csv(cf, usecols=["Reaction", "ΔFlux"])
    c = d.set_index("Reaction")["ΔFlux"].reindex(rx).to_numpy(dtype=np.float64)
    if not (np.isfinite(c).all() and np.isfinite(fa).all() and np.isfinite(fb).all()):
        return None
    return c - fa - fb


# ---------------- 读 30 对 ----------------
src = pd.read_csv(SRC, encoding="utf-8-sig")
w("读入设计: %d 对" % len(src))

cands, meta, missing = [], [], []
for _, r in src.iterrows():
    a, b = str(r["锚点"]).upper(), str(r["搭档"]).upper()
    v = build(a, b)
    if v is None:
        missing.append((r["Rank"], r["组合"]))
        continue
    cands.append(v)
    meta.append({"Rank": int(r["Rank"]), "组合": r["组合"], "药A": a, "药B": b,
                 "机制组合": r.get("机制组合", ""), "旧模型分": r.get("模型分", np.nan),
                 "旧校准分": r.get("校准分", np.nan)})
w("特征构建成功: %d | 失败: %d" % (len(cands), len(missing)))
for m in missing:
    w("  !! 缺 MOMA: %s %s" % m)
Xc = np.vstack(cands)

# ---------------- 训练数据 ----------------
z = np.load(BENCH / "features" / "feature_blocks.npz", allow_pickle=True)
X411 = z["current__nonadd_raw"].astype(np.float64)
y411 = z["y"].astype(int)
ext = np.load(DATA / "ext_157_nonadd_raw.npz", allow_pickle=True)
X157 = ext["X_nonadd_raw"].astype(np.float64)
n411, n157 = len(y411), len(X157)


def fit_full(X, y, sw=None):
    """全量拟合（预处理在全量上做，用于预测新样本）。"""
    n = X.shape[0]
    keepv = X.var(axis=0) > 0
    Xk = X[:, keepv]
    ik = np.where(keepv)[0]
    freq = (np.abs(Xk) > CHANGE_THR).sum(axis=0)
    thr = max(MIN_FREQ_ABS, int(round(MIN_FREQ_RATIO * n)))
    m = freq >= thr
    Xk = Xk[:, m]; ik = ik[m]
    den = np.abs(Xk).sum(axis=1, keepdims=True); den[den == 0] = 1.0
    Xk = Xk / den
    f, _ = st.f_oneway(*[Xk[y == c] for c in np.unique(y)])
    f = np.nan_to_num(f, nan=-np.inf)
    sel = np.argsort(-f)[:min(K, Xk.shape[1])]
    isel = ik[sel]
    clf = XGBClassifier(max_depth=6, n_estimators=300, random_state=SEED, n_jobs=1,
                        eval_metric="logloss", tree_method="hist", verbosity=0)
    clf.fit(Xk[:, sel], y, sample_weight=sw)
    return clf, ik, isel


def transform(X, ik, isel):
    Xk = X[:, ik]
    den = np.abs(Xk).sum(axis=1, keepdims=True); den[den == 0] = 1.0
    Xk = Xk / den
    pos = {int(c): i for i, c in enumerate(ik)}
    return Xk[:, [pos[int(c)] for c in isel]]


X2 = np.vstack([X411, X157])
y2 = np.concatenate([y411, np.zeros(n157, dtype=int)])
is_ext = np.array([False] * n411 + [True] * n157)
MODELS = [("M0_411only", X411, y411, None, "纯411"),
          ("M1_w0p1", X2, y2, np.where(is_ext, 0.1, 1.0), "411+157 @w=0.1"),
          ("M2_w0p2", X2, y2, np.where(is_ext, 0.2, 1.0), "411+157 @w=0.2"),
          ("M3_w0p3", X2, y2, np.where(is_ext, 0.3, 1.0), "411+157 @w=0.3"),
          ("M4_w1p0", X2, y2, np.where(is_ext, 1.0, 1.0), "411+157 @w=1.0")]

res = pd.DataFrame(meta)
for tag, X, y, sw, desc in MODELS:
    clf, ik, isel = fit_full(X, y, sw)
    res[tag] = clf.predict_proba(transform(Xc, ik, isel))[:, 1]
    w("[%s] %s | n=%d | 30对: 中位 %.4f 最大 %.4f >=0.99 %d >=0.9 %d" % (
        tag, desc, len(y), res[tag].median(), res[tag].max(),
        int((res[tag] >= 0.99).sum()), int((res[tag] >= 0.9).sum())))

mtags = [m[0] for m in MODELS]
res["均值"] = res[mtags].mean(axis=1)
res["最小"] = res[mtags].min(axis=1)
res["n_ge099"] = (res[mtags] >= 0.99).sum(axis=1)
res["n_ge09"] = (res[mtags] >= 0.9).sum(axis=1)
res["旧模型_差"] = res["M0_411only"] - pd.to_numeric(res["旧模型分"], errors="coerce")
res = res.sort_values(["n_ge099", "均值"], ascending=False)

# 与旧模型的排序一致性
old = pd.to_numeric(res["旧模型分"], errors="coerce")
ok = old.notna()
w("")
w("与旧模型分(proba_411_fixed)的一致性, n=%d:" % int(ok.sum()))
w("  Spearman %.4f | Pearson %.4f | 平均|Δ| %.4f" % (
    st.spearmanr(res.loc[ok, "M0_411only"], old[ok]).correlation,
    st.pearsonr(res.loc[ok, "M0_411only"], old[ok])[0],
    (res.loc[ok, "M0_411only"] - old[ok]).abs().mean()))

res.to_csv(OUT / "wetlab30_scored.csv", index=False, encoding="utf-8-sig")

w("")
w("=" * 150)
w("=== 30 对 × 5 模型（按 n_ge099 降序, 再按均值降序）===")
w("=" * 150)
hdr = "%-3s %-38s %-9s %-9s %-9s %-9s %-9s %-9s %-5s %-9s" % (
    "Rk", "组合", "M0", "M1", "M2", "M3", "M4", "均值", "≥.99", "旧模型")
w(hdr)
w("-" * 150)
for _, r in res.iterrows():
    w("%-3d %-38s %-9.4f %-9.4f %-9.4f %-9.4f %-9.4f %-9.4f %-5d %-9.4f" % (
        r["Rank"], str(r["组合"])[:38], r.M0_411only, r.M1_w0p1, r.M2_w0p2,
        r.M3_w0p3, r.M4_w1p0, r["均值"], r.n_ge099,
        pd.to_numeric(r["旧模型分"], errors="coerce")))

w("")
w("=== 分档统计 ===")
for tag in mtags:
    w("  %-11s >=0.99: %2d | >=0.95: %2d | >=0.9: %2d | >=0.5: %2d | 中位 %.4f" % (
        tag, int((res[tag] >= 0.99).sum()), int((res[tag] >= 0.95).sum()),
        int((res[tag] >= 0.9).sum()), int((res[tag] >= 0.5).sum()), res[tag].median()))

w("")
w("=== 五模型共识 ===")
for k in range(5, -1, -1):
    sub = res[res["n_ge099"] == k]
    if len(sub):
        w("  %d/5 个模型 >=0.99 : %d 对   %s" % (
            k, len(sub), ", ".join(sub["组合"].head(6).tolist())))
w("")
w("=== 全部5个模型都 >=0.9 的对 ===")
five = res[res["n_ge09"] == 5]
w("  对数: %d" % len(five))
for _, r in five.iterrows():
    w("  %-40s 均值 %.4f | M0 %.4f | 旧 %.4f" % (
        r["组合"], r["均值"], r.M0_411only, pd.to_numeric(r["旧模型分"], errors="coerce")))

w("")
w("已写出: wetlab30_scored.csv")
LOG.close()
print("DONE")
