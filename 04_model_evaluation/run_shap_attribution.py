# -*- coding: utf-8 -*-
"""
run_shap_attribution.py —— 冻结二分类模型 FINAL_MODEL 的精确 TreeSHAP 归因（纯计算，无绘图）

本脚本是模型可解释性评估中纯计算部分的独立抽取，数值逐字一致（float64，不转 float32）。
注意：这里用的是二分类冻结模型（K=580, kept=973）。

方法：XGBoost 原生 pred_contribs = 精确 TreeSHAP（与 shap.TreeExplainer 等价）。
预处理：按 joblib 内冻结索引 —— 取 kept_columns_index 列 -> 行 L1 归一化
        -> 取 selected_columns_index 列（XGB scaled=False，无 clip/scaler）。
自检：TreeSHAP 可加性恒等式 max|sum(SHAP)+bias-margin|（应 ~1e-7 量级）。

只读输入：
    models/FINAL_MODEL.joblib
    models/reaction_index.json
    model_benchmark/features/feature_blocks.npz   (current__nonadd_raw, y)
    data/reaction_subsystem_mapping.csv
写出（data/outputs/shap/）：
    shap_reactions.csv, shap_subsystems.csv, run_shap_attribution_report.txt
不重训、不修改任何冻结文件。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

sys.stdout.reconfigure(line_buffering=True)
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "data"
MODELS = REPO / "models"
BENCH = REPO / "model_benchmark"
BLOCKS = BENCH / "features" / "feature_blocks.npz"
MAP = DATA / "reaction_subsystem_mapping.csv"
OUT = DATA / "outputs" / "shap"
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "run_shap_attribution_report.txt", "w", encoding="utf-8")


def w(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")
    LOG.flush()


# ------------------------------------------------------------------ features
art = joblib.load(MODELS / "FINAL_MODEL.joblib")
assert art["model_kind"] == "XGB" and art["K"] == 580, "expect binary frozen XGB (K=580)"
assert not art["scaled"], "frozen XGB expects no clip/scaler"
sel = np.asarray(art["selected_columns_index"])
kept = np.asarray(art["kept_columns_index"])
model = art["fitted_model"]
w("frozen model loaded | kept %d | selected %d" % (len(kept), len(sel)))

z = np.load(BLOCKS, allow_pickle=True)
X = z["current__nonadd_raw"].astype(np.float64)
y = z["y"].astype(int)
Xk = X[:, kept].copy()
den = np.abs(Xk).sum(axis=1, keepdims=True)
den[den == 0] = 1.0
Xk = Xk / den
pos = {int(c): i for i, c in enumerate(kept)}
sel_pos = np.array([pos[int(c)] for c in sel])
Xs = Xk[:, sel_pos]
w("feature matrix | n_pairs %d | n_features %d | synergy %d / antagonism %d"
  % (len(y), Xs.shape[1], int((y == 1).sum()), int((y == 0).sum())))

# ------------------------------------------------------------------ TreeSHAP
dmat = xgb.DMatrix(Xs)
contrib = model.get_booster().predict(dmat, pred_contribs=True)
shap = contrib[:, :-1]
assert shap.shape == Xs.shape, (shap.shape, Xs.shape)
margin = model.get_booster().predict(dmat, output_margin=True)
err = float(np.abs(shap.sum(axis=1) + contrib[:, -1] - margin).max())
w("TreeSHAP identity check (max |sum+bias-margin|): %.2e" % err)

rx = json.loads((MODELS / "reaction_index.json").read_text())
mp = pd.read_csv(MAP).set_index("position")
feat_rx = [rx[int(i)] for i in sel]
feat_name = [mp.loc[int(i), "reaction_name"] for i in sel]
feat_sub = [str(mp.loc[int(i), "subsystem"]) for i in sel]

rec = pd.DataFrame({
    "col": np.arange(len(sel)),
    "reaction_id": feat_rx,
    "reaction_name": feat_name,
    "subsystem": feat_sub,
    "n_pairs": len(y),
    "mean_abs_shap": np.abs(shap).mean(axis=0),
    "mean_signed_shap": shap.mean(axis=0),
    "mean_signed_shap_synergy": shap[y == 1].mean(axis=0),
    "mean_signed_shap_antagonism": shap[y == 0].mean(axis=0),
    "mean_abs_shap_synergy": np.abs(shap[y == 1]).mean(axis=0),
    "mean_abs_shap_antagonism": np.abs(shap[y == 0]).mean(axis=0),
})
rec = rec.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
rec.to_csv(OUT / "shap_reactions.csv", index=False)

sub = (rec.groupby("subsystem")
          .agg(n_selected=("reaction_id", "size"),
               sum_signed_synergy=("mean_signed_shap_synergy", "sum"),
               sum_signed_antagonism=("mean_signed_shap_antagonism", "sum"),
               sum_signed_all=("mean_signed_shap", "sum"),
               sum_abs_shap=("mean_abs_shap", "sum"),
               mean_abs_shap=("mean_abs_shap", "mean"))
          .reset_index())
sub["class_contrast"] = sub["sum_signed_synergy"] - sub["sum_signed_antagonism"]
sub = sub.sort_values("class_contrast", ascending=False).reset_index(drop=True)
sub.to_csv(OUT / "shap_subsystems.csv", index=False)

w("")
w("top reactions by mean |SHAP|:")
w(rec.head(10)[["reaction_id", "subsystem", "mean_abs_shap"]].round(4).to_string(index=False))
w("")
w("top subsystems by signed class contrast:")
w(sub.head(12)[["subsystem", "n_selected", "sum_signed_synergy",
                "sum_signed_antagonism"]].round(3).to_string(index=False))
w("")
w("saved: %s" % (OUT / "shap_reactions.csv"))
w("saved: %s" % (OUT / "shap_subsystems.csv"))
LOG.close()
print("DONE")
