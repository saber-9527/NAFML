# -*- coding: utf-8 -*-
"""Build Wetlab_30plus6_design_v6.csv — the v5 30-pair design UNCHANGED, with the
6 literature-novel pairs appended.

Rules honoured:
  * the original 30 rows keep their Rank 1-30, anchor structure, Score and 校准分
    EXACTLY as in `Wetlab_30_star_design_v5.csv` — nothing is replaced or reordered
  * the 6 new pairs are appended as Rank 31-36, each continuing an EXISTING anchor
    (组内序号 incremented), so the anchor/hub structure stays interpretable
  * the frozen model's score is added for ALL 36 rows, so the two models' predictions
    can be compared side by side
  * literature verdict for the 30 comes from the project's own v5 literature table;
    for the 6 new pairs it comes from the newly run 3-tier check (all "未见")

Run: python build_v6_design.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                      # repository root
DATA = REPO / "data"
OUT = DATA / "outputs" / "wetlab"
OUT.mkdir(parents=True, exist_ok=True)

V5 = DATA / "wetlab" / "Wetlab_30_star_design_v5.csv"
V5LIT = DATA / "wetlab" / "Wetlab_30_star_v5_literature_check.csv"
OLD = DATA / "wetlab" / "all_combo_predictions_fixed.csv"
FINALSC = DATA / "wetlab" / "candidate_predictions_final_vs_old.csv"
NEWLIT = DATA / "wetlab" / "NEW_candidates_litcheck_v2.csv"

# the 6 literature-novel pairs (verdict 未见), with the anchor they extend
NEW6 = [
    ("MECILLINAM", "POLYMYXINB"),
    ("CEFSULODIN", "SULFAMONOMETHOXINE"),
    ("BACITRACIN", "SULFAMETHIZOLE"),
    ("OXACILLIN", "SULFAMONOMETHOXINE"),
    ("POLYMYXINB", "SULFAMONOMETHOXINE"),
    ("SULFAMONOMETHOXINE", "TRICLOSAN"),
]


def key(a, b):
    return "__".join(sorted([str(a).strip().upper(), str(b).strip().upper()]))


def main() -> None:
    v5 = pd.read_csv(V5)
    orig_cols = list(v5.columns)
    print("v5 columns:", orig_cols)

    lit = pd.read_csv(V5LIT)
    lit["k"] = [key(a, b) for a, b in zip(lit["药A"], lit["药B"])]
    litmap = dict(zip(lit.k, lit["文献判定"]))

    old = pd.read_csv(OLD)
    old["k"] = old.drug_pair.str.upper()
    oldmap_fixed = dict(zip(old.k, old.proba_411_fixed))
    oldmap_calib = dict(zip(old.k, old.proba_calibrated))

    fs = pd.read_csv(FINALSC)
    fs["k"] = fs.drug_pair.str.upper()
    finmap = dict(zip(fs.k, fs.proba_final_model))

    nl = pd.read_csv(NEWLIT)
    newlit = dict(zip(nl.pair, nl.verdict_norev))

    # ---- ID / board lookup from the v5 file itself ----
    idmap, posmap = {}, {}
    for _, r in v5.iterrows():
        a, b = str(r["锚点药"]).strip().upper(), str(r["搭档药"]).strip().upper()
        if pd.notna(r.get("锚点ID")):
            idmap[a] = r["锚点ID"]
        if pd.notna(r.get("搭档ID")):
            idmap[b] = r["搭档ID"]
        if pd.notna(r.get("锚点板位")):
            posmap[a] = r["锚点板位"]
        if pd.notna(r.get("搭档板位")):
            posmap[b] = r["搭档板位"]

    # ---- original 30 rows, untouched ----
    out = v5.copy()
    out["组合键"] = [key(a, b) for a, b in zip(out["锚点药"], out["搭档药"])]
    out["FINAL模型分"] = out["组合键"].map(finmap)
    out["文献判定"] = out["组合键"].map(litmap)
    out["数据来源"] = "v5 原始30对（未改动）"

    # ---- 6 new rows ----
    group_seq = {}
    for _, r in v5.iterrows():
        group_seq[str(r["锚点"]).strip().upper()] = max(
            group_seq.get(str(r["锚点"]).strip().upper(), 0), int(r["组内序号"]))

    rows = []
    for i, (anchor, partner) in enumerate(NEW6):
        k = key(anchor, partner)
        group_seq[anchor] = group_seq.get(anchor, 0) + 1
        rows.append({
            "Rank": 30 + i + 1,
            "锚点": anchor,
            "组内序号": group_seq[anchor],
            "搭档": partner,
            "组合": f"{anchor} + {partner}" if anchor < partner else f"{partner} + {anchor}",
            "锚点药": anchor, "锚点ID": idmap.get(anchor), "锚点板位": posmap.get(anchor),
            "搭档药": partner, "搭档ID": idmap.get(partner), "搭档板位": posmap.get(partner),
            "Score": round(float(oldmap_fixed.get(k, float("nan"))), 6),
            "校准分": round(float(oldmap_calib.get(k, float("nan"))), 6),
            "是否替换": "否（新增）", "原组合": None,
            "组合键": k,
            "FINAL模型分": round(float(finmap.get(k, float("nan"))), 6),
            "文献判定": newlit.get(k, "未见"),
            "数据来源": "新增（文献未见）",
        })
    new = pd.DataFrame(rows)

    allcols = ["Rank", "锚点", "组内序号", "搭档", "组合", "锚点药", "锚点ID", "锚点板位",
               "搭档药", "搭档ID", "搭档板位", "Score", "校准分", "是否替换", "原组合"]
    extra = ["FINAL模型分", "文献判定", "数据来源"]
    res = pd.concat([out[allcols + extra], new[allcols + extra]], ignore_index=True)

    res.to_csv(OUT / "Wetlab_30plus6_design_v6.csv", index=False,
               encoding="utf-8-sig")

    # ---- hub check ----
    hub = {}
    for _, r in res.iterrows():
        hub[r["锚点药"]] = hub.get(r["锚点药"], 0) + 1
        hub[r["搭档药"]] = hub.get(r["搭档药"], 0) + 1
    hubdf = (pd.DataFrame({"drug": list(hub), "n_pairs": list(hub.values())})
             .sort_values("n_pairs", ascending=False).reset_index(drop=True))
    hubdf.to_csv(OUT / "Wetlab_30plus6_hub.csv", index=False, encoding="utf-8-sig")

    print(f"\nwrote v6: {len(res)} rows ({len(res)-len(new)} original + {len(new)} new)")
    print("\n=== original 30 rows preserved verbatim? ===")
    same = (res.head(30)[allcols].reset_index(drop=True)
            .equals(v5[allcols].reset_index(drop=True)))
    print(f"  identical: {same}")
    print("\n=== the 6 appended rows ===")
    print(res.tail(6)[["Rank", "锚点", "组内序号", "组合", "Score", "FINAL模型分", "文献判定"]]
          .to_string(index=False))
    print("\n=== hub counts (36 pairs) ===")
    print(hubdf.head(15).to_string(index=False))
    print(f"  max hub = {hubdf.n_pairs.max()}   (hub<=6 satisfied: {hubdf.n_pairs.max()<=6})")
    print(f"\n  drugs exceeding hub 6: {hubdf[hubdf.n_pairs>6].drug.tolist() or 'none'}")


if __name__ == "__main__":
    main()
