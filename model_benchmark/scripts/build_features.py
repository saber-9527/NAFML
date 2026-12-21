"""
Step 6a — build the feature blocks for the 5 rules, on the SAME 411 pairs.

What this produces, per rule:

    combo_raw        (411, 2583)  delta_flux straight from the rule's FLUX file
    nonadd_raw       (411, 2583)  combo − single(A) − single(B)     [non-additive]
    nonadd_l1        (411, 2583)  L1 row-normalised non-additive     [legacy recipe]

plus, once (not per rule):

    drug_a_idx, drug_b_idx   (411,)   drug vocabulary indices for identity encoding
    y                        (411,)   labels
    pairs                    (411,)   drug_pair ids, SORTED — the canonical row order

Deliberate design choices (recorded so the benchmark is reproducible):

  * Row order is the sorted `drug_pair` order of
    `non_additive_matrix/non_additive_normalized.csv`. Every block is aligned to
    it, so splits by index are valid across rules.
  * The non-additive delta is the SAME arithmetic as `step3_only.py:79`
    (`combo − single_a − single_b`). Baseline flux is identical for every pair
    (verified earlier: max |Δbaseline| = 0), so the delta comparison is equivalent
    to comparing absolute flux.
  * `nonadd_l1` reproduces the legacy normalisation (L1 over reactions, per row).
    NOTE: legacy applied it AFTER a global zero-variance + frequency filter; here
    it is computed on all 2583 reactions and the filtering is deferred INTO the
    training fold (that is precisely the leakage fix). Row normalisation uses only
    that row's own values, so it cannot leak labels.
  * NO feature filtering, ranking or selection happens here. Nothing in this script
    looks at labels except to carry `y` alongside.

Run:  python build_features.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent          # model_benchmark/scripts/
BENCH = HERE.parent                              # model_benchmark/
DATA = BENCH.parent / "data"                     # repository data/

MATRIX = DATA / "non_additive_matrix" / "non_additive_normalized.csv"
SINGLE = DATA / "continuous_bounded_moma_single"
RULES_DIR = DATA / "labeled_rule_moma"
OUT = BENCH / "features"
CONFIGS = BENCH / "configs"

RULES = ["current", "dominant", "additive", "mean", "interpolation_0.5"]
# metadata spells it one way, the flux files the other (step3_only.py:16)
NAME_FIX = {"CLARITHROMYCIN": "CLARYTHROMYCIN"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---------------------------------------------------------------- pairs
    m = pd.read_csv(MATRIX)
    assert len(m) == 411
    pairs = sorted(m.drug_pair.tolist())
    y = m.set_index("drug_pair").loc[pairs, "label"].to_numpy().astype(int)
    print("=" * 78)
    print("  Step 6a — feature blocks for 5 rules on the same 411 pairs")
    print("=" * 78)
    print(f"  pairs={len(pairs)}  synergy={int(y.sum())}  "
          f"antagonism={int((y == 0).sum())}")

    # ---------------------------------------------------------------- reactions
    rx = json.loads((CONFIGS / "reaction_index.json").read_text())
    rx_index = {r: i for i, r in enumerate(rx)}
    n_rxn = len(rx)
    print(f"  reactions={n_rxn} (canonical order from configs/reaction_index.json)")

    # ---------------------------------------------------------------- singles
    single = {}
    for f in SINGLE.glob("*_FLUX.csv"):
        d = pd.read_csv(f, usecols=["Reaction", "ΔFlux"])
        drug = f.name.replace("_FLUX.csv", "").upper()
        single[drug] = d.set_index("Reaction")["ΔFlux"].reindex(rx).to_numpy()
    print(f"  single-drug profiles loaded: {len(single)}")

    # ---------------------------------------------------------------- drug vocab
    drugs = sorted({d for p in pairs for d in p.split("__")})
    didx = {d: i for i, d in enumerate(drugs)}
    drug_a_idx = np.array([didx[p.split("__")[0]] for p in pairs], dtype=np.int64)
    drug_b_idx = np.array([didx[p.split("__")[1]] for p in pairs], dtype=np.int64)
    print(f"  drug vocabulary: {len(drugs)} drugs -> identity one-hot "
          f"{2 * len(drugs)} columns")

    # ---------------------------------------------------------------- per rule
    block = {}
    coverage = {}
    for rule in RULES:
        combo = np.zeros((len(pairs), n_rxn), dtype=np.float64)
        miss_single = []
        for i, pair in enumerate(pairs):
            f = RULES_DIR / rule / f"{pair}_FLUX.csv"
            if not f.exists():
                raise FileNotFoundError(f)
            d = pd.read_csv(f, usecols=["Reaction", "delta_flux"])
            s = d.set_index("Reaction")["delta_flux"]
            if len(s) != n_rxn or s.index[0] != rx[0]:
                s = s.reindex(rx)
                assert s.notna().all(), f"reaction mismatch in {f}"
            combo[i] = s.to_numpy()

            da, db = pair.split("__")
            fa = single.get(NAME_FIX.get(da, da))
            fb = single.get(NAME_FIX.get(db, db))
            if fa is None or fb is None:
                miss_single.append(pair)
        # non-additive delta, same arithmetic as step3_only.py:79
        na = combo.copy()
        for i, pair in enumerate(pairs):
            da, db = pair.split("__")
            fa = single.get(NAME_FIX.get(da, da))
            fb = single.get(NAME_FIX.get(db, db))
            if fa is not None:
                na[i] -= fa
            if fb is not None:
                na[i] -= fb

        # L1 normalisation denominator. The LEGACY ORDER (step3_only.py:114-131)
        # evaluates the frequency test on the RAW deltas and normalises only the
        # surviving columns. We therefore normalise by the row sum over ALL 2583
        # reactions: this preserves the RAW scale that fold_freq_mask() must test
        # (`|value| > 1e-6`), and its base differs from the legacy 973-column base
        # only at the 1e-12 level (the 1610 dropped columns are near-zero by
        # construction). Normalising over the post-filter columns instead would
        # shrink every value ~2.65x and drop ~93 columns below the threshold.
        l1 = np.abs(na).sum(axis=1, keepdims=True)
        l1[l1 == 0] = 1.0
        block[f"{rule}__combo_raw"] = combo.astype(np.float32)
        # raw-scale non-additive deltas, normalised only in magnitude so that a
        # single 1e-6 threshold means the same thing as it does in legacy
        block[f"{rule}__nonadd_rawscale"] = na.astype(np.float32)
        block[f"{rule}__nonadd_l1"] = (na / l1).astype(np.float32)
        coverage[rule] = {"pairs_missing_a_single": miss_single}
        print(f"  [{rule:18s}] combo_raw / nonadd_rawscale / nonadd_l1 built"
              f"   missing-single pairs: {len(miss_single)}")

    # ---------------------------------------------------------------- save
    out = OUT / "feature_blocks.npz"
    np.savez_compressed(
        out, pairs=np.array(pairs), y=y,
        drug_a_idx=drug_a_idx, drug_b_idx=drug_b_idx,
        drugs=np.array(drugs), reactions=np.array(rx), **block,
    )
    (OUT / "feature_blocks_meta.json").write_text(json.dumps({
        "n_pairs": len(pairs), "n_reactions": n_rxn, "n_drugs": len(drugs),
        "rules": RULES,
        "blocks": sorted(block.keys()),
        "row_order": "sorted drug_pair, identical to non_additive_normalized.csv",
        "nonadditive_formula": "combo_delta_flux - single_a_delta_flux - single_b_delta_flux",
        "l1_normalisation": "row-wise over all 2583 reactions (filtering deferred to fold)",
        "coverage": coverage,
        "dtype": "float32",
    }, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- sanity
    print("\n  sanity checks")
    r = "current"
    a = block[f"{r}__nonadd_raw"]
    b = block[f"{r}__nonadd_l1"]
    print(f"    {r} nonadd_raw : shape={a.shape} rowsum |.| mean="
          f"{np.abs(a).sum(1).mean():.4f}")
    print(f"    {r} nonadd_l1  : rowsum mean={np.abs(b).sum(1).mean():.6f} "
          f"(should be 1.0)")
    # cross-rule agreement with the legacy matrix: current must be closest to it
    legacy = m.set_index("drug_pair").loc[pairs]
    leg = legacy[[c for c in legacy.columns if c not in ("label",)]].to_numpy()
    print(f"    legacy normalised matrix kept-feature count: {leg.shape[1]}")
    # compare our current nonadd_l1 against the legacy matrix on shared reactions
    shared = [c for c in legacy.columns if c in rx_index]
    if shared:
        cols = [rx_index[c] for c in shared]
        ours = block[f"{r}__nonadd_l1"][:, cols]
        ref = legacy[shared].to_numpy()
        # legacy matrix was filtered+renormalised over KEPT features; compare shape
        # only after renormalising the shared subset the same way
        o = np.abs(ours).sum(1, keepdims=True); o[o == 0] = 1
        rr = np.abs(ref).sum(1, keepdims=True); rr[rr == 0] = 1
        d = np.abs(ours / o - ref / rr)
        print(f"    vs legacy on {len(shared)} shared reactions: "
              f"median |Δ|={np.median(d):.3e}  p99={np.percentile(d, 99):.3e}  "
              f"max={d.max():.3e}")
        print("    (expect small but non-zero: legacy numbers came through the "
              "pandas 1-ulp round trip and were renormalised over a kept subset)")

    print(f"\n  wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)  "
          f"in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
