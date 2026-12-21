# -*- coding: utf-8 -*-
"""
Build the three flux representations on the SAME 411 pairs.

WHY THIS EXISTS
---------------
Methods defines three candidate representations of a perturbed flux state but
only ever reports the non-additive one. This build supplies all three from the
cached MOMA output so that the choice can be justified by data rather than by
definition:

    raw_flux   moma_flux        absolute flux of the combination state v_r
    delta      delta_flux       perturbation flux  D_r = v_r - v_ref,r
    nonadd     delta - a - b    non-additive flux  na_r = D_AB - D_A - D_B

Both `moma_flux` and `delta_flux` are read from the frozen MOMA output of the
`current` (conservative averaging) rule; the single-drug perturbation fluxes come
from `continuous_bounded_moma_single`. Nothing is re-solved.

Note on the relation between raw_flux and delta: the pFBA reference is identical
for every pair (max |baseline difference| = 0), so raw_flux = delta + v_ref with
v_ref a CONSTANT vector across pairs. The two therefore differ only by a
column-wise offset; any difference in downstream performance comes from how the
in-fold filter / row normalisation responds to that offset, not from the model.

Output: features/representations.npz
    pairs, y, reactions
    raw_flux (411, 2583)   float32
    delta    (411, 2583)   float32
    nonadd   (411, 2583)   float32

Row order is the sorted `drug_pair` order of feature_blocks.npz, which is the
canonical order every split file is defined on.

Run:  python build_representations.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent          # representation_comparison/scripts/
ROOT = HERE.parent                              # representation_comparison/
BENCH = ROOT.parent                             # model_benchmark/
DATA = BENCH.parent / "data"                    # repository data/

COMBO_DIR = DATA / "labeled_rule_moma" / "current"
SINGLE_DIR = DATA / "continuous_bounded_moma_single"
BLOCKS = BENCH / "features" / "feature_blocks.npz"
RX_JSON = BENCH / "configs" / "reaction_index.json"
OUT = ROOT / "features"

# metadata spells it one way, the flux files the other (same fix as build_features)
NAME_FIX = {"CLARITHROMYCIN": "CLARYTHROMYCIN"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    z = np.load(BLOCKS, allow_pickle=True)
    pairs = list(z["pairs"])
    y = z["y"].astype(int)
    rx = json.loads(RX_JSON.read_text())
    n_rxn = len(rx)
    n = len(pairs)
    print("=" * 78)
    print("  Flux representations on the same 411 pairs")
    print("=" * 78)
    print(f"  pairs={n} (syn={int(y.sum())}, ant={int((y == 0).sum())})  "
          f"reactions={n_rxn}")

    # ------------------------------------------------------------ singles
    single, missing_single = {}, []
    for f in SINGLE_DIR.glob("*_FLUX.csv"):
        d = pd.read_csv(f, usecols=["Reaction", "\u0394Flux"])   # ΔFlux
        drug = f.name.replace("_FLUX.csv", "").upper()
        single[drug] = d.set_index("Reaction")["\u0394Flux"].reindex(rx).to_numpy()
    print(f"  single-drug profiles: {len(single)}")

    # ------------------------------------------------------------ combos
    raw = np.zeros((n, n_rxn), dtype=np.float64)
    delta = np.zeros((n, n_rxn), dtype=np.float64)
    for i, pair in enumerate(pairs):
        d = pd.read_csv(COMBO_DIR / f"{pair}_FLUX.csv",
                        usecols=["Reaction", "moma_flux", "delta_flux"])
        d = d.set_index("Reaction").reindex(rx)
        assert d["moma_flux"].notna().all(), f"reaction mismatch in {pair}"
        raw[i] = d["moma_flux"].to_numpy()
        delta[i] = d["delta_flux"].to_numpy()
        da, db = pair.split("__")
        for drug in (da, db):
            s = single.get(NAME_FIX.get(drug, drug))
            if s is None:
                missing_single.append((pair, drug))
    print(f"  combos loaded: {n}   pairs missing a single-drug profile: "
          f"{len(set(p for p, _ in missing_single))}")

    # ------------------------------------------------------------ non-additive
    nonadd = delta.copy()
    for i, pair in enumerate(pairs):
        da, db = pair.split("__")
        for drug in (da, db):
            s = single.get(NAME_FIX.get(drug, drug))
            if s is not None:
                nonadd[i] -= s

    # ------------------------------------------------------------ equivalence
    print("\n  equivalence against the frozen feature blocks")
    for name, mine, key in (("delta", delta, "current__combo_raw"),
                            ("nonadd", nonadd, "current__nonadd_raw")):
        ref = z[key].astype(np.float64)
        dmax = float(np.abs(mine - ref).max())
        print(f"    {name:8s} vs {key:26s} max|diff| = {dmax:.3e}"
              f"   {'OK' if dmax < 1e-6 else 'MISMATCH'}")
        assert dmax < 1e-6, f"{name} does not reproduce {key}"

    # relation between raw and delta: constant offset?
    off = raw - delta
    print(f"    raw - delta: per-column spread max|sd| = "
          f"{off.std(axis=0).max():.3e}  (0 means v_ref is a constant vector)")

    np.savez_compressed(
        OUT / "representations.npz",
        pairs=np.array(pairs), y=y, reactions=np.array(rx),
        raw_flux=raw.astype(np.float32),
        delta=delta.astype(np.float32),
        nonadd=nonadd.astype(np.float32),
    )
    (OUT / "representations_meta.json").write_text(json.dumps({
        "n_pairs": n, "n_reactions": n_rxn,
        "row_order": "sorted drug_pair, identical to feature_blocks.npz",
        "sources": {
            "combo": str(COMBO_DIR),
            "single": str(SINGLE_DIR),
        },
        "definitions": {
            "raw_flux": "moma_flux of the combination state (v_r)",
            "delta": "delta_flux = v_r - v_ref,r",
            "nonadd": "delta - single_a_delta - single_b_delta",
        },
        "note_raw_vs_delta": "v_ref is identical across pairs, so raw = delta + const",
        "pairs_missing_single": sorted({p for p, _ in missing_single}),
        "dtype": "float32",
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {OUT / 'representations.npz'}  "
          f"({(OUT / 'representations.npz').stat().st_size / 1e6:.1f} MB)  "
          f"in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
