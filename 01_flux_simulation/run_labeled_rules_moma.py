"""
Five gene-combination rules through the FULL locked pipeline, on every drug pair
that already has a real experimental label.

    labeled pairs -> single-drug gene fitness -> 5 rules -> combined fitness
                  -> activity -> GPR -> reaction bounds -> MOMA -> flux

EXPERIMENTAL DESIGN — exactly one thing varies: the gene-combination rule.
Everything else is copied verbatim from the production pipeline
(`01_flux_simulation/run_moma_5154.py` and `01_flux_simulation/flux_ml_pipeline.py`)
and must not be tuned:

    MIN_ACTIVITY=0.5  MAX_ACTIVITY=1.0  ACTIVITY_THRESHOLD=0.8
    WT_FLUX_THRESHOLD=0.01  SLACK_FACTOR=0.5
    GEM=models/iJO1366.json   baseline=pfba   MOMA against that baseline

Solver note (verified 2026-09-14): gurobipy is NOT installed in this interpreter;
cobra exposes glpk / glpk_exact / scipy. `scipy` hangs on MOMA. `glpk` was checked
against the existing production output for AMIKACIN__CEFOXITIN and reproduces it
exactly — Growth_Rate 0.7367797669 both, max |Δflux| difference 0.000000 over all
2583 reactions. So glpk is used and is equivalent here.

The labels are used ONLY for later stratification. They never enter the rule, the
parameters, or the selection of pairs.

Usage:
    python run_labeled_rules_moma.py --smoke          # 1 pair x 5 rules, verbose
    python run_labeled_rules_moma.py --limit 10       # 10 pairs x 5 rules
    python run_labeled_rules_moma.py                  # all pairs (checkpointed)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import traceback
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
HERE = Path(__file__).resolve().parent
REPO = HERE.parent                      # repository root
DATA = REPO / "data"
MODELS = REPO / "models"
ROOT = DATA / "labeled_rule_moma"       # output root
sys.path.insert(0, str(HERE))           # gene_rules.py sits next to this script

from gene_rules import (                # noqa: E402  the tested implementations
    combine_genes_additive,
    combine_genes_current,
    combine_genes_dominant,
    combine_genes_interpolation,
    combine_genes_mean,
)

RULES = {
    "current": combine_genes_current,
    "dominant": combine_genes_dominant,
    "additive": combine_genes_additive,
    "mean": combine_genes_mean,
    "interpolation_0.5": lambda g1, g2: combine_genes_interpolation(g1, g2, 0.5),
}
RULE_ORDER = list(RULES)

LABELS = DATA / "metadata_merged.csv"
TRAIN_MATRIX = DATA / "non_additive_matrix" / "non_additive_normalized.csv"
SINGLE_DIR = DATA / "single-moma-input"
MODEL_FILE = MODELS / "iJO1366.json"

# ---------------------------------------------------------------- locked config
MIN_ACTIVITY = 0.5
MAX_ACTIVITY = 1.0
ACTIVITY_THRESHOLD = 0.8
WT_FLUX_THRESHOLD = 0.01
SLACK_FACTOR = 0.5
SOLVER = "glpk"
N_WORKERS = max(1, min(12, (os.cpu_count() or 4) - 4))

# ------------------------------------------------------------------ round trip
# The production pipeline wrote the combined gene fitness to
# `gene_combo-2/{pair}.csv` and then read that file back with pandas before
# mapping to activity. pandas' float parser is 1 ulp LOW on ~6-7 % of the long
# decimal strings that arithmetic produces, so the deployed MOMA consumed
# slightly different reaction bounds and `current` reproduced only 402/411 pairs
# at flux level. Applying the same round trip here is faithful replication of
# what the deployed MOMA actually consumed — not a workaround.
#
# DO_NOT_ROUNDTRIP exists only so the validation scripts can demonstrate the
# difference inside one process. It must never be set for a production re-run.
DO_NOT_ROUNDTRIP = False


def roundtrip_combined(combined: dict) -> dict:
    """Serialise the combined profile to CSV text and read it back with pandas.

    Faithful replication of the production pipeline's extra round trip. Any
    float that pandas parses 1 ulp low comes back 1 ulp low, exactly as it did
    in the deployed run.
    """
    df = pd.DataFrame({"Gene": list(combined), "fitness": list(combined.values())})
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    back = pd.read_csv(buf)
    return {str(g): float(v) for g, v in zip(back.Gene, back.fitness)}


# ---------------------------------------------------------------- pipeline
# Copied verbatim from the production scripts. Do not edit.
class GPRParser:
    def __init__(self, rule: str):
        self.tokens = self._tokenize(rule)
        self.pos = 0
        self.gene_activity = {}

    def _tokenize(self, rule):
        s = str(rule).lower().strip()
        s = s.replace("(", " ( ").replace(")", " ) ").replace(",", " ")
        return [t for t in s.split() if t]

    def evaluate(self, gene_activity):
        if not self.tokens:
            return 1.0
        self.pos = 0
        self.gene_activity = gene_activity
        return self._expr()

    def _expr(self):
        left = self._term()
        while self.pos < len(self.tokens) and self.tokens[self.pos] == "or":
            self.pos += 1
            left = max(left, self._term())
        return left

    def _term(self):
        left = self._factor()
        while self.pos < len(self.tokens) and self.tokens[self.pos] == "and":
            self.pos += 1
            left = min(left, self._factor())
        return left

    def _factor(self):
        if self.pos >= len(self.tokens):
            return 1.0
        tok = self.tokens[self.pos]
        if tok == "(":
            self.pos += 1
            val = self._expr()
            if self.pos < len(self.tokens) and self.tokens[self.pos] == ")":
                self.pos += 1
            return val
        self.pos += 1
        return self.gene_activity.get(tok, 1.0)


def fitness_to_activity(fitness):
    sigmoid = 1.0 / (1.0 + np.exp(-fitness))
    return MIN_ACTIVITY + (MAX_ACTIVITY - MIN_ACTIVITY) * sigmoid


def gene_to_rxn_activity(model, gene_activity):
    rxn_activity = {}
    for rxn in model.reactions:
        rule = rxn.gene_reaction_rule.strip()
        if not rule or not rxn.genes:
            rxn_activity[rxn.id] = 1.0
            continue
        local_activity = {g.id.lower(): gene_activity.get(g.id.lower(), 1.0)
                          for g in rxn.genes}
        try:
            rxn_activity[rxn.id] = GPRParser(rule).evaluate(local_activity)
        except Exception:                                       # noqa: BLE001
            rxn_activity[rxn.id] = 1.0
    return rxn_activity


def apply_bounds(local_model, rxn_activity, baseline):
    """The production constraint rule. Returns the reactions actually tightened."""
    touched = []
    for rxn in local_model.reactions:
        activity = rxn_activity.get(rxn.id, 1.0)
        if activity >= ACTIVITY_THRESHOLD:
            continue
        wt_flux = baseline.fluxes[rxn.id]
        if abs(wt_flux) < WT_FLUX_THRESHOLD:
            continue
        bound_ratio = SLACK_FACTOR + (1.0 - SLACK_FACTOR) * activity
        if wt_flux > 0:
            new_upper = wt_flux * bound_ratio
            rxn.upper_bound = min(rxn.upper_bound, max(new_upper, 1e-6))
        else:
            new_lower = wt_flux * bound_ratio
            rxn.lower_bound = max(rxn.lower_bound, min(new_lower, -1e-6))
        touched.append(rxn.id)
    return touched


# ---------------------------------------------------------------- data
def normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def load_labeled_pairs() -> pd.DataFrame:
    """The 411 pairs the pipeline trains on: labeled AND present in the matrix."""
    labels = pd.read_csv(LABELS)
    matrix = pd.read_csv(TRAIN_MATRIX, usecols=["drug_pair"])
    keys = {"__".join(sorted(normalise(x) for x in p.split("__")))
            for p in matrix.drug_pair}
    labels["key"] = labels.drug_pair.map(
        lambda s: "__".join(sorted(normalise(x) for x in re.split(r"[-_]", s))))
    sel = labels[labels.key.isin(keys)].copy()
    parts = sel.drug_pair.str.split("-", n=1, expand=True)
    sel["drug_a"], sel["drug_b"] = parts[0], parts[1]
    return sel.reset_index(drop=True)


def load_single(drug: str) -> dict:
    """Single-drug gene fitness, matching the production pipeline exactly.

    DUPLICATE GENE IDs: 23 genes carry two rows each, because the ECK<->b mapping
    is many-to-one. `merge_new_combo_genes.ipynb` builds its dict with
    `dict(zip(gene, value))`, so on a duplicate the LAST row wins. An earlier
    version of this loader used `drop_duplicates('Gene')`, which keeps the FIRST
    row — that made `current` disagree with `gene_combo-2` on those 23 genes and
    propagated to a median 186 reactions differing at flux level. Keep LAST.

    NaN handling also follows `run_moma_5154.py`: drop non-numeric/NaN rows first,
    then build the dict.
    """
    path = SINGLE_DIR / f"{drug}.csv"
    if not path.exists():
        return {}
    d = pd.read_csv(path, dtype={"Gene": str})
    col = [c for c in d.columns if c != "Gene"][0]
    d["_v"] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["_v"])
    # no drop_duplicates: a later duplicate overwrites an earlier one, i.e. last wins
    return {str(g).lower(): float(v) for g, v in zip(d.Gene, d["_v"])}


# ---------------------------------------------------------------- worker
_MODEL = None
_BASELINE = None
_BIOMASS = None
_ENZ = None


def _limit_threads():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def _init_worker():
    global _MODEL, _BASELINE, _BIOMASS, _ENZ
    _limit_threads()
    import warnings
    warnings.filterwarnings("ignore")
    import cobra
    from cobra.flux_analysis import pfba
    _MODEL = cobra.io.load_json_model(str(MODEL_FILE))
    _MODEL.solver = SOLVER
    _BIOMASS = [r.id for r in _MODEL.reactions if r.objective_coefficient != 0][0]
    _BASELINE = pfba(_MODEL)
    _ENZ = {r.id: (r.name, r.subsystem) for r in _MODEL.reactions}


def run_one(job: dict) -> dict:
    """One (pair, rule) job. Never raises — failures are returned, not swallowed.

    Applies the production round trip (see `roundtrip_combined`) unless
    `DO_NOT_ROUNDTRIP` is set, so the written GENE.csv and the reaction bounds
    both match what the deployed pipeline actually consumed.
    """
    from cobra.flux_analysis import moma

    pair, rule, label, score = job["pair"], job["rule"], job["label"], job["score"]
    out_dir = ROOT / rule
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = pair.replace("/", "_")
    flux_path = out_dir / f"{stem}_FLUX.csv"
    if flux_path.exists() and flux_path.stat().st_size > 0:
        return {"pair": pair, "rule": rule, "status": "cached", "runtime": 0.0}

    t0 = time.time()
    rec = {"pair": pair, "label": label, "score": score, "rule": rule}
    try:
        fa, fb = load_single(job["drug_a"]), load_single(job["drug_b"])
        if not fa or not fb:
            raise RuntimeError(f"missing single-drug fitness "
                               f"(A={len(fa)} genes, B={len(fb)} genes)")

        combined = RULES[rule](fa, fb)
        # production round trip (see roundtrip_combined) — the written record and
        # the activity mapping must both use the value the deployed MOMA consumed
        roundtripped = None
        if not DO_NOT_ROUNDTRIP:
            before = combined
            combined = roundtrip_combined(combined)
            roundtripped = sum(1 for g in set(before) & set(combined)
                               if before[g] != combined[g])
        genes = sorted(combined)
        genes = [g for g in genes if g.startswith("b")]
        fit = np.array([combined[g] for g in genes], dtype=float)
        ok = np.isfinite(fit)
        genes, fit = [g for g, k in zip(genes, ok) if k], fit[ok]

        act = np.array([fitness_to_activity(f) for f in fit])
        gene_activity = dict(zip(genes, act))

        pd.DataFrame({"drug_a": job["drug_a"], "drug_b": job["drug_b"],
                      "rule": rule, "gene": genes,
                      "fitness_a": [fa.get(g, np.nan) for g in genes],
                      "fitness_b": [fb.get(g, np.nan) for g in genes],
                      "combined_fitness": fit, "activity": act}
                     ).to_csv(out_dir / f"{stem}_GENE.csv", index=False)

        local = _MODEL.copy()
        rxn_activity = gene_to_rxn_activity(local, gene_activity)
        pd.DataFrame({"reaction": list(rxn_activity),
                      "reaction_activity": list(rxn_activity.values())}
                     ).to_csv(out_dir / f"{stem}_ACTIVITY.csv", index=False)

        touched = apply_bounds(local, rxn_activity, _BASELINE)

        sol = moma(local, solution=_BASELINE)
        rec["solver_status"] = sol.status
        rec["objective"] = float(sol.objective_value)
        rec["growth_rate"] = float(sol.fluxes[_BIOMASS])
        rec["n_reactions_tightened"] = len(touched)
        rec["n_genes"] = len(genes)
        rec["roundtrip"] = roundtripped

        if sol.status != "optimal":
            rec["status"] = "solver_not_optimal"
            rec["error"] = ""
            rec["runtime"] = time.time() - t0
            return rec

        out = pd.DataFrame({
            "Reaction": [r.id for r in local.reactions],
            "Name": [ _ENZ.get(r.id, ("", ""))[0] for r in local.reactions],
            "Subsystem": [_ENZ.get(r.id, ("", ""))[1] for r in local.reactions],
            "baseline_flux": [_BASELINE.fluxes[r.id] for r in local.reactions],
            "moma_flux": [sol.fluxes[r.id] for r in local.reactions],
            "reaction_activity": [rxn_activity.get(r.id, 1.0) for r in local.reactions],
        })
        out["delta_flux"] = out["moma_flux"] - out["baseline_flux"]
        out["tightened"] = out.Reaction.isin(set(touched))
        out.to_csv(flux_path, index=False)

        rec["status"] = "ok"
        rec["error"] = ""
    except Exception as exc:                                    # noqa: BLE001
        rec["status"] = "failed"
        rec["error"] = f"{type(exc).__name__}: {exc}"[:400]
        rec["traceback"] = traceback.format_exc()[-1200:]
    rec["runtime"] = time.time() - t0
    return rec


# ---------------------------------------------------------------- driver
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 pair, verbose")
    ap.add_argument("--limit", type=int, default=0, help="0 = all pairs")
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    args = ap.parse_args()

    for r in RULE_ORDER:
        (ROOT / r).mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "checkpoint").mkdir(exist_ok=True)

    pairs = load_labeled_pairs()
    if args.limit:
        pairs = pairs.head(args.limit)
    if args.smoke:
        pairs = pairs.head(1)

    print("=" * 78)
    print("  LABELED PAIRS x 5 GENE RULES -> full MOMA")
    print("=" * 78)
    print(f"  labeled pairs           : {len(pairs)}")
    print(f"  label split             : synergy={int((pairs.label == 1).sum())} "
          f"antagonism={int((pairs.label == 0).sum())}")
    print(f"  unique drugs            : "
          f"{len(set(pairs.drug_a) | set(pairs.drug_b))}")
    print(f"  rules                   : {', '.join(RULE_ORDER)}")
    print(f"  jobs                    : {len(pairs) * len(RULE_ORDER)}")
    print(f"  workers                 : {args.workers}")
    print(f"  solver / locked params  : {SOLVER} | MIN_ACT={MIN_ACTIVITY} "
          f"MAX_ACT={MAX_ACTIVITY} THR={ACTIVITY_THRESHOLD} "
          f"WT_TH={WT_FLUX_THRESHOLD} SLACK={SLACK_FACTOR}")

    jobs = [{"pair": f"{r.drug_a}__{r.drug_b}", "drug_a": r.drug_a,
             "drug_b": r.drug_b, "label": int(r.label),
             "score": (float(r.score) if "score" in pairs.columns
                       and pd.notna(getattr(r, "score", None)) else np.nan),
             "rule": rule}
            for r in pairs.itertuples() for rule in RULE_ORDER]

    t0 = time.time()
    results = []
    if args.smoke or args.workers == 1:
        _init_worker()
        for i, j in enumerate(jobs, 1):
            rec = run_one(j)
            results.append(rec)
            print(f"  [{i}/{len(jobs)}] {rec['pair']:34s} {rec['rule']:18s} "
                  f"{rec['status']:18s} {rec['runtime']:.1f}s", flush=True)
    else:
        with Pool(args.workers, initializer=_init_worker) as pool:
            for i, rec in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
                results.append(rec)
                if rec["status"] not in ("ok", "cached") or i % 25 == 0:
                    print(f"  [{i}/{len(jobs)}] {rec['pair']:34s} {rec['rule']:18s} "
                          f"{rec['status']:18s} {rec['runtime']:.1f}s", flush=True)

    res = pd.DataFrame(results)
    res["locked_params"] = (f"MIN={MIN_ACTIVITY};MAX={MAX_ACTIVITY};"
                            f"THR={ACTIVITY_THRESHOLD};WT={WT_FLUX_THRESHOLD};"
                            f"SLACK={SLACK_FACTOR};solver={SOLVER}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    res.to_csv(ROOT / "logs" / f"run_{stamp}.csv", index=False)

    print("\n" + "=" * 78)
    print("  SUMMARY")
    print("=" * 78)
    print(res.status.value_counts().to_string())
    n_fail = int((res.status == "failed").sum())
    print(f"\n  total {len(res)} | failed {n_fail} "
          f"({100 * n_fail / max(len(res), 1):.2f} %) | "
          f"wall {time.time() - t0:.0f}s")
    if n_fail:
        print("\n  failures:")
        for _, r in res[res.status == "failed"].head(20).iterrows():
            print(f"    {r['pair']:34s} {r['rule']:18s} {r['error'][:90]}")


if __name__ == "__main__":
    main()
