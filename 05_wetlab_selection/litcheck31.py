# -*- coding: utf-8 -*-
"""
litcheck31.py —— 对"均值>=0.9"的 31 对全部做文献核查（含本地已有记录交叉比对）

对每对查：
  1. 本地已有核查记录（NEW_candidates_litcheck_v2.csv / hub6_litcheck.csv）
  2. PubMed: 药名AND / +结局词 / +大肠杆菌
  3. Europe PMC 标题摘要共现
只读，输出 data/outputs/litcheck/litcheck31_report.txt / litcheck31.csv
"""
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(line_buffering=True)
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "data"
OUT = DATA / "outputs" / "litcheck"
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "litcheck31_report.txt", "w", encoding="utf-8")
H = {"User-Agent": "litcheck31/1.0"}


def w(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")
    LOG.flush()


def norm(x):
    return re.sub(r"[\s\-\._]", "", str(x).strip().lower())


def get(u, tries=3, t=45):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=t) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            if i == tries - 1:
                return "__ERR__%s" % e
            time.sleep(1.5)


def pm_search(term, n=8):
    u = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json"
         "&retmax=%d&term=%s" % (n, urllib.parse.quote(term)))
    t = get(u)
    if t.startswith("__ERR__"):
        return 0, []
    j = json.loads(t)["esearchresult"]
    return int(j.get("count", 0)), j.get("idlist", [])


def pm_abs(ids):
    if not ids:
        return ""
    u = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=text"
         "&rettype=abstract&id=%s" % ",".join(ids))
    return get(u)


def epmc(query, page=6):
    u = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%s&format=json"
         "&pageSize=%d&resultType=core" % (urllib.parse.quote(query), page))
    t = get(u)
    if t.startswith("__ERR__"):
        return 0, []
    j = json.loads(t)
    return j.get("hitCount", 0), j.get("resultList", {}).get("result", [])


def clean(t):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t or "")).strip()


SYN = {
    "BACITRACIN": ["bacitracin"], "TETRACYCLINE": ["tetracycline"],
    "AMPICILLIN": ["ampicillin"], "CEFSULODIN": ["cefsulodin"],
    "CHIR090": ["CHIR-090", "CHIR090"], "NOVOBIOCIN": ["novobiocin"],
    "CEFACLOR": ["cefaclor"], "VANCOMYCIN": ["vancomycin"],
    "ISONIAZID": ["isoniazid"], "DOXORUBICIN": ["doxorubicin", "adriamycin"],
    "CEFOXITIN": ["cefoxitin"], "MECILLINAM": ["mecillinam", "amdinocillin"],
    "NIGERICIN": ["nigericin"], "POLYMYXINB": ["polymyxin B", "polymyxin"],
    "STREPTOMYCIN": ["streptomycin"], "AMOXICILLIN": ["amoxicillin"],
    "CEFTAZIDIME": ["ceftazidime"], "NORFLOXACIN": ["norfloxacin"],
    "MITOMYCINC": ["mitomycin C", "mitomycin"], "A22": ["A22"],
    "DOXYCYCLINE": ["doxycycline"],
}
OUTCOME = ["synerg", "antagon", "additiv", "indifferent", "checkerboard",
           "fractional inhibitory", "fic", "combination"]


def q_or(names, field=None):
    if field:
        return "(%s)" % " OR ".join('%s:"%s"' % (field, n) for n in names)
    return "(%s)" % " OR ".join('"%s"' % n for n in names)


# ---------- 31 对 ----------
d = pd.read_csv(DATA / "wetlab" / "multi_model_candidates_annotated.csv", encoding="utf-8-sig")
mt = ["M0_411only", "M1_w0p1", "M2_w0p2", "M3_w0p3", "M4_w1p0"]
c31 = d[d["mean_prob"] >= 0.9].sort_values("mean_prob", ascending=False)
w("均值>=0.9 的候选: %d 对" % len(c31))

# ---------- 本地已有记录 ----------
local = {}
for name in [
    "NEW_candidates_litcheck_v2.csv",
    "hub6_litcheck.csv",
]:
    p = DATA / "wetlab" / name
    if not p.exists():
        continue
    try:
        t = pd.read_csv(p, encoding="utf-8-sig")
    except Exception:
        continue
    w("本地记录 %s: %d 行, 列 %s" % (name, len(t), list(t.columns)[:8]))
    for _, r in t.iterrows():
        vals = " ".join(str(x) for x in r.values)
        for m in re.finditer(r"([A-Z0-9\-]+)__([A-Z0-9\-]+)", vals):
            a, b = norm(m.group(1)), norm(m.group(2))
            v = None
            for c in t.columns:
                if "verdict" in str(c).lower() or "判定" in str(c) or "状态" in str(c):
                    v = r[c]
                    break
            local.setdefault(frozenset([a, b]), []).append("%s: %s" % (name, v))
w("本地记录覆盖的对: %d" % len(local))
w("")

rows = []
for _, r in c31.iterrows():
    a, b = r["drugA"], r["drugB"]
    k = frozenset([norm(a), norm(b)])
    A, B = SYN.get(a, [a]), SYN.get(b, [b])
    w("=" * 100)
    w("### %s + %s   (均值 %.4f, n_panel=%d)" % (a, b, r["mean_prob"], r["n_panel"]))
    if k in local:
        w("  [本地已有记录] %s" % " | ".join(local[k]))

    c1, ids1 = pm_search("%s AND %s" % (q_or(A), q_or(B)))
    c2, _ = pm_search("(%s AND %s) AND (%s)" % (q_or(A), q_or(B),
                                                " OR ".join('"%s"' % x for x in OUTCOME)))
    c3, _ = pm_search('(%s AND %s) AND ("Escherichia coli" OR "E. coli")' % (q_or(A), q_or(B)))
    c4, res4 = epmc("((TITLE:%s OR ABSTRACT:%s) AND (TITLE:%s OR ABSTRACT:%s))"
                    % (q_or(A), q_or(A), q_or(B), q_or(B)))
    w("  [PM_AND]=%s  [PM结局词]=%s  [PM大肠杆菌]=%s  [EPMC标题摘要]=%s" % (c1, c2, c3, c4))

    ev = []
    if ids1:
        ab = pm_abs(ids1[:6])
        for blk in ab.split("\n\n"):
            bl = clean(blk)
            if not bl:
                continue
            low = bl.lower()
            if any(x.lower() in low for x in A) and any(x.lower() in low for x in B):
                ev.append(bl[:400])
    if res4:
        for rr in res4[:4]:
            ab = clean(rr.get("abstractText") or "")
            for sent in re.split(r"(?<=[.!?])\s+", ab):
                sl = sent.lower()
                if any(x.lower() in sl for x in A) and any(x.lower() in sl for x in B):
                    ev.append("[PMID:%s] %s" % (rr.get("pmid", ""), sent[:350]))
    w("  证据句 %d 条:" % len(ev))
    for e in ev[:4]:
        w("    * " + e)

    rows.append({"pair": "%s + %s" % (a, b), "mean": r["mean_prob"], "min": r["min_prob"],
                 "n_panel": r["n_panel"], "pm_and": c1, "pm_outcome": c2,
                 "pm_ecoli": c3, "epmc_ta": c4,
                 "local": " | ".join(local.get(k, [])), "n_ev": len(ev),
                 "ev": " || ".join(ev[:2])})
    time.sleep(0.35)


t = pd.DataFrame(rows)
t.to_csv(OUT / "litcheck31.csv", index=False, encoding="utf-8-sig")

w("")
w("=" * 110)
w("=== 31 对汇总 ===")
w("=" * 110)
w("%-34s %-8s %-7s %-8s %-8s %-8s %-9s %s" % (
    "pair", "mean", "npanel", "PM_AND", "PM结局", "PM_EC", "EPMC_TA", "本地记录"))
for _, r in t.iterrows():
    w("%-34s %-8.4f %-7d %-8d %-8d %-8d %-9d %s" % (
        r["pair"][:34], r["mean"], r["n_panel"], r["pm_and"], r["pm_outcome"],
        r["pm_ecoli"], r["epmc_ta"], str(r["local"])[:40]))

w("")
w("=== 按【是否存在联合研究线索】分层 ===")
def verdict(r):
    if r["local"]:
        return "本地有记录"
    if r["pm_outcome"] > 0:
        return "有结局词命中"
    if r["pm_and"] > 0:
        return "仅共现"
    return "完全未见"
t["判定"] = t.apply(verdict, axis=1)
w(t["判定"].value_counts().to_string())
LOG.close()
print("DONE")
