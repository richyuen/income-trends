"""Does industry software investment track where businesses report using AI?

Compares the Census Business Trends and Outlook Survey (BTOS) share of businesses using AI, by NAICS sector, with
BEA software investment relative to gross output for the same sectors. The BTOS changed its AI question on
17 November 2025 ("in producing goods or services" -> "in any of its business functions") and started a new
series; the two are kept apart here.

Inputs (downloaded from https://www.census.gov/hfp/btos/data_downloads if not present in BTOS_DIR):
  AI Core Questions.xlsx  original wording, Sept 2023 - Oct 2025 (sheet 'Sector Estimates')
  Sector.xlsx             current wording, Nov 2025 on (sheet 'Response Estimates', question 7)
  psid/tech/bea_tech_intensity.csv  BEA software investment and gross output by industry, to 2025

Output: tech_risk/output/ai_btos.csv (one row per sector) and ai_btos_corr.csv (correlations).
Usage: python3 -I tech_risk/scripts/btos_check.py   (seconds)
"""
import os
import sys
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tech_risk as tr  # noqa: E402

BTOS_DIR = os.environ.get("BTOS_DIR", "/mnt/project-files/tech-risk/btos")
URL = "https://www.census.gov/hfp/btos/downloads/"
FILES = {"old": ("AI Core Questions.xlsx", "AICoreQuestions.xlsx"), "new": ("Sector.xlsx", "Sector.xlsx")}
BEA = os.path.join(os.path.dirname(tr.TECH), "bea_tech_intensity.csv")
NAMES = {"11": "Agriculture, forestry, fishing", "21": "Mining, oil and gas", "22": "Utilities", "23": "Construction",
         "31": "Manufacturing", "42": "Wholesale trade", "44": "Retail trade", "48": "Transportation and warehousing",
         "51": "Information", "52": "Finance and insurance", "53": "Real estate and rental", "54": "Professional services",
         "55": "Management of companies", "56": "Administrative and support", "61": "Educational services",
         "62": "Health care and social assistance", "71": "Arts and recreation", "72": "Accommodation and food",
         "81": "Other services"}


def get(kind):
    remote, local = FILES[kind]
    path = os.path.join(BTOS_DIR, local)
    if not os.path.exists(path):
        os.makedirs(BTOS_DIR, exist_ok=True)
        urllib.request.urlretrieve(URL + urllib.parse.quote(remote), path)
    return path


def pct(v):
    s = pd.Series(v).astype(str).str.strip()
    return pd.to_numeric(s.str.rstrip("%"), errors="coerce")       # 'S' (suppressed) and '.' become missing


def btos():
    old = pd.read_excel(get("old"), "Sector Estimates")
    new = pd.read_excel(get("new"), "Response Estimates")
    rows = {}
    for kind, d in [("old", old), ("new", new)]:
        d = d[(d["Question ID"] == 7) & (d["Answer"] == "Yes")].copy()
        assert d["Question"].str.contains("business functions" if kind == "new" else "producing goods", regex=False).all()
        per = sorted([c for c in d.columns if str(c).isdigit()], key=lambda c: int(c))
        d["Sector"] = d["Sector"].astype(str)
        d = d.set_index("Sector")[per].apply(pct)
        d.columns = [int(c) for c in per]
        rows[kind] = d
    o, n = rows["old"], rows["new"]
    first = [c for c in o.columns if c <= 202324]                        # Sept-Dec 2023
    y25 = [c for c in o.columns if 202501 <= c <= 202520]                # Jan-Oct 2025
    out = pd.DataFrame({"ai_old_2023": o[first].mean(axis=1), "ai_old_2025": o[y25].mean(axis=1),
                        "ai_new": n.mean(axis=1), "new_periods": n.notna().sum(axis=1)})
    out["ai_old_change"] = out["ai_old_2025"] - out["ai_old_2023"]
    have = n.columns[n.notna().any(axis=0)]
    meta = dict(old_first=min(first), old_last=max(y25), new_first=min(have), new_last=max(have))
    return out, meta


def sector_of(code):
    s = code[:2]
    return {"32": "31", "33": "31", "45": "44", "49": "48"}.get(s, s)


def bea():
    d = pd.read_csv(BEA)
    d = d[~d["bea_code"].str.endswith("X") & d["year"].isin([2021, 2023, 2025])].copy()
    d["sector"] = d["bea_code"].map(sector_of)
    sw = d.groupby(["sector", "year"])["sw_inv"].sum()
    go = d.drop_duplicates(["go_group", "year"]).groupby(["sector", "year"])["go_den"].sum()
    r = (sw / go * 100).unstack()
    return pd.DataFrame({"sw_2025": r[2025], "sw_chg_21_25": r[2025] - r[2021], "sw_chg_23_25": r[2025] - r[2023],
                         "go_2025": go.unstack()[2025]})


def main():
    b, meta = btos()
    s = bea()
    D = b.join(s, how="inner")
    D = D[D.index.isin(NAMES)]
    D.insert(0, "name", D.index.map(NAMES))
    D.index.name = "sector"
    D.to_csv(os.path.join(tr.OUT, "ai_btos.csv"), float_format="%.4g")
    rows = []
    for ai in ["ai_old_2025", "ai_old_change", "ai_new"]:
        for sw in ["sw_2025", "sw_chg_21_25", "sw_chg_23_25"]:
            for lab, X in [("all", D), ("without information", D[D.index != "51"])]:
                X = X[[ai, sw]].dropna()
                rows.append(dict(ai=ai, sw=sw, sample=lab, n=len(X), pearson=X[ai].corr(X[sw]),
                                 spearman=X[ai].rank().corr(X[sw].rank())))
    C = pd.DataFrame(rows)
    for k, v in meta.items():
        C = pd.concat([C, pd.DataFrame([dict(ai="meta", sw=k, sample="", n=v)])])
    C.to_csv(os.path.join(tr.OUT, "ai_btos_corr.csv"), index=False, float_format="%.4g")
    print(D.round(2).to_string())
    print(C.round(2).to_string())


if __name__ == "__main__":
    main()
