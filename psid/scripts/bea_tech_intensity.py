"""Technology and R&D intensity by BEA industry and year, from BEA's detailed fixed-asset tables.

Usage: python3 -I psid/scripts/bea_tech_intensity.py [DOWNLOAD_DIR]
Downloads (if not already in DOWNLOAD_DIR, default /tmp/bea):
  https://apps.bea.gov/national/FA2004/Details/xls/detailnonres_inv1.xlsx  investment by industry and asset type
  https://apps.bea.gov/national/FA2004/Details/xls/detailnonres_stk1.xlsx  current-cost net stock, same detail
Writes psid/tech/bea_tech_intensity.csv: one row per BEA industry (74 private industries, 2017 NAICS basis) and
year 1947-2025 (public BEA data, aggregates only).

Measures (shares of the industry's private nonresidential fixed assets, equipment + structures + IPP):
  rd_inv_share     R&D investment / total investment
  rd_stock_share   R&D net stock / total net stock
  ict_inv_share    (computers and peripherals EP1A-EP1H + communications equipment EP20 + software ENS1-3) / total investment
  ict_stock_share  same, net stocks
  sw_inv_share     software investment / total investment
  plus the dollar amounts (millions, current dollars): rd_inv, ict_inv, sw_inv, tot_inv, rd_stock, ict_stock, tot_stock.
BEA warns that the industry-by-asset detail is of lower quality than published aggregates (judgmental trends for
some cells), so treat year-to-year wiggles in small industries with care.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "psid" / "tech" / "bea_tech_intensity.csv"
URL = "https://apps.bea.gov/national/FA2004/Details/xls/"
FILES = {"inv": "detailnonres_inv1.xlsx", "stock": "detailnonres_stk1.xlsx"}

ICT = [f"EP1{c}" for c in "ABCDEFGH"] + ["EP20", "ENS1", "ENS2", "ENS3"]
SW = ["ENS1", "ENS2", "ENS3"]


def load(path):
    d = pd.read_excel(path, "Datasets")
    d = d.rename(columns={d.columns[0]: "series"})
    d["industry"] = d.series.str[3:7]
    d["asset"] = d.series.str[8:].str.replace(".A", "", regex=False)
    long = d.drop(columns="series").melt(["industry", "asset"], var_name="year", value_name="v")
    long["year"] = long.year.astype(int)
    return long.pivot_table(index=["industry", "year"], columns="asset", values="v", aggfunc="sum")


# Pseudo-industries for workers outside the sub-industry that performs most of a BEA industry's R&D (see
# industry_to_bea.py OWN): the R&D asset type of that sub-industry is removed from numerator and denominator.
EXCL = {"5412X": ("5412", "RD70"), "3250X": ("3250", "RD11"), "336OX": ("336O", "RD32"), "6100X": ("6100", "RD91"),
        "8100": ("8100", "RD92")}   # 8100: R&D of nonprofit research institutions, not of repair or personal services
PROXY = {"5110X": "3230"}           # newspaper/book publishing: printing industry values (5110's R&D is software's)


def measures(w, tag, drop=None):
    w = w.copy()
    tot = w[["EQ00", "ST00", "IP00"]].sum(axis=1)
    if drop:
        tot = tot - w[drop]
        w[drop] = 0
    rd = w[[c for c in w.columns if c.startswith("RD")]].sum(axis=1)
    ict = w[[c for c in ICT if c in w]].sum(axis=1)
    sw = w[[c for c in SW if c in w]].sum(axis=1)
    out = pd.DataFrame({f"rd_{tag}": rd, f"ict_{tag}": ict, f"sw_{tag}": sw, f"tot_{tag}": tot})
    for k in ("rd", "ict", "sw"):
        out[f"{k}_{tag}_share"] = np.where(tot > 0, out[f"{k}_{tag}"] / tot, np.nan)
    return out


def main():
    dl = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/bea")
    dl.mkdir(parents=True, exist_ok=True)
    for f in FILES.values():
        if not (dl / f).exists():
            subprocess.run(["curl", "-sfL", "-o", str(dl / f), URL + f], check=True)
    wi, ws = load(dl / FILES["inv"]), load(dl / FILES["stock"])
    out = measures(wi, "inv").join(measures(ws, "stock"))
    for new, (base, asset) in EXCL.items():
        sub = lambda w: w.xs(base, level=0, drop_level=False).rename(index={base: new}, level=0)
        x = measures(sub(wi), "inv", asset).join(measures(sub(ws), "stock", asset))
        out = pd.concat([out.drop(index=new, level=0, errors="ignore"), x])
    for new, base in PROXY.items():
        out = pd.concat([out, out.xs(base, level=0, drop_level=False).rename(index={base: new}, level=0)])
    out = out.reset_index()
    out = out[out.year >= 1947].drop(columns=["sw_stock", "sw_stock_share"])
    names = pd.read_excel(dl / FILES["inv"], "readme", header=None)
    names = names[names[1].astype(str).str.fullmatch(r"[0-9A-Z]{4}")].set_index(1)[0].str.strip()
    names = pd.concat([names, pd.Series({"5110X": "Publishing except software (printing values as proxy)",
                                         "5412X": "Prof. and technical services except scientific R&D (excl. RD70)",
                                         "3250X": "Chemical products except pharmaceuticals (excl. RD11)",
                                         "336OX": "Other transportation equipment except aerospace (excl. RD32)",
                                         "6100X": "Educational services except colleges (excl. RD91)"})])
    out.insert(1, "bea_title", out.industry.map(names))
    out = out.rename(columns={"industry": "bea_code"})
    cols = ["bea_code", "bea_title", "year", "rd_inv_share", "rd_stock_share", "ict_inv_share", "ict_stock_share",
            "sw_inv_share", "rd_inv", "ict_inv", "sw_inv", "tot_inv", "rd_stock", "ict_stock", "tot_stock"]
    OUT.parent.mkdir(exist_ok=True)
    out[cols].to_csv(OUT, index=False, float_format="%.6g")
    print(out[out.year.isin([1970, 1990, 2010, 2022])].pivot_table(index="bea_code", columns="year",
                                                                    values="rd_stock_share").round(3).to_string())


if __name__ == "__main__":
    main()
