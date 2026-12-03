"""Technology / R&D intensity by year at three industry levels, for merging with the worker panel.

Usage: python3 -I psid/scripts/tech_by_group.py [PANEL_DIR]
Reads PANEL_DIR/worker_panel.csv (default /mnt/project-files/psid), psid/crosswalks/industry_to_bea.csv and
psid/tech/bea_tech_intensity.csv. Writes (aggregates only):
  psid/tech/tech_intensity_bea.csv  bea_code x year  (merge on bea_code, year)
  psid/tech/tech_intensity_23.csv   industry_code23 x year
  psid/tech/tech_intensity_16.csv   industry_code x year
  psid/crosswalks/industry_bea_to_groups.csv  BEA industry x 23 group x 16 group, with PSID worker shares

A group's intensity is the weighted mean of its BEA industries' intensities, with weights = PSID employed heads'
and spouses' person weights across those BEA industries, pooled over all years (fixed within the group, so the series
moves only when industries' intensities move, not when the PSID mix shifts). Workers whose code spans several BEA
industries count in each piece by the crosswalk weight. Government and private households have no BEA value, so
public administration / armed forces / private households have no intensity.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "psid" / "scripts"))
from build_worker_panel import bea_pieces  # noqa: E402

PANEL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/project-files/psid")
TECH = ["rd_stock_share", "rd_inv_share", "rd_go", "ict_stock_share", "ict_inv_share", "sw_inv_share"]
# components of the ratios (millions of current dollars), BEA-level file only: group values are means of ratios
COMP = ["rd_inv", "tot_inv", "rd_stock", "tot_stock", "ict_inv", "ict_stock", "sw_inv", "rd_go_num", "go_den", "go",
        "go_group"]


def main():
    df = pd.read_csv(PANEL / "worker_panel.csv", low_memory=False,
                     usecols=["year", "employed", "person_weight", "industry_code", "industry_label", "industry_code23",
                              "industry_label23", "industry_src", "industry_vintage", "industry_code_orig",
                              "industry_code_psid2d"])
    tech = pd.read_csv(ROOT / "psid" / "tech" / "bea_tech_intensity.csv")
    xw = pd.read_csv(ROOT / "psid" / "crosswalks" / "industry_to_bea.csv")
    out_dir = ROOT / "psid" / "tech"

    bea = tech[(tech.year >= 1967) & (tech.year <= 2022)][["bea_code", "bea_title", "year"] + TECH + COMP]
    bea.to_csv(out_dir / "tech_intensity_bea.csv", index=False, float_format="%.6g")
    bea = bea.drop(columns=COMP)

    df = df.reset_index(drop=True)
    m = bea_pieces(df, xw)
    m = m[~m.bea_code.isin(["GOV", "HH"])]
    m["w"] = m.weight * df.person_weight.values[m.row] * (df.employed.values[m.row] == 1)
    for level, col, lab in (("16", "industry_code", "industry_label"), ("23", "industry_code23", "industry_label23")):
        m["g"] = df[col].values[m.row]
        sh = m.dropna(subset=["g"]).groupby(["g", "bea_code"]).w.sum()
        sh = (sh / sh.groupby(level=0).transform("sum")).rename("share").reset_index()
        sh = sh[sh.share > 0]
        x = sh.merge(bea, on="bea_code")
        rows = []
        for (g, y), d in x.groupby(["g", "year"]):
            r = {col: int(g), "year": y, "n_bea": len(d), "top_bea": d.loc[d.share.idxmax(), "bea_code"]}
            for t in TECH:
                ok = d[t].notna()
                r[t] = np.average(d.loc[ok, t], weights=d.loc[ok, "share"]) if ok.any() else np.nan
            rows.append(r)
        o = pd.DataFrame(rows)
        labels = df.dropna(subset=[col]).drop_duplicates(col).set_index(col)[lab]
        o.insert(1, lab, o[col].map(labels))
        o.to_csv(out_dir / f"tech_intensity_{level}.csv", index=False, float_format="%.6g")
        if level == "23":
            pairs = m.dropna(subset=["g"]).groupby(["bea_code", "g"]).w.sum().rename("w").reset_index()
        print(level, o.pivot_table(index=lab, columns="year", values="rd_stock_share")[[1970, 1990, 2010, 2022]]
              .round(3).to_string())

    # crosswalk BEA industry x 23 group (x 16 group) with PSID worker shares, pooled over all years
    g16 = pd.read_csv(ROOT / "psid" / "crosswalks" / "industry_groups_23_to_16.csv").set_index("code23")
    pairs = pairs[pairs.w > 0].rename(columns={"g": "code23"}).astype({"code23": int})
    pairs["code16"] = pairs.code23.map(g16.code16)
    pairs["share_of_bea"] = pairs.w / pairs.groupby("bea_code").w.transform("sum")
    pairs["share_of_23"] = pairs.w / pairs.groupby("code23").w.transform("sum")
    pairs["share_of_16"] = pairs.w / pairs.groupby("code16").w.transform("sum")
    pairs["bea_title"] = pairs.bea_code.map(xw.drop_duplicates("bea_code").set_index("bea_code").bea_title)
    pairs["label23"], pairs["label16"] = (pairs.code23.map(g16.label23),
                                         pairs.code16.map(g16.drop_duplicates("code16").set_index("code16").label16))
    cw = ROOT / "psid" / "crosswalks" / "industry_bea_to_groups.csv"
    pairs[["bea_code", "bea_title", "code23", "label23", "code16", "label16", "share_of_bea", "share_of_23",
           "share_of_16"]].sort_values(["bea_code", "share_of_bea"], ascending=[True, False]).to_csv(
        cw, index=False, float_format="%.4f")
    print("BEA industries mapping to one 23-group:", (pairs.groupby("bea_code").size() == 1).sum(), "of",
          pairs.bea_code.nunique(), "; with share_of_bea >= 0.9:",
          (pairs.groupby("bea_code").share_of_bea.max() >= 0.9).sum())


if __name__ == "__main__":
    main()
