"""Technology and R&D intensity by BEA industry and year, from BEA's detailed fixed-asset tables.

Usage: python3 -I psid/scripts/bea_tech_intensity.py [DOWNLOAD_DIR]
Downloads (if not already in DOWNLOAD_DIR, default /tmp/bea):
  https://apps.bea.gov/national/FA2004/Details/xls/detailnonres_inv1.xlsx  investment by industry and asset type
  https://apps.bea.gov/national/FA2004/Details/xls/detailnonres_stk1.xlsx  current-cost net stock, same detail
  https://apps.bea.gov/industry/Release/ZIP/UGdpByInd.zip  underlying GDP by industry (GrossOutput.xlsx, sheet
      UGO205-A, gross output by industry 1997-2025)
  https://www.bea.gov/sites/default/files/2020-11/KLEMS-Research-Tables-Underlying-Data_0.xlsx  BEA-BLS integrated
      production account research data, nominal gross output by industry 1947-2016 (used for 1963-1996)
Writes psid/tech/bea_tech_intensity.csv: one row per BEA industry (74 private industries, 2017 NAICS basis) and
year 1947-2025 (public BEA data, aggregates only).

Measures (shares of the industry's private nonresidential fixed assets, equipment + structures + IPP):
  rd_inv_share     R&D investment / total investment
  rd_stock_share   R&D net stock / total net stock
  ict_inv_share    (computers and peripherals EP1A-EP1H + communications equipment EP20 + software ENS1-3) / total investment
  ict_stock_share  same, net stocks
  sw_inv_share     software investment / total investment
  rd_go            R&D investment / gross output (R&D over sales), 1963-2025. 1997-2025 from the GDP-by-industry
                   tables; 1963-1996 moves each industry's 1997 output back with the growth of the KLEMS industry
                   (61 private industries) that contains it. Gross output is sales plus inventory change; for trade it is the margin, so trade
                   ratios are relative to margins. Industries that BEA's gross output table combines (2212+2213;
                   5210+5221+5223+5229) get the combined ratio; wholesale line 82 (electronic markets and agents) is
                   split between durable and nondurable in proportion to their other lines; real estate excludes
                   owner-occupied housing; 8100 excludes private households.
  sw_go            software investment / gross output (software over sales), 1963-2025: same gross output and same
                   handling of combined gross-output groups as rd_go (sw_go = sw_go_num / go_den)
  plus the dollar amounts (millions, current dollars): rd_inv, ict_inv, sw_inv, tot_inv, rd_stock, ict_stock, tot_stock,
  go (gross output). rd_go = rd_go_num / go_den exactly: for most industries rd_go_num = rd_inv and go_den = go; for
  industries that share a gross-output line (go_group, e.g. 2212+2213) they are the group's summed R&D and output and
  go is blank. sw_go_num is the same for software (sw_inv, summed over the group).
BEA warns that the industry-by-asset detail is of lower quality than published aggregates (judgmental trends for
some cells), so treat year-to-year wiggles in small industries with care.
"""
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "psid" / "tech" / "bea_tech_intensity.csv"
URL = "https://apps.bea.gov/national/FA2004/Details/xls/"
FILES = {"inv": "detailnonres_inv1.xlsx", "stock": "detailnonres_stk1.xlsx"}
GO_URL = "https://apps.bea.gov/industry/Release/ZIP/UGdpByInd.zip"
KLEMS_URL = ("https://www.bea.gov/sites/default/files/2020-11/KLEMS-Research-Tables-Underlying-Data_0.xlsx")
KLEMS_FIRST = 1963   # the 1963-2016 sheet has 61 private industries; the 1947-1963 sheet is coarser

ICT = [f"EP1{c}" for c in "ABCDEFGH"] + ["EP20", "ENS1", "ENS2", "ENS3"]
SW = ["ENS1", "ENS2", "ENS3"]
# BEA's R&D asset types (business by industry, nonprofit, other); R&D intensity is their sum, so all must be present
RD = ["RD11", "RD12", "RD21", "RD22", "RD23", "RD24", "RD25", "RD31", "RD32", "RD40", "RD50", "RD60", "RD70", "RD80",
      "RD91", "RD92", "RDOM"]


def load(path):
    d = pd.read_excel(path, "Datasets")
    d = d.rename(columns={d.columns[0]: "series"})
    d["industry"] = d.series.str[3:7]
    d["asset"] = d.series.str[8:].str.replace(".A", "", regex=False)
    validate(d, path)
    long = d.drop(columns="series").melt(["industry", "asset"], var_name="year", value_name="v")
    long["year"] = long.year.astype(int)
    return long.pivot(index=["industry", "year"], columns="asset", values="v")


def validate(d, path):
    """Stop on any change to the BEA file's layout, so a missing input can never turn into a zero intensity. The file
    is a full industry x asset grid (74 x 99 in the 2025 release) with a value in every cell; BEA's own zeros are
    real zeros. Every series the measures use must be there, numeric and non-missing in every year."""
    name = Path(path).name
    years = [c for c in d.columns if c not in ("series", "industry", "asset")]
    assert years and all(str(y).isdigit() for y in years), f"{name}: unexpected year columns"
    assert not d.series.duplicated().any(), f"{name}: duplicate series"
    grid = pd.crosstab(d.industry, d.asset)
    assert grid.isin([1]).all().all(), f"{name}: not a full industry x asset grid ({int((grid == 0).sum().sum())} gaps)"
    need = ["EQ00", "ST00", "IP00"] + ICT
    lack = [a for a in need if a not in grid.columns]
    assert not lack, f"{name}: asset series missing: {lack}"
    have = sorted(a for a in grid.columns if a.startswith("RD"))
    assert have == RD, (f"{name}: R&D asset series differ from the expected {len(RD)}: missing "
                        f"{sorted(set(RD) - set(have))}, new {sorted(set(have) - set(RD))} (update RD after checking BEA's list)")
    v = d[years].apply(pd.to_numeric, errors="coerce")
    bad = v.isna() & d[years].notna()
    assert not bad.any().any(), f"{name}: non-numeric cells"
    gaps = v.isna().any(axis=1)
    assert not gaps.any(), f"{name}: missing values in {d.series[gaps].head().tolist()}"


# Pseudo-industries for workers outside the sub-industry that performs most of a BEA industry's R&D (see
# industry_to_bea.py OWN): the R&D asset type of that sub-industry is removed from numerator and denominator.
EXCL = {"5412X": ("5412", "RD70"), "3250X": ("3250", "RD11"), "336OX": ("336O", "RD32"), "6100X": ("6100", "RD91"),
        "8100": ("8100", "RD92")}   # 8100: R&D of nonprofit research institutions, not of repair or personal services
PROXY = {"5110X": "3230"}           # newspaper/book publishing: printing industry values (5110's R&D is software's)


# Gross output lines (UGO205-A "Line" numbers) for each fixed-asset industry or combination of industries. A minus sign
# subtracts a line. Wholesale line 82 is split below.
GO_LINES = {
    ("110C",): [4], ("113F",): [7], ("2110",): [9], ("2120",): [10], ("2130",): [11], ("2211",): [13],
    ("2212", "2213"): [14], ("2300",): [15], ("3210",): [26], ("3270",): [27], ("3310",): [28], ("3320",): [31],
    ("3330",): [32], ("3340",): [37], ("3350",): [43], ("336M",): [44], ("336O",): [49], ("336OX",): [51],
    ("3370",): [52], ("3380",): [54], ("3390",): [55], ("3110",): [58], ("3120",): [59, 60], ("313T",): [61],
    ("315A",): [62], ("3220",): [63], ("3230",): [64], ("3240",): [65], ("3250",): [66], ("3250X",): [66, -69],
    ("3260",): [71], ("4210",): [73, 74, 75, 76, 77], ("4220",): [78, 79, 80, 81], ("4410",): [85], ("4450",): [86],
    ("4520",): [87], ("442R",): [88], ("4810",): [96], ("4820",): [97], ("4830",): [98], ("4840",): [99],
    ("4850",): [100], ("4860",): [101], ("487S",): [102], ("4930",): [105], ("5110",): [107], ("5120",): [110],
    ("5130",): [111], ("5140",): [116], ("5210", "5221", "5223", "5229"): [121], ("5230",): [122],
    ("524A",): [124, 125], ("5243",): [126], ("5250",): [127], ("5310",): [129, -131], ("5320",): [134],
    ("5411",): [137], ("5415",): [138], ("5412",): [139], ("5412X",): [139, -143], ("5500",): [146],
    ("5610",): [148], ("5620",): [152], ("6100",): [154], ("6100X",): [154], ("6210",): [156], ("622H",): [162],
    ("6230",): [163], ("6240",): [164], ("711A",): [167], ("7130",): [168], ("7210",): [170], ("7220",): [171],
    ("8100",): [173, 174, 175],
}


# BEA-BLS KLEMS research-file industry (indnum) containing each gross-output group, for 1963-1996.
KLEMS_IND = {
    "110C": 1, "113F": 2, "2110": 3, "2120": 4, "2130": 5, "2211": 6, "2212+2213": 6, "2300": 7, "3210": 8,
    "3270": 9, "3310": 10, "3320": 11, "3330": 12, "3340": 13, "3350": 14, "336M": 15, "336O": 16, "336OX": 16,
    "3370": 17, "3380": 18, "3390": 18, "3110": 19, "3120": 19, "313T": 20, "315A": 21, "3220": 22, "3230": 23,
    "3240": 24, "3250": 25, "3250X": 25, "3260": 26, "4210": 27, "4220": 27, "4410": 28, "4450": 28, "4520": 28,
    "442R": 28, "4810": 29, "4820": 30, "4830": 31, "4840": 32, "4850": 33, "4860": 34, "487S": 35, "4930": 36,
    "5110": 37, "5120": 38, "5130": 39, "5140": 40, "5210+5221+5223+5229": 41, "5230": 42, "524A": 43, "5243": 43,
    "5250": 44, "5310": 45, "5320": 46, "5411": 47, "5415": 48, "5412": 49, "5412X": 49, "5500": 50, "5610": 51,
    "5620": 52, "6100": 53, "6100X": 53, "6210": 54, "622H": 55, "6230": 55, "6240": 56, "711A": 57, "7130": 58,
    "7210": 59, "7220": 60, "8100": 61,
}


def klems_back(go, dl):
    """Extend gross output to 1963-1996: each group's 1997 value moved back with the growth of the KLEMS industry
    that contains it (BEA-BLS research file for 1947-2016). Groups sharing a KLEMS industry keep their 1997 shares."""
    f = dl / Path(KLEMS_URL).name
    if not f.exists():
        subprocess.run(["curl", "-sfL", "-A", "Mozilla/5.0", "-o", str(f), KLEMS_URL], check=True)
    k = pd.read_excel(f, "1963-2016", header=1)
    assert k.loc[k.indnum == 49, "Description"].iloc[0].startswith("Miscellaneous professional"), "KLEMS file changed"
    k = k.pivot_table(index="indnum", columns="yr", values="go.")
    idx = k.loc[:, KLEMS_FIRST:1996].div(k[1997], axis=0)       # KLEMS output relative to its 1997 level
    need = sorted(set(KLEMS_IND.values()))
    assert idx.reindex(need).notna().all().all() and (k.reindex(need)[1997] > 0).all(), "KLEMS: missing gross output"
    rows = []
    for (grp, code), d in go.groupby(["go_group", "bea_code"]):
        base = d.loc[d.year == 1997, "go"].iloc[0]
        r = idx.loc[KLEMS_IND[grp]] * base
        rows.append(pd.DataFrame({"go_group": grp, "bea_code": code, "year": r.index.astype(int), "go": r.values}))
    return pd.concat([go] + rows)


def gross_output(dl):
    """Gross output (millions of current dollars) by fixed-asset industry code, 1997-2025, as a long frame."""
    zp = dl / "UGdpByInd.zip"
    if not zp.exists():
        subprocess.run(["curl", "-sfL", "-o", str(zp), GO_URL], check=True)
    with zipfile.ZipFile(zp) as z:
        name = next(n for n in z.namelist() if n.endswith("GrossOutput.xlsx"))
        d = pd.read_excel(z.open(name), "UGO205-A", header=None)
    hdr = d.index[d[0].astype(str).str.strip() == "Line"][0]
    years = {c: int(v) for c, v in d.loc[hdr].items() if isinstance(v, (int, float)) and 1900 < v < 2100}
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].copy()
    d.index = d[0].astype(int)
    assert d.loc[82, 1].strip().startswith("Wholesale electronic markets") and d.loc[143, 1].strip().startswith(
        "Scientific research") and d.loc[131, 1].strip() == "Owner-occupied housing", "UGO205-A line numbers moved"
    v = d[list(years)].rename(columns=years).apply(pd.to_numeric, errors="coerce")
    used = sorted({abs(l) for ls in GO_LINES.values() for l in ls} | {73, 74, 75, 76, 77, 78, 79, 80, 81, 82})
    gap = v.loc[used].isna().any(axis=1)
    assert not gap.any(), f"UGO205-A: missing gross output on lines {list(gap[gap].index)}"
    dur, nondur = v.loc[[73, 74, 75, 76, 77]].sum(), v.loc[[78, 79, 80, 81]].sum()
    rows = []
    for codes, lines in GO_LINES.items():
        go = sum(np.sign(l) * v.loc[abs(l)] for l in lines)
        if codes == ("4210",):
            go = go + v.loc[82] * dur / (dur + nondur)
        if codes == ("4220",):
            go = go + v.loc[82] * nondur / (dur + nondur)
        rows += [pd.DataFrame({"go_group": "+".join(codes), "bea_code": c, "year": go.index, "go": go.values})
                 for c in codes]
    return klems_back(pd.concat(rows), dl)


def measures(w, tag, drop=None):
    assert not w.isna().any().any(), f"missing BEA cells in {tag}"   # load() validated the file; keep it that way
    w = w.copy()
    tot = w[["EQ00", "ST00", "IP00"]].sum(axis=1)
    if drop:
        tot = tot - w[drop]
        w[drop] = 0
    rd = w[RD].sum(axis=1)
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
    # R&D over gross output. Combined gross-output groups get the group's summed R&D over its summed output.
    go = gross_output(dl).rename(columns={"bea_code": "industry"})
    go = go.merge(out[["industry", "year", "rd_inv", "sw_inv"]], on=["industry", "year"], how="left")
    gap = go.rd_inv.isna() | go.sw_inv.isna() | go.go.isna()
    assert not gap.any(), f"gross output rows without R&D investment or output: {go.loc[gap, 'industry'].unique()[:5]}"
    go["rd_grp"] = go.groupby(["go_group", "year"]).rd_inv.transform("sum")
    go["go_grp"] = go.groupby(["go_group", "year"]).go.transform("sum") / go.groupby(["go_group", "year"]).go.transform("size")
    go["rd_go"] = np.where(go.go_grp > 0, go.rd_grp / go.go_grp, np.nan)
    go["sw_grp"] = go.groupby(["go_group", "year"]).sw_inv.transform("sum")
    go["sw_go"] = np.where(go.go_grp > 0, go.sw_grp / go.go_grp, np.nan)
    go["go_group"] = np.where(go.go_group.str.contains("+", regex=False), go.go_group, go.industry)
    go["go"] = np.where(go.go_group.str.contains("+", regex=False), np.nan, go.go)   # combined: no per-industry output
    go = pd.concat([go] + [go[go.industry == base].assign(industry=new) for new, base in PROXY.items()])
    go = go.rename(columns={"rd_grp": "rd_go_num", "sw_grp": "sw_go_num", "go_grp": "go_den"})
    out = out.merge(go[["industry", "year", "go", "rd_go", "rd_go_num", "sw_go", "sw_go_num", "go_den", "go_group"]], on=["industry", "year"],
                    how="left")
    names = pd.read_excel(dl / FILES["inv"], "readme", header=None)
    names[1] = names[1].astype(str).str.strip()
    names = names[names[1].str.fullmatch(r"[0-9A-Z]{4}")].set_index(1)[0].str.strip()
    names = pd.concat([names, pd.Series({"5110X": "Publishing except software (printing values as proxy)",
                                         "5412X": "Prof. and technical services except scientific R&D (excl. RD70)",
                                         "3250X": "Chemical products except pharmaceuticals (excl. RD11)",
                                         "336OX": "Other transportation equipment except aerospace (excl. RD32)",
                                         "6100X": "Educational services except colleges (excl. RD91)"})])
    out.insert(1, "bea_title", out.industry.map(names))
    out = out.rename(columns={"industry": "bea_code"})
    cols = ["bea_code", "bea_title", "year", "rd_inv_share", "rd_stock_share", "ict_inv_share", "ict_stock_share",
            "sw_inv_share", "rd_go", "sw_go", "rd_inv", "ict_inv", "sw_inv", "tot_inv", "rd_stock", "ict_stock", "tot_stock",
            "go", "rd_go_num", "sw_go_num", "go_den", "go_group"]
    OUT.parent.mkdir(exist_ok=True)
    out[cols].to_csv(OUT, index=False, float_format="%.6g")
    missing = sorted(set(out.bea_code) - set(c for k in GO_LINES for c in k) - set(PROXY))
    assert not missing, f"no gross output mapping for {missing}"
    print(out[out.year.isin([1997, 2010, 2022])].pivot_table(index="bea_code", columns="year",
                                                             values="rd_go").round(4).to_string())


if __name__ == "__main__":
    main()
