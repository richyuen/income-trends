"""Build psid/crosswalks/industry_crosswalk.csv: every PSID industry code vintage -> one harmonized
industry scheme (17 groups on the 1990 Census / SIC basis).

Usage: python3 -I psid/scripts/industry_crosswalk.py CENSUS_XWALK_XLS [FAMILY_PARQUET [SPOUSE_INDUSTRY_PARQUET]]

CENSUS_XWALK_XLS is the Census Bureau's "industry-crosswalk-90-00-02-07-12.xls"
(https://www2.census.gov/programs-surveys/demo/guidance/industry-occupation/). It gives, for every
Census 2000 and Census 2012 industry code, the 1990 Census code it came from. FAMILY_PARQUET (optional)
adds the number of PSID head-years carrying each code, so unmapped codes show up.

Vintages in PSID (see psid/README.md):
  census1970      1968-1980 retrospective codes (selected heads) and 1981-2001 surveys, 3-digit 1970 Census
  psid_2d         1971-1980 original PSID 2-digit industry codes (fallback when no retrospective code)
  census2000      2003-2015 surveys, 3-digit Census 2000 codes
  census2012      2017-2023 surveys, 4-digit Census 2012 codes
The 1970 codes are mapped by the ranges of the 1970 Census list ("1970-code-list-industry-and-occupation.pdf",
same Census page), moved to the 1990 group where the 1990 scheme put the industry elsewhere.
"""
import re
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "crosswalks" / "industry_crosswalk.csv"

GROUPS = {
    1: "Agriculture, forestry, and fisheries",
    2: "Mining",
    3: "Construction",
    4: "Manufacturing, durable goods",
    5: "Manufacturing, nondurable goods",
    6: "Transportation, communications, and utilities",
    7: "Wholesale trade",
    8: "Retail trade (incl. eating and drinking places)",
    9: "Finance, insurance, and real estate",
    10: "Business and repair services",
    11: "Personal services (incl. private households, hotels)",
    12: "Entertainment and recreation services",
    13: "Health services",
    14: "Educational services",
    15: "Other professional and social services",
    16: "Public administration (incl. active duty military)",
}

# Finer alternative: the 23 major industry groups of the 1990-basis Census scheme, numbered exactly as the CPS
# ASEC major industry recode A-MJIND in the 1992-2002 files (CPS March 2002 technical documentation, cpsmar02.pdf).
# Each of the 16 groups is a union of these (GROUPS23_TO_16); checked in main().
GROUPS23 = {
    1: "Agriculture", 2: "Mining", 3: "Construction", 4: "Manufacturing, durable goods",
    5: "Manufacturing, nondurable goods", 6: "Transportation", 7: "Communications",
    8: "Utilities and sanitary services", 9: "Wholesale trade", 10: "Retail trade",
    11: "Finance, insurance, and real estate", 12: "Private households", 13: "Business and repair services",
    14: "Personal services, except private households", 15: "Entertainment and recreation services",
    16: "Hospitals", 17: "Medical services, except hospitals", 18: "Educational services", 19: "Social services",
    20: "Other professional services", 21: "Forestry and fisheries", 22: "Public administration",
    23: "Armed forces",
}
# CPS ASEC 1992-2002 longest-job major industry recode WEMIND (14 civilian groups); armed forces has no code.
GROUPS23_TO_WEMIND = {1: 1, 21: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 6, 8: 6, 9: 7, 10: 8, 11: 9, 13: 10, 12: 11,
                      14: 11, 15: 12, 16: 13, 17: 13, 18: 13, 19: 13, 20: 13, 22: 14}
GROUPS23_TO_16 = {1: 1, 21: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 6, 8: 6, 9: 7, 10: 8, 11: 9, 13: 10, 12: 11,
                  14: 11, 15: 12, 16: 13, 17: 13, 18: 14, 19: 15, 20: 15, 22: 16, 23: 16}


def g23_1990(c):
    """1990 Census industry code -> 23 groups. Reproduces the CPS recode exactly: in ASEC 1996 and 2002 these
    ranges applied to the longest-job 1990 code give Census's own detailed recode (WEIND) group for every worker."""
    for lo, hi, g in [(10, 30, 1), (31, 32, 21), (40, 50, 2), (60, 60, 3), (100, 222, 5), (230, 392, 4),
                      (400, 432, 6), (440, 442, 7), (450, 472, 8), (500, 571, 9), (580, 691, 10), (700, 712, 11),
                      (721, 760, 13), (761, 761, 12), (762, 791, 14), (800, 810, 15), (831, 831, 16),
                      (812, 840, 17), (841, 841, 20), (842, 860, 18), (861, 871, 19), (872, 893, 20),
                      (900, 932, 22), (940, 960, 23)]:
        if lo <= c <= hi:
            return g
    return None


def g23_1970(c):
    """1970 Census industry code -> 23 groups (1970 list as in IPUMS IND1970), with the same moves as g1970.
    499 (transportation, communications and utilities, not specified) straddles three groups: left blank."""
    special = {907: 6, 729: 20, 738: 20, 398: 4, 849: 20}
    if c in special:
        return special[c]
    for lo, hi, g in [(17, 19, 1), (27, 29, 21), (47, 58, 2), (67, 78, 3), (107, 267, 4), (268, 399, 5),
                      (407, 429, 6), (447, 449, 7), (467, 479, 8), (507, 599, 9), (607, 699, 10), (707, 719, 11),
                      (727, 767, 13), (769, 769, 12), (770, 799, 14), (807, 817, 15), (838, 838, 16),
                      (828, 848, 17), (857, 868, 18), (878, 879, 19), (869, 899, 20), (917, 947, 22)]:
        if lo <= c <= hi:
            return g
    return None


# PSID 2-digit codes (1971-1980 fallback). 83 personal services (incl. private households?), 86 all health
# (hospitals and other) and 88 professional services (social and other) straddle two of the 23 groups: left blank.
PSID2D_23 = {11: 1, 21: 2, 30: 4, 31: 4, 32: 4, 33: 4, 34: 4, 49: 4, 40: 5, 41: 5, 42: 5, 43: 5, 44: 5, 45: 5,
             46: 5, 85: 5, 51: 3, 55: 6, 56: 7, 57: 8, 61: 10, 62: 9, 71: 11, 81: 13, 82: 13, 84: 15, 87: 18,
             91: 23, 92: 22}
NEW23 = {"048": 2, "049": 2, "757": 20, "4585": 9, "5591": 10, "5592": 10, "6672": 13, "6675": 13, "6692": 7}


def g1990(c):
    """1990 Census industry code -> harmonized group (ranges of the 1990 classification, IPUMS IND1990 list)."""
    for lo, hi, g in [(10, 32, 1), (40, 50, 2), (60, 60, 3), (100, 222, 5), (230, 392, 4), (400, 472, 6),
                      (500, 571, 7), (580, 691, 8), (700, 712, 9), (721, 760, 10), (761, 791, 11), (800, 810, 12),
                      (812, 840, 13), (841, 841, 15), (842, 860, 14), (861, 893, 15), (900, 932, 16), (940, 960, 16)]:
        if lo <= c <= hi:
            return g
    return None


def g1970(c):
    """1970 Census industry code -> harmonized group. Ranges from the 1970 list, with the moves the 1980/1990
    scheme made between major groups: postal service (907) to transportation; commercial research labs (729)
    and management consulting (738) to professional services; 'not specified manufacturing' (398) to durable,
    as 1990 code 392 and 2000 code 399 are."""
    special = {907: (6, "postal service: public administration in 1970, transportation from 1980 (1990 code 412)"),
               729: (15, "commercial research labs: business services in 1970, professional in 1990 (891)"),
               738: (15, "management consulting: business services in 1970, professional in 1990 (892)"),
               398: (4, "not specified manufacturing: listed with nondurables in 1970, durable in 1990 (392)"),
               849: (15, "legal services (1990 code 841)")}
    if c in special:
        return special[c]
    for lo, hi, g in [(17, 29, 1), (47, 58, 2), (67, 78, 3), (107, 267, 4), (268, 399, 5), (407, 499, 6),
                      (507, 599, 7), (607, 699, 8), (707, 719, 9), (727, 767, 10), (769, 799, 11), (807, 817, 12),
                      (828, 848, 13), (857, 868, 14), (869, 899, 15), (917, 947, 16)]:
        if lo <= c <= hi:
            return g, "1970 range"
    return None, "not an industry (NA/DK or out of range)"


PSID2D = {11: 1, 21: 2, 30: 4, 31: 4, 32: 4, 33: 4, 34: 4, 49: 4, 40: 5, 41: 5, 42: 5, 43: 5, 44: 5, 45: 5, 46: 5,
          85: 5, 51: 3, 55: 6, 56: 6, 57: 6, 61: 8, 62: 7, 71: 9, 81: 10, 82: 10, 83: 11, 84: 12, 86: 13, 87: 14,
          88: 15, 91: 16, 92: 16}
PSID2D_NOTE = {49: "manufacturing, NA durable or nondurable: put with durable (as 1990 code 392)",
               85: "printing and publishing: nondurable manufacturing (SIC 27)",
               91: "armed services: folded into public administration (the 1970 Census scheme has no military industry)",
               69: "trade, NA wholesale or retail: left unmapped", 99: "NA/DK"}

# Census 2000/2012 categories with no 1990 equivalent ("New" in the Census crosswalk): our choice of group.
NEW = {"048": (2, "not specified mining"), "049": (2, "support activities for mining"),
       "757": (15, "management of companies: put with 1990 892 management services"),
       "4585": (7, "wholesale electronic markets"), "5591": (8, "electronic auctions (1990 663 mail order)"),
       "5592": (8, "mail-order houses (1990 663)"), "6672": (10, "internet publishing and web search (1990 732)"),
       "6675": (10, "internet publishing and broadcasting (1990 732)"),
       "6692": (6, "internet service providers: telecommunications (1990 441)")}


def census_codes(xls):
    x = pd.read_excel(xls, header=None, dtype=str).fillna("")
    start = x.index[x[0].str.strip() == "1990 Census"][0] + 1
    rows = []
    for _, r in x.iloc[start:].iterrows():
        c90, c00, title, c12 = (r[0].strip(), r[2].strip(), r[3].strip(), re.sub(r"\D", "", r[11]))
        c02 = re.sub(r"\D", "", r[5])
        if not c00 and not c12 and not c02:
            continue
        if c00 == "Old":
            continue
        m = re.match(r"(\d{2,3})", c90)
        new = c90.startswith("New")
        for vint, code in (("census2000", c00), ("census2012", c12), ("census2000", c02[:3] if c00.startswith("New") and c02 else "")):
            if not code or not code.isdigit():
                continue
            key = code if vint == "census2000" else code
            if m:
                g, note = g1990(int(m.group(1))), f"Census crosswalk: 1990 code {c90}"
                if 940 <= int(m.group(1)) <= 960:
                    note += "; military folded into public administration (no military industry in the 1970 scheme)"
            else:
                k3 = str(int(code)).zfill(3) if vint == "census2000" else str(int(code) // 10).zfill(3)
                g, note = NEW.get(str(int(code)), NEW.get(k3, (None, "new code, unmapped")))
                note = "no 1990 equivalent: " + note
            if m:
                g23 = g23_1990(int(m.group(1)))
            else:
                g23 = NEW23.get(str(int(code)), NEW23.get(k3))
            rows.append(dict(vintage=vint, code=int(code), ind1990=int(m.group(1)) if m else None,
                             harm=g, harm23=g23, title=title, rule=note))
    df = pd.DataFrame(rows).drop_duplicates(["vintage", "code"])
    return df


def main():
    cw = census_codes(sys.argv[1])
    # 1970 codes and PSID 2-digit codes: all codes 1-999 that the rules map, kept only if they are in the 1970 list
    # ranges or observed in the data.
    rows = []
    for c in range(17, 948):
        g, note = g1970(c)
        if g:
            rows.append(dict(vintage="census1970", code=c, ind1990=None, harm=g, harm23=g23_1970(c), title="", rule=note))
    c70 = pd.DataFrame(rows)
    p2 = pd.DataFrame([dict(vintage="psid_2d", code=c, ind1990=None, harm=PSID2D.get(c), harm23=PSID2D_23.get(c), title="",
                            rule=PSID2D_NOTE.get(c, "PSID 2-digit code")) for c in sorted(set(PSID2D) | {69, 99})])
    out = pd.concat([c70, p2, cw], ignore_index=True)
    # PSID 2000 codes: wild code 848 and NA 999; 2012: 9999 NA; 992/9920 unemployed
    if len(sys.argv) > 2:
        f = pd.read_parquet(sys.argv[2], columns=["indus_h", "indus_vint", "indus_h_orig", "indus_orig_vint"])
        vmap = {"census1970_3d": "census1970", "census1970_3d_retro": "census1970", "census2000_3d": "census2000",
                "census2012_4d": "census2012"}
        obs = (f.dropna(subset=["indus_h"]).assign(vintage=lambda d: d.indus_vint.map(vmap), code=lambda d: d.indus_h.astype(int))
               .groupby(["vintage", "code"]).size().rename("n_psid_heads").reset_index())
        o2 = (f.dropna(subset=["indus_h_orig"]).assign(vintage="psid_2d", code=lambda d: d.indus_h_orig.astype(int))
              .groupby(["vintage", "code"]).size().rename("n_psid_heads").reset_index())
        obs = pd.concat([obs, o2])
        out = out.merge(obs, on=["vintage", "code"], how="outer")
        out["n_psid_heads"] = out.n_psid_heads.fillna(0).astype(int)
        out["n_psid_spouses"] = 0
        if len(sys.argv) > 3:
            sp = pd.read_parquet(sys.argv[3])
            s1 = (sp.dropna(subset=["indus_sp"]).assign(vintage=lambda d: d.indus_sp_vint, code=lambda d: d.indus_sp.astype(int))
                  .groupby(["vintage", "code"]).size())
            s2 = (sp.dropna(subset=["indus_sp_psid2d"]).assign(vintage="psid_2d", code=lambda d: d.indus_sp_psid2d.astype(int))
                  .groupby(["vintage", "code"]).size())
            sc = pd.concat([s1, s2]).rename("n_sp").reset_index()
            out = out.drop(columns="n_psid_spouses").merge(sc, on=["vintage", "code"], how="outer")
            out["n_psid_spouses"] = out.n_sp.fillna(0).astype(int)
            out = out.drop(columns="n_sp")
            out["n_psid_heads"] = out.n_psid_heads.fillna(0).astype(int)
        # keep 1970 rows only where observed (the ranges include unused numbers)
        obs_n = out.n_psid_heads + out.n_psid_spouses
        out = out[(out.vintage != "census1970") | (obs_n > 0)]
        miss = out[out.harm.isna() & ((out.n_psid_heads + out.n_psid_spouses) > 0)]
        print("observed codes with no harmonized group:\n", miss.to_string())
        out.loc[out.harm.isna() & out.title.isna() & (out.vintage != "psid_2d"), "rule"] = "not a valid code in this vintage (wild code or NA/DK)"
    out["harm_label"] = out.harm.map(GROUPS)
    out["harm"] = out.harm.astype("Int64")
    out["harm23_label"] = out.harm23.map(GROUPS23)
    out["harm23"] = out.harm23.astype("Int64")
    both = out.dropna(subset=["harm", "harm23"])
    bad = both[both.harm23.astype(int).map(GROUPS23_TO_16) != both.harm.astype(int)]
    assert bad.empty, f"23 groups do not nest in the 16:\n{bad.to_string()}"
    miss23 = out[out.harm.notna() & out.harm23.isna()]
    print("codes with a 16-group but no 23-group code:\n", miss23[["vintage", "code", "harm", "rule"]].to_string())
    out["ind1990"] = out.ind1990.astype("Int64")
    out = out.sort_values(["vintage", "code"])
    OUT.parent.mkdir(exist_ok=True)
    out[["vintage", "code", "title", "ind1990", "harm", "harm_label", "harm23", "harm23_label", "rule"] + ([c for c in ["n_psid_heads", "n_psid_spouses"] if c in out])].to_csv(OUT, index=False)
    print(out.groupby("vintage").agg(codes=("code", "size"), mapped=("harm", "count"), mapped23=("harm23", "count")))
    g = pd.DataFrame([dict(code23=k, label23=v, code16=GROUPS23_TO_16[k], label16=GROUPS[GROUPS23_TO_16[k]],
                           cps_a_mjind_1992_2002=k, cps_wemind_1992_2002=GROUPS23_TO_WEMIND.get(k))
                      for k, v in GROUPS23.items()])
    g["cps_wemind_1992_2002"] = g.cps_wemind_1992_2002.astype("Int64")
    g.to_csv(OUT.parent / "industry_groups_23_to_16.csv", index=False)


if __name__ == "__main__":
    main()
