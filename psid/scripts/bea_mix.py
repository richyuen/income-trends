"""Mixed BEA pseudo-industries for PSID industry codes that span several BEA industries.

A PSID code that the crosswalk (crosswalks/industry_to_bea.csv) splits over several BEA industries, e.g. 1970 code
717 "insurance" = insurance carriers (524A) + agencies and brokers (5243), or a PSID 2-digit code, gets its own
pseudo-industry code, e.g. "M70-717". Its value of any BEA-level measure in a year is the crosswalk-weighted mean of
its BEA industries' values (missing if any of them is missing). Codes: M70 = 1970 Census, M00 = 2000 Census,
M12 = 2012 Census, M2D = PSID 2-digit. The list with weights is written to crosswalks/bea_mix.csv by
tech_by_group.py.

Use add_mix() on any table keyed by bea_code and year before matching it to workers, so every worker with a split
code gets the same weighted mean in every year and keeps one industry code while their Census code is unchanged.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
XW = ROOT / "psid" / "crosswalks" / "industry_to_bea.csv"
PREFIX = {"census1970": "M70", "census2000": "M00", "census2012": "M12", "psid_2d": "M2D"}


def mix_code(vintage, code):
    return f"{PREFIX[vintage]}-{int(code)}"


def mix_table(xw=None):
    """One row per (mix_code, bea_code) with the crosswalk weight (summing to 1 within a mix code)."""
    xw = pd.read_csv(XW) if xw is None else xw
    n = xw.groupby(["vintage", "code"]).bea_code.transform("size")
    m = xw[n > 1].copy()
    assert not m.bea_code.isin(["GOV", "HH"]).any(), "a split code includes government/households"
    m["mix_code"] = [mix_code(v, c) for v, c in zip(m.vintage, m.code)]
    m["weight"] = m.weight / m.groupby("mix_code").weight.transform("sum")
    names = xw.drop_duplicates("bea_code").set_index("bea_code").bea_title
    m["member_title"] = m.bea_code.map(names)
    m = m.sort_values(["mix_code", "weight", "bea_code"], ascending=[True, False, True])
    titles = m.groupby("mix_code").apply(
        lambda d: "Mix: " + " / ".join(f"{b} {w:.0%}" for b, w in zip(d.bea_code, d.weight)), include_groups=False)
    m["mix_title"] = m.mix_code.map(titles)
    return m[["mix_code", "mix_title", "vintage", "code", "bea_code", "member_title", "weight"]].reset_index(drop=True)


def add_mix(df, cols, mix=None, key="bea_code", year="year"):
    """Append mixed pseudo-industry rows to df (keyed by key and year) for the numeric columns cols. Each mixed
    value is the weighted mean of its members' values, missing if any member's value is missing."""
    mix = mix_table() if mix is None else mix
    x = mix[["mix_code", "mix_title", "bea_code", "weight"]].merge(
        df[[key, year] + list(cols)].rename(columns={key: "bea_code"}), on="bea_code")
    full = mix.groupby("mix_code").size()
    g = x.groupby(["mix_code", year], sort=True)
    add = pd.DataFrame(index=g.size().index)
    for c in cols:
        v = x[c].astype(float)
        ok = g[c].count().eq(add.index.get_level_values(0).map(full).to_numpy())   # every member present
        add[c] = (v * x["weight"]).groupby([x["mix_code"], x[year]]).sum().where(ok)
    add = add.reset_index().rename(columns={"mix_code": key})
    if "bea_title" in df.columns:
        add["bea_title"] = add[key].map(mix.drop_duplicates("mix_code").set_index("mix_code").mix_title)
    return pd.concat([df[~df[key].astype(str).str.match(r"M(70|00|12|2D)-")], add], ignore_index=True)


def add_mix_series(s, mix=None):
    """add_mix for a Series or DataFrame indexed by (bea_code, year)."""
    names = list(s.index.names)
    frame = s.to_frame() if isinstance(s, pd.Series) else s
    cols = list(frame.columns)
    out = add_mix(frame.reset_index().rename(columns={names[0]: "bea_code", names[1]: "year"}), cols, mix)
    out = out.set_index(["bea_code", "year"])[cols]
    out.index.names = names
    return out[cols[0]] if isinstance(s, pd.Series) else out
