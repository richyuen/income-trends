"""Shift-share: how much of the change in men's earnings risk since 1967-85 comes from employment moving across
industries (between), and how much from risk changing inside industries (within)?

Risk R in a period = sum over industries of s_i (share of the period's two-year windows whose origin industry is i)
times r_i (the outcome's mean in i). Between base period 0 and period 1:
    dR = sum s0 dr  (within)  +  sum ds r0  (between)  +  sum ds dr  (interaction).
Also the symmetric split with average shares and risks, dR = sum sbar dr + sum rbar ds (within_sym, between_sym),
which shares the interaction between the two (added 2026-12-10 after the ChatGPT review).
Two levels:
  industry  every origin industry (BEA industry; government and private households by PSID code); industries seen in
            only one of the two periods are pooled into one "other" cell, so they count as between.
  thirds    fixed R&D/sales groups (thirds_sw: the same with software/sales, added 2026-12-10): each BEA industry is placed once, by its average within-year R&D/sales rank over
            1967-2022 (men-weighted), into a fixed low/middle/high third; government and households are a fourth group.
            Unlike the report's yearly thirds, these can grow or shrink, so "between" here is the effect of men moving
            out of (or into) R&D-heavy industries.
Also an annual counterfactual: risk each year with industry shares held at their 1967-85 average.
SEs: 200-draw two-way (person x industry) Poisson bootstrap, as elsewhere in the report.

Usage: python3 -I tech_risk/scripts/shiftshare.py  -> tech_risk/output/shiftshare*.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extensions as ex  # noqa: E402
import tech_risk as tr  # noqa: E402

BASE = (1967, 1985)
LATER = {"1986-1999": (1986, 1999), "2000-2022": (2000, 2022)}
OUTCOMES = {"loss30": 100, "sq": 1, "drop_half": 100}
N = tr.N_BOOT
rng = np.random.default_rng(20261204)


LEVEL = {"rdgo": "rd_go_m2", "swgo": "sw_go_m2"}
THIRDS = {"thirds": "rdgo", "thirds_sw": "swgo"}   # level label -> measure (thirds_sw added 2026-12-10)


def fixed_thirds(D, m="rdgo"):
    """BEA industry -> fixed third of measure m, from its men-weighted average within-year rank over all years."""
    rk = f"rank_{m}_m2"
    P = D[D["bea_code_m2"].notna() & D[rk].notna()]
    a = P.groupby("bea_code_m2").agg(rank=(rk, "mean"), n=(rk, "size"),
                                     level=(LEVEL[m], "mean")).sort_values("rank")
    c = (a["n"].cumsum() - a["n"] / 2) / a["n"].sum()
    a["third"] = pd.cut(c, [-0.01, 1 / 3, 2 / 3, 1.01], labels=tr.BINS).astype(str)
    return a


def components(y, cell, per, w):
    """Shift-share pieces between period 0 and 1 for outcome y; cells present in only one period pooled."""
    out = {}
    df = pd.DataFrame(dict(y=y, c=cell, p=per, w=w))
    df = df[df["w"] > 0]
    both = set(df.loc[df.p == 0, "c"]) & set(df.loc[df.p == 1, "c"])
    df["c"] = df["c"].where(df["c"].isin(both), "_other")
    df["wy"] = df["w"] * df["y"]
    g = df.groupby(["p", "c"])[["w", "wy"]].sum()
    s = (g["w"] / g["w"].groupby(level=0).transform("sum")).unstack(0).fillna(0)
    r = (g["wy"] / g["w"]).unstack(0)
    r = r.fillna(r.mean())                      # a cell empty in one period (only "_other" can be) keeps a value
    R0, R1 = (s[0] * r[0]).sum(), (s[1] * r[1]).sum()
    ds, dr = s[1] - s[0], r[1] - r[0]
    out.update(R0=R0, R1=R1, dR=R1 - R0, within=(s[0] * dr).sum(), between=(ds * r[0]).sum(),
               interaction=(ds * dr).sum(),
               # symmetric split (average shares and risks of the two periods; no interaction term)
               within_sym=((s[0] + s[1]) / 2 * dr).sum(), between_sym=(ds * (r[0] + r[1]) / 2).sum())
    return out, s, r


def run(D, y, cell, label, outcome):
    rows, shares = [], []
    for pk, (a, b) in LATER.items():
        m = D["t"].between(*BASE) | D["t"].between(a, b)
        Dp = D[m].reset_index(drop=True)
        yy, cc = y[m.to_numpy()], cell[m.to_numpy()]
        pp = Dp["t"].between(a, b).astype(int).to_numpy()
        est, s, r = components(yy, cc, pp, np.ones(len(Dp)))
        pid, pu = pd.factorize(Dp["person_id"])
        iid, iu = pd.factorize(tr.ind_key(Dp))
        dr = []
        for _ in range(N):
            w = rng.poisson(1.0, len(pu))[pid] * rng.poisson(1.0, len(iu))[iid]
            dr.append(components(yy, cc, pp, w.astype(float))[0])
        se = pd.DataFrame(dr).std(ddof=1)
        rows.append(dict(level=label, outcome=outcome, period=pk, n_cells=len(s), **est,
                         **{f"{k}_se": se[k] for k in est}))
        if label in THIRDS:
            for c in s.index:
                shares.append(dict(measure=THIRDS[label], outcome=outcome, period=pk, group=c, share0=s.loc[c, 0], share1=s.loc[c, 1],
                                   r0=r.loc[c, 0], r1=r.loc[c, 1]))
    return rows, shares


def counterfactual(D, y, cell, outcome):
    """Each year: actual mean and the mean with industry shares fixed at 1967-85 (cells missing that year dropped,
    base shares renormalized)."""
    df = pd.DataFrame(dict(y=y, c=cell, t=D["t"].to_numpy()))
    b = df[df["t"].between(*BASE)]["c"].value_counts(normalize=True)
    rows = []
    for t, d in df.groupby("t"):
        r = d.groupby("c")["y"].mean()
        k = r.index.intersection(b.index)
        rows.append(dict(outcome=outcome, t=t, actual=d["y"].mean(), fixed_shares=(b[k] * r[k]).sum() / b[k].sum(),
                         cover=b[k].sum()))
    return rows


def main():
    _, Gx, H = ex.prepare()
    TH = {lab: fixed_thirds(H, m) for lab, m in THIRDS.items()}
    rows, shares, cf = [], [], []
    for oc, sc in OUTCOMES.items():
        D = (Gx if oc == "drop_half" else H).reset_index(drop=True)
        y = D[oc].to_numpy(float) * sc
        ind = tr.ind_key(D)
        cells = [("industry", ind)] + [(lab, D["bea_code_m2"].map(th["third"]).fillna("gov").to_numpy())
                                       for lab, th in TH.items()]
        for label, cell in cells:
            r, s = run(D, y, cell, label, oc)
            rows += r
            shares += s
        cf += counterfactual(D, y, ind, oc)
        print(f"  {oc}", flush=True)
    # share of windows in each fixed third by year (employment composition)
    comp = []
    for lab, th in TH.items():
        c = H["bea_code_m2"].map(th["third"]).fillna("gov").groupby(H["t"]).value_counts(normalize=True).unstack()
        comp.append(c.reset_index().assign(measure=THIRDS[lab]))
    comp = pd.concat(comp, ignore_index=True)
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, "shiftshare.csv"), index=False, float_format="%.6g")
    pd.DataFrame(shares).to_csv(os.path.join(tr.OUT, "shiftshare_thirds.csv"), index=False, float_format="%.6g")
    pd.DataFrame(cf).to_csv(os.path.join(tr.OUT, "shiftshare_counterfactual.csv"), index=False, float_format="%.6g")
    comp.to_csv(os.path.join(tr.OUT, "shiftshare_composition.csv"), index=False, float_format="%.6g")
    pd.concat([th.reset_index().assign(measure=THIRDS[lab]) for lab, th in TH.items()]).to_csv(
        os.path.join(tr.OUT, "shiftshare_fixed_thirds.csv"), index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
