"""PSID, SIPP and matched March CPS on common support (outside review of 2026-12-09, item 3.1).

Do the surveys disagree because they measure earnings differently, or because different industries, years and
workers supply the variation? Each comparison is estimated under four designs:
  native   each survey's own windows from 1990 (the reconciliation designs: PSID rebuilt two-year design rc.seq.s0
           and one-year design rc.alone.s5b; SIPP main two-year and one-year designs; matched CPS main)
  years    only window start years present in every survey of the comparison
  cells    only origin industry x start year cells present in every survey (so the exposure, an industry-year
           value, has exactly the same support)
  comp     cells, with each survey reweighted to the pooled age-band x education mix of the common cells
Two comparisons: two-year changes (PSID vs SIPP; the March CPS has none) and one-year changes (PSID vs CPS vs SIPP).
Same regression everywhere: large loss (30+ log points) x 100 on the rise and fall of software/sales over t-2..t
(slope) or on a large-rise dummy plus the fall (big), with industry, year, age-band and education dummies (and SIPP
panel dummies); weighted least squares, SEs clustered by origin industry. No worker controls (the CPS and SIPP lack
the PSID's occupation codes on the same footing).

Usage: python3 -I tech_risk/scripts/ai_common.py  -> tech_risk/output/ai_est_common.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import ai_cps as CP  # noqa: E402
import ai_reconcile as RC  # noqa: E402
import ai_review as RV  # noqa: E402
import ai_sipp as SP  # noqa: E402
import intensity_changes as ic  # noqa: E402

put = A.put
EDU = {"lt_hs": 1, "hs": 2, "some_col": 3, "col": 4}


def norm(D, src, y, x, extra=None):
    e = D["educ4_m2"]
    e = e.map(lambda v: EDU.get(v, v) if isinstance(v, str) else v).astype(float)
    out = pd.DataFrame({"src": src, "bea": D["bea_code_m2"].astype(str).to_numpy(), "t": D["t"].astype(int).to_numpy(),
                        "age_band": D["age_band"].astype(int).to_numpy(), "educ": e.to_numpy(),
                        "y": np.asarray(y, float), "x": np.asarray(x, float)})
    out["panel"] = extra if extra is not None else 0
    return out[out["t"] >= 1990].dropna(subset=["y", "x", "educ"]).reset_index(drop=True)


def wls(D, cols, w):
    """y on cols + industry, year, age-band, education (+ panel) dummies, weights w, clustered by industry."""
    dums = [pd.get_dummies(D[c].astype(str), drop_first=True, dtype=float).to_numpy() for c in ("bea", "t", "age_band", "educ", "panel")]
    X = np.column_stack([np.column_stack(cols), np.ones(len(D))] + [d for d in dums if d.shape[1]])
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], D["y"].to_numpy(float) * sw
    XtXi = np.linalg.pinv(Xw.T @ Xw)
    b = XtXi @ Xw.T @ yw
    e = yw - Xw @ b
    g = pd.factorize(D["bea"])[0]
    G = g.max() + 1
    sc = np.zeros((G, X.shape[1]))
    np.add.at(sc, g, Xw * e[:, None])
    n, k = len(D), X.shape[1]
    V = XtXi @ (sc.T @ sc) @ XtXi * G / (G - 1) * (n - 1) / (n - k)
    return b, V


def estimate(key, D, w):
    x = D["x"].to_numpy(float)
    b, V = wls(D, [np.maximum(x, 0), np.minimum(x, 0)], w)
    put(f"{key}.slope", b[0], np.sqrt(V[0, 0]), n=len(D), mean=float(np.average(D["y"], weights=w)))
    big = (x >= A.BIG).astype(float)
    b2, V2 = wls(D, [big, np.minimum(x, 0)], w)
    put(f"{key}.big", b2[0], np.sqrt(V2[0, 0]), n=int(big.sum()))
    put(f"{key}.n_cells", D.groupby(["bea", "t"]).ngroups, k=0)
    put(f"{key}.n_ind", D["bea"].nunique(), k=0)
    return b[0], np.sqrt(V[0, 0]), b2[0], np.sqrt(V2[0, 0])


def compare(tag, surveys):
    """surveys: dict name -> normalised frame."""
    res = {}
    yrs = set.intersection(*[set(D["t"]) for D in surveys.values()])
    cells = set.intersection(*[set(zip(D["bea"], D["t"])) for D in surveys.values()])
    put(f"cm.{tag}.n_years", len(yrs), k=0)
    put(f"cm.{tag}.n_common_cells", len(cells), k=0)
    put(f"cm.{tag}.years", min(yrs) * 10000 + max(yrs), k=0)
    sub = {}
    for nm, D in surveys.items():
        inc = pd.Series(list(zip(D["bea"], D["t"]))).isin(cells).to_numpy()
        sub[nm] = D[inc].reset_index(drop=True)
    pooled = pd.concat(sub.values())
    target = pooled.groupby(["age_band", "educ"]).size() / len(pooled)
    for nm, D in surveys.items():
        designs = {"native": (D, np.ones(len(D))),
                   "years": (D[D["t"].isin(yrs)].reset_index(drop=True), None),
                   "cells": (sub[nm], None)}
        own = sub[nm].groupby(["age_band", "educ"]).size() / len(sub[nm])
        ratio = (target / own).reindex(pd.MultiIndex.from_arrays([sub[nm]["age_band"], sub[nm]["educ"]])).to_numpy(float)
        designs["comp"] = (sub[nm], np.nan_to_num(ratio, nan=0.0))
        for dn, (Dd, w) in designs.items():
            w = np.ones(len(Dd)) if w is None else w
            res[(nm, dn)] = estimate(f"cm.{tag}.{nm}.{dn}", Dd, w)
        put(f"cm.{tag}.{nm}.share_big_cells", float((sub[nm]["x"] >= A.BIG).mean() * 100), k=1)
    # PSID minus each other survey, by design
    for nm in surveys:
        if nm == "psid":
            continue
        for dn in ("native", "years", "cells", "comp"):
            a, b = res[("psid", dn)], res[(nm, dn)]
            put(f"cm.{tag}.diff_{nm}.{dn}.slope", a[0] - b[0], np.hypot(a[1], b[1]))
            put(f"cm.{tag}.diff_{nm}.{dn}.big", a[2] - b[2], np.hypot(a[3], b[3]))


def main():
    os.makedirs(A.DL, exist_ok=True)
    # PSID
    W = RC.load_psid()
    two = RC.windows(W, 2, "m2", True)
    one = RC.windows(W, 1, "m2", True)
    one = one[(one["t"].between(1990, 1995) & (one["src_e"] == "main")) | ((one["t"] >= 2000) & (one["src_e"] == "odd"))]
    psid2 = norm(two, "psid", two["loss30"], two["dx"])
    psid1 = norm(one, "psid", one["loss30"], one["dx"])
    # SIPP
    P = SP.load()
    men = P[P["sex"] == 1]
    s2, s1 = SP.windows(men, 2, 1), SP.windows(men, 1, 1)
    sipp2 = norm(s2, "sipp", s2["loss30"], s2["dx"], s2["panel"].to_numpy())
    sipp1 = norm(s1, "sipp", s1["loss30"], s1["dx"], s1["panel"].to_numpy())
    # CPS (main design: private wage and salary, no imputed earnings)
    C, _ = CP.build()
    C = CP.resid(C[C["ok"]].reset_index(drop=True))
    C["g"] = C["r1"] - C["r0"]
    S, _ = ic.series()
    C["t"] = C["income_year"].astype(int)
    C["dx_sw"] = pd.Series(list(zip(C["bea"], C["t"]))).map(S["sw"]).to_numpy() - \
        pd.Series(list(zip(C["bea"], C["t"] - 2))).map(S["sw"]).to_numpy()
    C = C[(C["ljcw"] == 1) & ~C["imputed"] & C["dx_sw"].notna() & C["bea"].notna() & ~C["bea"].isin(["GOV", "HH"])]
    C = C.assign(bea_code_m2=C["bea"], educ4_m2=C["educ4"], age_band=(C["age"] // 5 * 5).astype(int)).reset_index(drop=True)
    cps1 = norm(C, "cps", (C["g"] <= -0.3).astype(float) * 100, C["dx_sw"])
    for nm, D in [("psid2", psid2), ("sipp2", sipp2), ("psid1", psid1), ("sipp1", sipp1), ("cps1", cps1)]:
        put(f"cm.educ_levels.{nm}", D["educ"].nunique(), k=0)
    compare("two", {"psid": psid2, "sipp": sipp2})
    compare("one", {"psid": psid1, "cps": cps1, "sipp": sipp1})
    # SP.windows records its own sipp.* diagnostics in the shared list; keep only this block's rows
    A.EST[:] = [r for r in A.EST if str(r["key"]).startswith("cm.")]
    A.flush("common")
    RV.stamp("ai_common.py")


if __name__ == "__main__":
    main()
