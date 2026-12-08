"""Standard-error check: the main regressions (specs A, B, C, E) with standard errors clustered by
  person          (as in the report),
  industry        (origin BEA industry, about 70 clusters),
  industry-year   (origin BEA industry x start year),
  two-way         person and industry (Cameron-Gelbach-Miller: V_person + V_industry - V_person&industry),
on all windows (every year t to t+2 before 1997, overlapping) and on even-year windows only (non-overlapping, the same
window grid in every era).

Usage: python3 -I tech_risk/scripts/clustering.py [PANEL_CSV]   -> tech_risk/output/se_clustering.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extensions as ex  # noqa: E402
import tech_risk as tr  # noqa: E402

OUTCOMES = {"loss20": 100, "gain20": 100, "loss30": 100, "gain30": 100, "drop_half": 100, "sq": 1, "g_ann": 1}
SPECS = ["A", "B", "C", "E"]


def meat(Xe, cl):
    codes = pd.factorize(cl)[0]
    S = np.zeros((codes.max() + 1, Xe.shape[1]))
    np.add.at(S, codes, Xe)
    G = codes.max() + 1
    return S.T @ S, G


def fit_all(y, x, D, spec):
    """Coefficient on x and its SE under each clustering."""
    if spec == "E":
        hist = np.column_stack([D["r_m2"].to_numpy(float), D["r_m2"].to_numpy(float) ** 2, D["d1"].to_numpy(float)])
        X = np.column_stack([np.ones(len(D)), x, hist, ex.controls(D)])
    else:
        X = np.column_stack([np.ones(len(D)), x, ex.controls(D, {"A": None, "B": "group", "C": "bea"}[spec])])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, Dk = y[ok], X[ok], D[ok]
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    Xe = X * e[:, None]
    n, k = X.shape
    pid = Dk["person_id"].to_numpy()
    ind = np.asarray(tr.ind_key(Dk), dtype=str)
    iy = np.char.add(ind, Dk["t"].astype(str).to_numpy())
    pi = np.char.add(ind, pid.astype(str))
    out = dict(coef=b[1], n_obs=n)
    Vs = {}
    for name, cl in [("person", pid), ("industry", ind), ("industry_year", iy), ("person_industry", pi)]:
        M, G = meat(Xe, cl)
        Vs[name] = XtX_inv @ M @ XtX_inv * G / (G - 1) * (n - 1) / (n - k)
        out[f"n_{name}"] = G
    Vs["twoway"] = Vs["person"] + Vs["industry"] - Vs["person_industry"]
    for name in ["person", "industry", "industry_year", "twoway"]:
        v = Vs[name][1, 1]
        out[f"se_{name}"] = np.sqrt(v) if v > 0 else np.sqrt(Vs["industry"][1, 1])
    return out


def main():
    W, Gx, H = ex.prepare()
    rows = []
    for sname, keep in [("all windows", lambda D: np.ones(len(D), bool)),
                        ("even windows only", lambda D: (D["t"] % 2 == 0).to_numpy())]:
        for oc, sc in OUTCOMES.items():
            D0 = Gx if oc == "drop_half" else H
            D = D0[keep(D0)].reset_index(drop=True)
            y = D[oc].to_numpy(float) * sc
            for m in ["rd", "ict", "rdgo", "swgo"]:
                rk, z = ex.XVARS[m]
                for spec in SPECS:
                    x = D[z if spec == "C" else rk].to_numpy(float)
                    rows.append(dict(sample=sname, outcome=oc, measure=m, spec=spec, **fit_all(y, x, D, spec),
                                     mean_y=np.nanmean(y)))
            print(f"  {sname} {oc}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, "se_clustering.csv"), index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
