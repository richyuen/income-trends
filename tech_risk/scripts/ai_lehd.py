"""Industry-level cross-check of the AI report's large-loss result in Census LEHD public data (Quarterly Workforce
Indicators, QWI), follow-up to the PSID / CPS / SIPP comparison (2026-12-09).

The PSID finds more large earnings losses among men whose industry raised software/sales over the two years before
the window. If that reflects displacement, men in those industries should separate more often, lose more jobs to
contracting employers, or be re-hired at lower pay in the years after the rise. QWI is built from state
unemployment-insurance wage records (administrative, near-complete private wage and salary jobs), so it has no survey
non-response and no recall error. It cannot follow a person across employers, so it tests the industry-side footprint
of displacement, not the earnings loss itself.

Data: QWI latest release, state files qwi_<st>_sa_f_gs_n4_op_u.csv.gz (50 states + DC; sex by age; statewide;
4-digit NAICS 2022; private ownership), all ages (A00), men (sex 1) and women (sex 2). Download and filter with
tech_risk/scripts/get_qwi.sh <state> <outdir> (keeps 17 columns; about 10 minutes for all 51); this script reads the
filtered csv files from QWI_DIR.
Indicators (quarterly, summed to state x BEA industry x year, quarters where numerator and denominator exist):
  sep   separations of workers employed at the start of the quarter / beginning-of-quarter employment (SepBeg/Emp)
  fjl   firm job loss (employment falls at shrinking employers) / employment (FrmJbLs/Emp)
  hir   new hires / employment (HirN/Emp)
  earn  log average monthly earnings of stable (full-quarter) workers (EarnS, weighted by EmpS)
  hgap  log earnings of new stable hires minus log earnings of stable workers (EarnHirNS vs EarnS)
4-digit NAICS -> BEA industry by hand (map below; 541 other than 5411 and 5415 -> 5412; 325 -> 3250).
Exposure: software/sales rise over t-2 to t in the BEA industry (as in the worker tests); outcomes averaged over
years t+1 and t+2 (the earnings window), and over t-3 and t-2 as a placebo (before the rise).
Regression: rise and fall slopes (t >= 1990), state x industry and state x year fixed effects, weighted by
employment, SEs clustered by BEA industry, wild bootstrap by industry (Rademacher, 9,999 draws) for the rise slope.

Usage: QWI_DIR=/tmp/lehd/f python3 -I tech_risk/scripts/ai_lehd.py -> tech_risk/output/ai_est_lehd.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import intensity_changes as ic  # noqa: E402

QWI_DIR = os.environ.get("QWI_DIR", "/tmp/lehd/f")
put = A.put

N4 = {"5411": "5411", "5415": "5415", "2211": "2211", "2212": "2212", "2213": "2213", "5221": "5221",
      "5222": "5229", "5223": "5223", "5241": "524A", "5242": "5243", "3391": "3380", "3399": "3390",
      "3361": "336M", "3362": "336M", "3363": "336M"}
N3 = {"211": "2110", "212": "2120", "213": "2130", "311": "3110", "312": "3120", "313": "313T", "314": "313T",
      "315": "315A", "316": "315A", "321": "3210", "322": "3220", "323": "3230", "324": "3240", "325": "3250",
      "326": "3260", "327": "3270", "331": "3310", "332": "3320", "333": "3330", "334": "3340", "335": "3350",
      "336": "336O", "337": "3370", "423": "4210", "424": "4220", "441": "4410", "445": "4450", "455": "4520",
      "444": "442R", "449": "442R", "456": "442R", "457": "442R", "458": "442R", "459": "442R",
      "481": "4810", "482": "4820", "483": "4830", "484": "4840", "485": "4850", "486": "4860", "487": "487S",
      "488": "487S", "492": "487S", "493": "4930", "512": "5120", "513": "5110", "516": "5130", "517": "5130",
      "518": "5140", "519": "5140", "521": "5210", "523": "5230", "525": "5250", "531": "5310", "532": "5320",
      "533": "5320", "541": "5412", "551": "5500", "561": "5610", "562": "5620", "611": "6100", "621": "6210",
      "622": "622H", "623": "6230", "624": "6240", "711": "711A", "712": "711A", "713": "7130", "721": "7210",
      "722": "7220", "811": "8100", "812": "8100", "813": "8100"}
# software-heavy industries that carry most of the rise variation in the worker tests
TOP = ["5110", "5140", "5415", "3340"]


def bea_of(n4):
    if n4 in N4:
        return N4[n4]
    if n4[:2] == "11":
        return "110C" if n4[:3] in ("111", "112") else "113F"
    if n4[:2] == "23":
        return "2300"
    return N3.get(n4[:3])


def load():
    fs = sorted(glob.glob(os.path.join(QWI_DIR, "*.csv")))
    assert len(fs) == 51, f"expected 51 state files in {QWI_DIR}, found {len(fs)}"
    Q = pd.concat([pd.read_csv(f, dtype={"geography": str, "industry": str}) for f in fs], ignore_index=True)
    Q = Q[Q["sex"].isin([1, 2]) & (Q["industry"].str.len() == 4)].copy()
    Q["bea"] = Q["industry"].map(bea_of)
    Q = Q[Q["bea"].notna()].copy()
    Q["EarnS_w"] = Q["EarnS"] * Q["EmpS"]
    Q["EarnH_w"] = Q["EarnHirNS"] * Q["HirNS"]
    K = ["geography", "bea", "sex", "year"]
    out = []
    for num, den, nm in [("SepBeg", "Emp", "sep"), ("FrmJbLs", "Emp", "fjl"), ("HirN", "Emp", "hir"),
                         ("EarnS_w", "EmpS", "earn"), ("EarnH_w", "HirNS", "hearn")]:
        q = Q[Q[num].notna() & Q[den].notna() & (Q[den] > 0)]
        g = q.groupby(K)[[num, den]].sum()
        g = g[g[den] > 0]
        out.append((g[num] / g[den]).rename(nm))
        if nm == "sep":
            out.append(g[den].rename("emp"))
            out.append(q.groupby(K)["quarter"].nunique().rename("nq"))
    Y = pd.concat(out, axis=1).reset_index()
    Y = Y[Y["nq"] == 4].copy()                       # full years only
    for c in ["sep", "fjl", "hir"]:
        Y[c] *= 100
    Y["hgap"] = np.log(Y["hearn"]) * 100 - np.log(Y["earn"]) * 100
    Y["earn"] = np.log(Y["earn"]) * 100
    Y["emp"] /= 4
    return Y


def window(Y, sex, lo, hi):
    """Outcomes averaged over years t+lo..t+hi, exposure = software/sales change t-2..t."""
    Ys = Y[Y["sex"] == sex].set_index(["geography", "bea", "year"])
    oc = ["sep", "fjl", "hir", "earn", "hgap"]
    parts = []
    for k in range(lo, hi + 1):
        p = Ys[oc].copy()
        p.index = p.index.set_levels(p.index.levels[2] - k, level=2)
        parts.append(p)
    W = sum(parts) / len(parts)                       # NaN unless every year present
    W = W.join(Ys[["emp"]], how="inner").reset_index()
    Sx, _ = ic.series()
    s = Sx["sw"]
    W["dx"] = [s.get((b, t)) - s.get((b, t - 2)) if (b, t) in s.index and (b, t - 2) in s.index else np.nan
               for b, t in zip(W["bea"], W["year"])]
    W = W[W["dx"].notna() & (W["year"] >= 1990)].copy()
    return W


def demean(M, groups, w, tol=1e-10, it=500):
    """Weighted alternating projections: remove group means for each fixed-effect set."""
    M = M.copy()
    for _ in range(it):
        old = M.copy()
        for g in groups:
            sw = np.bincount(g, weights=w)
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(g, weights=w * M[:, j]) / sw)[g]
        if np.max(np.abs(M - old)) < tol:
            break
    return M


def fit(W, y, xs, rng=None, nboot=0):
    W = W[np.isfinite(W[y])].reset_index(drop=True)
    w = W["emp"].to_numpy(float)
    g1 = pd.factorize(W["geography"] + "_" + W["bea"])[0]
    g2 = pd.factorize(W["geography"] + "_" + W["year"].astype(str))[0]
    X = np.column_stack(xs(W))
    M = demean(np.column_stack([W[y].to_numpy(float), X]), [g1, g2], w)
    yt, Xt = M[:, 0], M[:, 1:]
    sw = np.sqrt(w)
    Xw, yw = Xt * sw[:, None], yt * sw
    XtX_i = np.linalg.inv(Xw.T @ Xw)
    b = XtX_i @ Xw.T @ yw
    e = yw - Xw @ b
    cl = pd.factorize(W["bea"])[0]
    G = cl.max() + 1
    S = np.zeros((X.shape[1], X.shape[1]))
    sc = np.zeros((G, X.shape[1]))
    np.add.at(sc, cl, Xw * e[:, None])
    S = sc.T @ sc
    n, k = len(yt), X.shape[1]
    c = G / (G - 1) * (n - 1) / (n - k)
    V = c * XtX_i @ S @ XtX_i
    p = np.nan
    if nboot:
        # wild cluster bootstrap, null b0 = 0 imposed, Rademacher by industry
        Xr = Xw[:, 1:]
        br = np.linalg.lstsq(Xr, yw, rcond=None)[0]
        er = yw - Xr @ br
        t0 = b[0] / np.sqrt(V[0, 0])
        cnt = 0
        for _ in range(nboot):
            v = rng.choice([-1.0, 1.0], G)[cl]
            ys = Xr @ br + er * v
            bs = XtX_i @ Xw.T @ ys
            es = ys - Xw @ bs
            scs = np.zeros((G, k))
            np.add.at(scs, cl, Xw * es[:, None])
            Vs = c * XtX_i @ (scs.T @ scs) @ XtX_i
            cnt += abs(bs[0] / np.sqrt(Vs[0, 0])) >= abs(t0)
        p = (cnt + 1) / (nboot + 1)
    mean = float(np.average(W[y], weights=w))
    return b, V, p, n, G, mean


def rise_fall(W):
    x = W["dx"].to_numpy(float)
    return [np.maximum(x, 0), np.minimum(x, 0)]


def big_fall(W):
    x = W["dx"].to_numpy(float)
    return [(x >= A.BIG).astype(float), np.minimum(x, 0)]


def main():
    Y = load()
    rng = np.random.default_rng(20261209)
    put("lehd.states", Y["geography"].nunique())
    put("lehd.inds", Y["bea"].nunique())
    put("lehd.y0", int(Y["year"].min()))
    put("lehd.y1", int(Y["year"].max()))
    for sex, sx in [(1, "men"), (2, "women")]:
        for lo, hi, wn in [(1, 2, "post"), (-3, -2, "pre")]:
            W = window(Y, sex, lo, hi)
            if sex == 1 and wn == "post":
                put("lehd.cells", len(W))
                put("lehd.t0", int(W["year"].min()))
                put("lehd.t1", int(W["year"].max()))
                put("lehd.bigshare", float(np.average(W["dx"] >= A.BIG, weights=W["emp"]) * 100))
            for oc in ["sep", "fjl", "hir", "earn", "hgap"]:
                key = f"lehd.{sx}.{wn}.{oc}"
                nb = 9999 if (sex == 1 and wn == "post" and oc in ("sep", "fjl")) else 0
                b, V, p, n, G, m = fit(W, oc, rise_fall, rng, nb)
                put(key, b[0], np.sqrt(V[0, 0]), p, n, m)
                rel = b[0] / m * 100
                b, V, p, n, G, m = fit(W, oc, big_fall)
                put(key + ".big", b[0], np.sqrt(V[0, 0]), np.nan, n, m)
                put(key + ".rel", rel if oc in ("sep", "fjl", "hir") else np.nan)
                if sex == 1 and wn == "post" and oc in ("sep", "fjl"):
                    Wn = W[~W["bea"].isin(TOP)]
                    b2, V2, _, n2, _, m2 = fit(Wn, oc, rise_fall)
                    put(key + ".notop", b2[0], np.sqrt(V2[0, 0]), np.nan, n2, m2)
                    Wl = W[W["year"] <= 2005]
                    b2, V2, _, n2, _, m2 = fit(Wl, oc, rise_fall)
                    put(key + ".to2005", b2[0], np.sqrt(V2[0, 0]), np.nan, n2, m2)
                    b2, V2, _, n2, _, m2 = fit(W[W["year"] > 2005], oc, rise_fall)
                    put(key + ".from2006", b2[0], np.sqrt(V2[0, 0]), np.nan, n2, m2)
                print(f"{key:28s} big {b[0]:7.3f} ({np.sqrt(V[0, 0]):.3f}) mean {m:7.2f} n {n} G {G}", flush=True)
    A.flush("lehd")


if __name__ == "__main__":
    main()
