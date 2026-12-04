"""Tercile tables by the CHANGE in technology intensity, the counterpart of the report's level terciles.

Change = origin industry's intensity at t+2 minus at t-2 (percentage points of sales), the same four-year change as
intensity_changes.py, for R&D/sales (rdgo) and software/sales (sw). Each year, industries are ranked by the change
(worker-weighted mid-point rank among private-sector men, ties share a rank) and cut into thirds: falling, flat and
rising. Two versions:
  raw          thirds over all private industries;
  within level thirds formed separately inside each third of the intensity LEVEL at t-2, so the three change thirds
               have the same mix of high-, middle- and low-intensity industries (a rising third that is not just
               the R&D-heavy industries).
  within industry  each industry's own windows (all years) ranked by its change and cut into thirds: an industry's
               rising years vs its flat and falling years, the tercile counterpart of spec C (no year dummies, so
               common shocks are not removed).
Statistics as in the level terciles: large-loss / gain shares, halving (incl. exits), mean residual growth, SD,
squared growth, and the two-year moment shock variances, with two-way (men x industries) bootstrap SEs.

Usage: python3 -I tech_risk/scripts/change_terciles.py -> tech_risk/output/ic_terciles.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extensions as ex  # noqa: E402
import intensity_changes as ic  # noqa: E402
import tech_risk as tr  # noqa: E402

LAB = {0: "falling", 1: "flat", 2: "rising"}


def ind_rank(D, val, by):
    """Worker-weighted within-group mid-point rank of an industry-year value; returns a rank per row of D."""
    g = D.groupby(by + ["bea_code_m2"]).agg(n=("person_id", "size"), x=(val, "first")).reset_index()
    t = g.groupby(by + ["x"])["n"].sum().rename("nt").reset_index().sort_values(by + ["x"])
    t["tot"] = t.groupby(by)["nt"].transform("sum")
    t["below"] = t.groupby(by)["nt"].cumsum() - t["nt"]
    t["rank"] = (t["below"] + t["nt"] / 2) / t["tot"]
    g = g.merge(t[by + ["x", "rank"]], on=by + ["x"])
    return g.set_index(by + ["bea_code_m2"])["rank"]


def stats(D, w=None):
    out = tr.growth_stats(D, w)
    ww = np.ones(len(D)) if w is None else w
    k = D["d1"].notna().to_numpy()
    out.update(tr.shock_stats(D[k], ww[k]))
    for k in ["gain30", "sq"]:
        out[k] = (ww * D[k].to_numpy(float)).sum() / ww.sum()
    out["chg"] = (ww * D["chg"].to_numpy(float)).sum() / ww.sum()
    out["level"] = (ww * D["lev"].to_numpy(float)).sum() / ww.sum()
    return out


def main():
    S, _ = ic.series()
    _, Gx, H = ex.prepare()
    H, Gx = ic.attach(H, S), ic.attach(Gx, S)
    rows = []
    for m in ["rdgo", "sw"]:
        for D in (H, Gx):
            D["chg"] = D[f"{m}_c4"]
            D["lev"] = pd.Series(list(zip(D["bea_code_m2"], D["t"] - 2)), index=D.index).map(S[m])
        Hm = H[H["chg"].notna() & H["lev"].notna()].copy()
        lr = ind_rank(Hm, "lev", ["t"])
        key = lambda D: pd.Series(list(zip(D["t"], D["bea_code_m2"])), index=D.index)
        for D in (Hm, Gx):
            D["levbin"] = np.minimum((key(D).map(lr) * 3).astype(float) // 1, 2)
        for basis, by in [("raw", ["t"]), ("within level", ["t", "levbin"]), ("within industry", None)]:
            G2 = Gx[Gx["chg"].notna() & Gx["levbin"].notna()].copy()
            if by is None:
                # each industry's own windows ranked by its change: its rising years vs its falling years
                Hm["cbin"] = np.minimum((Hm.groupby("bea_code_m2")["chg"].rank(pct=True, method="average") * 3
                                         - 1e-9) // 1, 2).clip(0)
                cb = Hm.groupby(["t", "bea_code_m2"])["cbin"].first()
                G2["cbin"] = key(G2).map(cb)
            else:
                cr = ind_rank(Hm, "chg", by)
                kk = (lambda D: pd.Series(list(zip(D["t"], D["bea_code_m2"])), index=D.index)) if basis == "raw" else \
                    (lambda D: pd.Series(list(zip(D["t"], D["levbin"], D["bea_code_m2"])), index=D.index))
                Hm["cbin"] = np.minimum((kk(Hm).map(cr) * 3) // 1, 2)
                G2["cbin"] = np.minimum((kk(G2).map(cr) * 3) // 1, 2)
            for pk, (a, b) in tr.PERIODS.items():
                for c in range(3):
                    D = Hm[Hm["t"].between(a, b) & (Hm["cbin"] == c)].reset_index(drop=True)
                    E = G2[G2["t"].between(a, b) & (G2["cbin"] == c)].reset_index(drop=True)
                    r = dict(measure=m, basis=basis, period=pk, bin=LAB[c], n_obs=len(D),
                             n_ind=D["bea_code_m2"].nunique(), **tr.boot(D, stats), **tr.boot(E, tr.drop_stats))
                    rows.append(r)
            print(f"  {m} {basis}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(tr.OUT, "ic_terciles.csv"), index=False, float_format="%.6g")
    show = out[out["period"] == "all"][["measure", "basis", "bin", "n_obs", "n_ind", "chg", "level", "loss30",
                                        "loss30_se", "gain30", "drop_half", "sd", "mean_resid", "s2_perm", "s2_trans"]]
    print(show.round(4).to_string())


if __name__ == "__main__":
    main()
