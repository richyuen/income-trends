"""Do the CPS and the SIPP show the software-rise effect for attached workers with consistently coded industry?
(follow-up to the SIPP test, 2026-12-09). Two restrictions, applied in each survey with the information it has
before the earnings window:
  age   men 35-60 at the start of the window
  att   attached, with stable industry coding before the window:
        PSID: the same BEA industry at the interviews before t-2, t-1 and t (rows t-4, t-2, t)
        SIPP: the same employer (main job id) in years t-1 and t, hence the same industry
        CPS : worked 50+ weeks in year t (the only pre-window attachment item; industry is known for one year only)
  both  age and att together
Same designs as the main tests (PSID: two-year change, industry before the window; SIPP: two-year change, industry in
t-1; CPS: one-year change, industry in t), large-loss slope per 1-pt rise and after a large rise.

Usage: python3 -I tech_risk/scripts/ai_stable.py  -> tech_risk/output/ai_est_stable.csv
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
import tech_risk as tr  # noqa: E402

put = A.put


def sl(key, D, extra_panel=False):
    D = D.reset_index(drop=True)
    x = D["dx"].to_numpy(float)
    ex = []
    if extra_panel:
        pan = pd.get_dummies(D["panel"], drop_first=True).to_numpy(float)
        ex = [pan[:, j] for j in range(pan.shape[1])]
    y = D["loss30"].to_numpy(float)
    b, V, n = A.reg(D, y, [np.maximum(x, 0), np.minimum(x, 0)] + ex)
    put(key, b[0], np.sqrt(V[0, 0]), n=n, mean=float(y.mean()))
    big = (x >= A.BIG).astype(float)
    b, V, _ = A.reg(D, y, [big, np.minimum(x, 0)] + ex)
    put(key + ".big", b[0], np.sqrt(V[0, 0]), n=int(big.sum()))


def three(prefix, D, age, att, panel=False):
    sl(f"{prefix}.all", D, panel)
    sl(f"{prefix}.age", D[age], panel)
    sl(f"{prefix}.att", D[att], panel)
    sl(f"{prefix}.both", D[age & att], panel)
    put(f"{prefix}.att_share", float(att.mean() * 100), k=1)


def psid():
    W = RC.load_psid()
    D = RC.windows(W, 2, "m2", True)
    m = W[W["src"] == "main"].set_index(["person_id", "year"])["bea_code"]
    b4 = pd.Series(list(zip(D["person_id"], D["t"] - 4)), index=D.index).map(m)
    att = (b4.astype(str) == D["bea_code_m2"].astype(str)) & (D["bea_code_0"].astype(str) == D["bea_code_m2"].astype(str)) & b4.notna()
    three("st.psid", D, D["age_0"] >= 35, att)


def sipp():
    P = SP.load()
    P = P.merge(pd.concat([pd.read_parquet(f, columns=["panel", "pid", "year", "main_jobid", "main_jobkey", "design"])
                           for f in sorted(__import__("glob").glob(os.path.join(SP.SIPPD, "sipp_py_*.parquet")))]),
                on=["panel", "pid", "year", "design"], how="left")
    P["job"] = np.where(P["design"] == "new", P["main_jobid"], P["main_jobkey"])
    men = P[P["sex"] == 1]
    D = SP.windows(men, 2, 1)
    j = men.set_index(["panel", "pid", "year"])["job"]
    jo = pd.Series(list(zip(D["panel"], D["pid"], D["t"] - 1)), index=D.index).map(j)
    j0 = pd.Series(list(zip(D["panel"], D["pid"], D["t"])), index=D.index).map(j)
    att = jo.notna() & (jo == j0) & (D["bea_0"].astype(str) == D["bea_o"].astype(str))
    three("st.sipp", D, D["age_0"] >= 35, att, panel=True)


def cps():
    C, floor = CP.build()
    C = C[C["ok"]].reset_index(drop=True)
    wk = []
    for t in sorted(C["asec_year_x"].unique()):
        fs = [os.path.join(CP.CPSD, f) for f in sorted(os.listdir(CP.CPSD))
              if f.startswith(f"asec_{t}_") and not any(s in f for s in ("research", "bridge"))]
        for f in fs:
            r = pd.read_parquet(f, columns=["ph_seq", "pppos", "wkswork", "file"])
            r["ay0"] = t
            wk.append(r)
    C = C.merge(pd.concat(wk, ignore_index=True), left_on=["asec_year_x", "file", "ph_seq", "pppos"], right_on=["ay0", "file", "ph_seq", "pppos"], how="left")
    C = CP.resid(C)
    C["loss30"] = ((C["r1"] - C["r0"]) <= -0.3).astype(float) * 100
    S, _ = ic.series()
    C["t"] = C["income_year"].astype(int)
    at = lambda k: pd.Series(list(zip(C["bea"], C["t"] + k)), index=C.index).map(S["sw"])
    C["dx"] = at(0) - at(-2)
    C["bea_code_m2"], C["industry_code_m2"], C["educ4_m2"] = C["bea"], C["industry"], C["educ4"]
    C["age_band"] = (C["age"] // 5 * 5).astype(int)
    C["person_id"] = np.arange(len(C))
    D = C[(C["ljcw"] == 1) & ~C["imputed"] & C["dx"].notna() & C["bea"].notna() & ~C["bea"].isin(["GOV", "HH"])
          & (C["t"] >= 1990)].reset_index(drop=True)
    three("st.cps", D, D["age"] >= 35, D["wkswork"] >= 50)


def main():
    os.makedirs(A.DL, exist_ok=True)
    psid()
    sipp()
    cps()
    A.EST[:] = [r for r in A.EST if not r["key"].startswith("sipp.")]
    A.flush("stable")
    RV.stamp("ai_stable.py")


if __name__ == "__main__":
    main()
