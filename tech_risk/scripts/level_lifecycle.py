"""Life-cycle implications of the level results: the technology thirds' household variances in the AI report's
consumption and portfolio model (ai_jump: CGM 2005 without housing or mortality; stock excess return 4%, SD 15.7%,
independent of labour income; work 25-64, retire on 0.69 x permanent income; beta 0.96, riskless 2%).

Each third's household income process = the project's pooled Carroll-Samwick household process (dataset/
income_process_model.json, baseline 1969-2022, all) with permanent and transitory variances scaled by the third's
ratio to the equally weighted mean of the three private thirds (the ratios of dataset/tech_level_calibration.json).
Ratio sets: household income estimated directly (all male heads; employees only), and the same with permanent
variance held at the pooled value (only the transitory ratio varies). R&D/sales thirds use the all-heads household
ratios.

For every baseline the script solves three cases: no jump; the AI report's PSID large-loss jump once at 40 (lasting
path); and the high-exposure career (lasting path). The jump's cost is measured against the same baseline without the
jump, so comparing it across thirds shows how much the cost of the AI report's jump depends on the group baseline
(why the CGM-equivalent factor k has to be solved again under a group baseline).

Outputs: tech_risk/output/level_lifecycle.csv (one row per baseline x case: value at 25, mean stock share by age) and
level_lifecycle_keys.csv (report keys: lc.*). Runtime about 6 minutes on 4 cores.
Usage: python3 -I tech_risk/scripts/level_lifecycle.py
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_jump as J  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "tech_risk", "output")
GAMMA = 5
SETS = {"hh": "all", "emp": "employees"}


def jump_inputs():
    """The AI report's PSID jump: probability per large rise, lasting depth path, high-exposure hazard (as in
    ai_jump.main)."""
    E = pd.concat([pd.read_csv(os.path.join(OUT, f"ai_est_{b}.csv")) for b in ("hh", "dose")]).set_index("key")["coef"]
    p_big = E["sw.loss30.band.rise30"] / 100
    hpath = (-E["hh.band.path.2"], -E["hh.band.path.4"], -E["hh.band.path.6"])
    last = hpath + (hpath[2],)
    nW = J.AR - J.A0
    once40 = np.zeros(nW)
    once40[40 - J.A0] = p_big
    high = np.full(nW, p_big / 2 * J.HIGH_SHARE)
    return {"none": (np.zeros(nW), (0, 0, 0, 0)), "once40": (once40, last), "high": (high, last)}


def baselines():
    hh = json.load(open(os.path.join(ROOT, "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    s2p, s2t = hh["s2_perm"], hh["s2_trans"]
    H = pd.read_csv(os.path.join(OUT, "level_hh_variances.csv"))
    H = H[(H["income"] == "household") & (H["classify"] == "origin")]
    B = [dict(set="pooled", measure="all", bin="pooled", rp=1.0, rt=1.0)]
    for tag, smp in SETS.items():
        for m in (["swgo", "rdgo"] if tag == "hh" else ["swgo"]):
            D = H[(H["sample"] == smp) & (H["measure"] == m)].set_index("bin")
            mp, mt = D["s2_perm"].mean(), D["s2_trans"].mean()
            for bn in ("low", "mid", "high"):
                rp, rt = D.loc[bn, "s2_perm"] / mp, D.loc[bn, "s2_trans"] / mt
                B.append(dict(set=tag, measure=m, bin=bn, rp=rp, rt=rt))
                if m == "swgo":
                    B.append(dict(set=tag + "_pfix", measure=m, bin=bn, rp=1.0, rt=rt))
    for b in B:
        b["s2_perm"], b["s2_trans"] = s2p * b["rp"], s2t * b["rt"]
    return B


def work(args):
    b, case, lam, d = args
    v, sh, _ = J.run(GAMMA, b["s2_perm"], b["s2_trans"], lam, d)
    r = dict(b, case=case, gamma=GAMMA, v=v, share_25_64=np.nanmean(sh[:J.AR - J.A0]))
    for a in (30, 40, 50, 60):
        r[f"share{a}"] = sh[a - J.A0]
    return r


def ce(v1, v0, g=GAMMA):
    return (1 - (v1 / v0) ** (1 / (1 - g))) * 100


def main():
    cases = jump_inputs()
    jobs = [(b, c, lam, d) for b in baselines() for c, (lam, d) in cases.items()]
    with Pool(min(4, os.cpu_count() or 1)) as p:
        rows = p.map(work, jobs)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "level_lifecycle.csv"), index=False, float_format="%.10g")
    K = []

    def put(k, v, d=2):
        K.append(dict(key=k, value=v, digits=d))

    N = out[out["case"] == "none"].set_index(["set", "measure", "bin"])
    v0 = N.loc[("pooled", "all", "pooled"), "v"]
    put("lc.pooled.share_25_64", N.loc[("pooled", "all", "pooled"), "share_25_64"] * 100, 1)
    for a in (30, 40, 50, 60):
        put(f"lc.pooled.share{a}", N.loc[("pooled", "all", "pooled"), f"share{a}"] * 100, 1)
    for (s, m, bn), r in N.iterrows():
        if s == "pooled":
            continue
        pre = f"lc.{s}.{m}.{bn}"
        put(pre + ".vs_pool", ce(r["v"], v0))            # consumption cost of the third's baseline relative to pooled
        put(pre + ".share_25_64", r["share_25_64"] * 100, 1)
        for a in (30, 40, 50, 60):
            put(pre + f".share{a}", r[f"share{a}"] * 100, 1)
        if bn == "low":
            put(f"lc.{s}.{m}.low.pay_for_high", ce(r["v"], N.loc[(s, m, "high"), "v"]))
            put(f"lc.{s}.{m}.share_gap", (N.loc[(s, m, "high"), "share_25_64"] - r["share_25_64"]) * 100, 1)
    # cost of the AI report's jump on each baseline, against that baseline without the jump
    for c in ("once40", "high"):
        Jc = out[out["case"] == c].set_index(["set", "measure", "bin"])
        for idx, r in Jc.iterrows():
            s, m, bn = idx
            nm = "lc.pooled" if s == "pooled" else f"lc.{s}.{m}.{bn}"
            put(f"{nm}.jump.{c}", ce(r["v"], N.loc[idx, "v"]), 3)
            if s != "pooled":
                put(f"{nm}.jump.{c}.rel", ce(r["v"], N.loc[idx, "v"]) / ce(
                    Jc.loc[("pooled", "all", "pooled"), "v"], N.loc[("pooled", "all", "pooled"), "v"]), 2)
    pd.DataFrame(K).to_csv(os.path.join(OUT, "level_lifecycle_keys.csv"), index=False, float_format="%.6g")
    show = out.copy()
    show["vs_pool"] = [ce(v, v0) for v in show["v"]]
    print(show[["set", "measure", "bin", "case", "rp", "rt", "vs_pool", "share_25_64", "share40", "share60"]]
          .round(3).to_string())
    print(pd.DataFrame(K).round(3).to_string())


if __name__ == "__main__":
    main()
