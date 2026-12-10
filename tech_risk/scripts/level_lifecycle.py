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
With --kcheck (about 8 minutes): direct test of the AI report's pooled welfare factor k on every third baseline. For
the one-rise-at-40 and high-exposure-career mappings (PSID lasting path, risk aversion 5), the CGM-equivalent extras
of ai_cgm_equiv.py, scaled by the pooled k from output/ai_est_cgmeq.csv, are added to each group baseline; their cost
(against the same baseline without extras) is compared with the explicit jump's cost on that baseline. Output:
level_lifecycle_kcheck.csv and lc.k.* keys appended to level_lifecycle_keys.csv.

Usage: python3 -I tech_risk/scripts/level_lifecycle.py [--kcheck]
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


def kwork(args):
    import ai_cgm_equiv as Q
    b, case, ex = args
    Z = np.zeros(J.AD - J.A0)
    if case == "none":
        v = Q.value_cgm(GAMMA, b["s2_perm"], b["s2_trans"], Z, Z, Z, Z)
    else:
        v = Q.value_cgm(GAMMA, b["s2_perm"], b["s2_trans"], *ex)
    return dict(set=b["set"], measure=b["measure"], bin=b["bin"], case=case, v=v)


def kcheck():
    import ai_cgm_equiv as Q
    E = pd.concat([pd.read_csv(os.path.join(OUT, f"ai_est_{b}.csv")) for b in ("hh", "dose", "cgmeq")]).set_index("key")["coef"]
    p = E["sw.loss30.band.rise30"] / 100
    hpath = (-E["hh.band.path.2"], -E["hh.band.path.4"], -E["hh.band.path.6"])
    last = hpath + (hpath[2],)
    nW = J.AR - J.A0
    k0 = {"once40": E[f"cgmeq.g{GAMMA}.once.last.scale"], "high": E[f"cgmeq.g{GAMMA}.high.last.scale"]}
    raw = {"once40": Q.once_map(p, last), "high": Q.every_map(np.full(nW, p / 2 * J.HIGH_SHARE), last)[:4]}
    ex = {c: (k0[c] * r[0], k0[c] * r[1], r[2], r[3]) for c, r in raw.items()}   # k scales the variances only
    jobs = [(b, c, ex.get(c)) for b in baselines() for c in ("none", "once40", "high")]
    with Pool(min(4, os.cpu_count() or 1)) as pl:
        rows = pl.map(kwork, jobs)
    R = pd.DataFrame(rows)
    Kj = pd.read_csv(os.path.join(OUT, "level_lifecycle_keys.csv"))
    Kj = Kj[~Kj["key"].str.startswith("lc.k.")]
    KV = Kj.set_index("key")["value"]
    N = R[R["case"] == "none"].set_index(["set", "measure", "bin"])["v"]
    out = []
    for _, r in R[R["case"] != "none"].iterrows():
        idx = (r["set"], r["measure"], r["bin"])
        pre = "lc.pooled" if r["set"] == "pooled" else f"lc.{r['set']}.{r['measure']}.{r['bin']}"
        cc = ce(r["v"], N.loc[idx])
        cj = KV[f"{pre}.jump.{r['case']}"]
        out.append(dict(set=r["set"], measure=r["measure"], bin=r["bin"], case=r["case"], k_pooled=k0[r["case"]],
                        cgm_cost=cc, jump_cost=cj, rel_error=cc / cj - 1))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(OUT, "level_lifecycle_kcheck.csv"), index=False, float_format="%.10g")
    K = Kj.to_dict("records")
    for c in ("once40", "high"):
        x = O[O["case"] == c]
        g = x[x["set"] != "pooled"]
        K += [dict(key=f"lc.k.{c}.k0", value=k0[c], digits=2),
              dict(key=f"lc.k.{c}.err_pooled", value=float(x[x["set"] == "pooled"]["rel_error"].iloc[0]) * 100, digits=1),
              dict(key=f"lc.k.{c}.err_lo", value=g["rel_error"].min() * 100, digits=1),
              dict(key=f"lc.k.{c}.err_hi", value=g["rel_error"].max() * 100, digits=1),
              dict(key=f"lc.k.{c}.err_maxabs", value=g["rel_error"].abs().max() * 100, digits=1),
              dict(key=f"lc.k.{c}.dev_lo", value=((g["rel_error"] - float(x[x["set"] == "pooled"]["rel_error"].iloc[0])).min()) * 100, digits=1),
              dict(key=f"lc.k.{c}.dev_hi", value=((g["rel_error"] - float(x[x["set"] == "pooled"]["rel_error"].iloc[0])).max()) * 100, digits=1)]
    pd.DataFrame(K).to_csv(os.path.join(OUT, "level_lifecycle_keys.csv"), index=False, float_format="%.6g")
    print(O.round(4).to_string())


if __name__ == "__main__":
    if "--kcheck" in sys.argv:
        kcheck()
    else:
        main()
