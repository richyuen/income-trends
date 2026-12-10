"""Checks on the level (cross-industry) results asked for by the 2026-12-10 ChatGPT review of the tech intensity report.

Blocks (ONLY=ctl,hh,shk,tail,s97,inf; default all). Each writes tech_risk/output/level_<block>.csv.

  ctl   Worker controls, as in the AI report's PSID specification, added to the level regressions one at a time on a
        common sample (windows where the PSID self-employment item is known at t-2 or t), for R&D/sales and
        software/sales: A (year, age band, education), A1 + occupation (code within its Census vintage), A2 + state,
        A3 + industry union coverage, A4 all three, A5 = A4 without self-employed windows (the man answered "self" or
        "both" about his main job at the origin interview row t-2; A5_any: at t-2 or t, the AI report's definition), B (A + 16 industry groups), B4 (A4 + 16 groups); J4 both ranks together under A4;
        A_emp and A1_emp = A and A1 without self-employed windows (separates the two steps of A5).
        A_full = A on all windows. Outcomes: large loss, large gain, squared growth, earnings halve. Wild cluster
        bootstrap p (origin industry, Rademacher, NBOOT draws) for A, A4, A5, B4 on losses and gains.
  hh    Household income variances by technology third, estimated directly: male heads whose household income
        (cgm_inc, the project's CGM definition; relative to a year-specific age cubic) is known at t-2, t and t+2,
        grouped by the origin third of the man's own job. Two-year moment estimator on household income and, on the
        same windows, on the man's own earnings, so the household/individual ratio compares like with like. Also
        without the self-employed. Two-way (man x industry) Poisson bootstrap, 200 draws, for every derived ratio.
        The household variances also feed welfare.py ('household two-year moments' ratios).
  shk   Shock checks: (a) the two-year moment estimator with the Carroll-Samwick classification (the man's modal third
        over 1967-2022) so the two estimators can be compared on the same grouping; (b) the moment estimator without
        self-employed windows; (c) industry-aware intervals for the Carroll-Samwick high-minus-low differences (men
        resampled by cluster of their modal industry, 200 draws).
  tail  Shares of two-year changes beyond 30, 50, 70 and 100 log points (losses and gains) by third, with
        high-minus-low gaps and two-way bootstrap intervals; complements the standardised skewness and kurtosis.
  s97   The principal level estimates on windows whose origin year is 1997 or later (one BEA gross-output source, no
        BEA-BLS splice): spec A and B regressions and the third gaps in large losses and transitory variance.
  inf   Inference refinements for the two headline regressions (spec A, large losses and gains, both measures):
        two-way SE, wild bootstrap p with Rademacher and Webb weights, wild p clustered by broad sector, and a 95%
        interval from inverting the industry wild bootstrap test.

Usage: python3 -I tech_risk/scripts/level_review.py   [ONLY=ctl,hh ...] [NBOOT=999 for a quick run]
"""
import os
import sys
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import ai_review as R  # noqa: E402
import ai_review2 as R2  # noqa: E402
import extensions as ex  # noqa: E402
import tech_risk as tr  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "extend", "scripts"))
import incproc as ip  # noqa: E402

NBOOT = int(os.environ.get("NBOOT", 9999))
NB2 = 200                                   # bootstrap draws for moment statistics (as elsewhere in the report)
MEAS = ["rdgo", "swgo"]
OUTC = {"loss30": 100, "gain30": 100, "sq": 1, "drop_half": 100}
EST = []


def put(block, **kw):
    EST.append(dict(block=block, **kw))


def flush(block):
    global EST
    D = pd.DataFrame([e for e in EST if e["block"] == block]).drop(columns="block")
    D.to_csv(os.path.join(tr.OUT, f"level_{block}.csv"), index=False, float_format="%.6g")
    print("wrote", f"level_{block}.csv", len(D), flush=True)
    EST = [e for e in EST if e["block"] != block]


# ------------------------------------------------------------------ data
def load():
    W, Gx, H = A.prepare_all()
    se = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "self_employment"]).set_index(["person_id", "year"])["self_employment"]
    for D in (H, Gx):
        at = lambda k: pd.Series(list(zip(D["person_id"], D["t"] + k)), index=D.index).map(se)
        s0, sm2 = at(0), at(-2)
        # self-employed ("self" or "both" on the main job) at the origin interview row t-2, measured before the window;
        # se_any: at t-2 or t, the AI report's definition (t can be a result of the earnings change)
        D["se"] = (sm2 >= 2).astype(float).where(sm2.notna())
        D["se_any"] = ((s0 >= 2) | (sm2 >= 2)).astype(float).where(s0.notna() | sm2.notna())
        D["sec"] = R2.sector(D)
    return W, Gx, H


def ctl_matrix(D, occ=False, state=False, union=False, grp=False):
    """[1, year, age band, education] (spec A) plus the chosen worker controls and 16 industry groups."""
    parts = [np.ones((len(D), 1)), ex.controls(D, "group" if grp else None)]
    dum = lambda c: pd.get_dummies(D[c], drop_first=True, dummy_na=True, dtype=np.float32).to_numpy()
    if occ:
        parts.append(dum("occ_cell"))
    if state:
        parts.append(dum("state_ctl"))
    if union:
        u = D["union_ctl"].to_numpy(float)
        parts += [np.nan_to_num(u)[:, None], np.isnan(u).astype(float)[:, None]]
    return A.rc.basis(np.column_stack(parts).astype(float))


def fit(D, y, xs, Q):
    """Coefficients on xs with the controls in Q partialled out; two-way (person x origin industry) SEs."""
    k = len(xs)
    X = np.column_stack(xs).astype(float)
    M = lambda v: v - Q @ (Q.T @ v)
    b, V, n, _ = ex.ols_v(M(y), M(X), tr.clusters(D))
    V = V * (n - k) / (n - k - Q.shape[1])
    return b, np.sqrt(np.diag(V)), n


SPECS = {"A": {}, "A1": dict(occ=True), "A2": dict(state=True), "A3": dict(union=True),
         "A4": dict(occ=True, state=True, union=True), "A5": dict(occ=True, state=True, union=True),
         "B": dict(grp=True), "B4": dict(occ=True, state=True, union=True, grp=True),
         "A_emp": {}, "A1_emp": dict(occ=True), "A5_any": dict(occ=True, state=True, union=True)}
WILD = {"A", "A1", "A4", "A5", "B4", "A_emp"}


# ------------------------------------------------------------------ ctl
def ctl_block(W, Gx, H):
    for oc, sc in OUTC.items():
        D0 = (Gx if oc == "drop_half" else H)
        D0 = D0[D0[[f"rank_{m}_m2" for m in MEAS]].notna().all(axis=1)].reset_index(drop=True)
        common = D0[D0["se"].notna()].reset_index(drop=True)
        emp = common[common["se"] == 0].reset_index(drop=True)
        emp_any = common[common["se_any"] == 0].reset_index(drop=True)
        frames = {"A_full": (D0, {})}
        for sp, kw in SPECS.items():
            frames[sp] = (emp if sp in ("A5", "A_emp", "A1_emp") else emp_any if sp == "A5_any" else common, kw)
        for sp, (D, kw) in frames.items():
            Q = ctl_matrix(D, **kw)
            y = D[oc].to_numpy(float) * sc
            for m in MEAS:
                x = D[f"rank_{m}_m2"].to_numpy(float)
                b, se, n = fit(D, y, [x], Q)
                p = np.nan
                if sp in WILD and oc in ("loss30", "gain30"):
                    p = R2.wild_w(D, y, x, [], f"lvl.ctl.{oc}.{m}.{sp}", Q0=Q) if NBOOT else np.nan
                put("ctl", outcome=oc, spec=sp, measure=m, term="rank", coef=b[0], se=se[0], p_wild=p, n=n,
                    n_persons=D["person_id"].nunique(), mean_y=float(np.nanmean(y)), se_share=float(D["se"].mean() * 100))
            if sp == "A4":
                xs = [D[f"rank_{m}_m2"].to_numpy(float) for m in MEAS]
                b, se, n = fit(D, y, xs, Q)
                for i, m in enumerate(MEAS):
                    put("ctl", outcome=oc, spec="J4", measure=m, term="rank_joint", coef=b[i], se=se[i], p_wild=np.nan,
                        n=n, n_persons=D["person_id"].nunique(), mean_y=float(np.nanmean(y)), se_share=np.nan)
            print(f"  ctl {oc} {sp}", flush=True)
    flush("ctl")


# ------------------------------------------------------------------ bootstrap helper
def pig_weights(D, rng):
    pid, pu = pd.factorize(D["person_id"])
    iid, iu = pd.factorize(tr.ind_key(D))
    return lambda: rng.poisson(1.0, len(pu))[pid].astype(float) * rng.poisson(1.0, len(iu))[iid]


def mom(d1, d2, w):
    sw = w.sum()
    m1, m2 = (w * d1).sum() / sw, (w * d2).sum() / sw
    v = 0.5 * ((w * (d1 - m1) ** 2).sum() + (w * (d2 - m2) ** 2).sum()) / sw
    c = (w * (d1 - m1) * (d2 - m2)).sum() / sw
    return (v + 2 * c) / 2, -c


# ------------------------------------------------------------------ hh
def hh_block(W, Gx, H):
    Hh, _ = R.hh_frame(H)
    rng = np.random.default_rng(20261210)
    for smp in ("all", "employees"):
        D = Hh[Hh[["h_m2", "h_0", "h_2", "d1", "g"]].notna().all(axis=1)].reset_index(drop=True)
        if smp == "employees":
            D = D[D["se"] == 0].reset_index(drop=True)
        arrs = {"household": (D["h_0"] - D["h_m2"]).to_numpy(float), "household2": (D["h_2"] - D["h_0"]).to_numpy(float),
                "individual": D["d1"].to_numpy(float), "individual2": D["g"].to_numpy(float)}
        for m in MEAS:
            b = D[f"bin_{m}_m2"].to_numpy()

            def stats(w):
                out = {}
                for inc in ("household", "individual"):
                    for bn in tr.BINS:
                        k = b == bn
                        out[(inc, bn)] = mom(arrs[inc][k], arrs[inc + "2"][k], w[k])
                return out

            def derived(s):
                r = {}
                for j, comp in enumerate(("perm", "trans")):
                    for inc in ("household", "individual"):
                        mean = np.mean([s[(inc, bn)][j] for bn in tr.BINS])
                        for bn in tr.BINS:
                            r[f"{inc}.{comp}.{bn}"] = s[(inc, bn)][j]
                            r[f"{inc}.{comp}.{bn}.ratio_to_mean"] = s[(inc, bn)][j] / mean
                        r[f"{inc}.{comp}.high_over_low"] = s[(inc, "high")][j] / s[(inc, "low")][j]
                        r[f"{inc}.{comp}.high_minus_low"] = s[(inc, "high")][j] - s[(inc, "low")][j]
                    for bn in tr.BINS:
                        r[f"hh_over_ind.{comp}.{bn}"] = s[("household", bn)][j] / s[("individual", bn)][j]
                return r

            est = derived(stats(np.ones(len(D))))
            draw = pig_weights(D, rng)
            bs = pd.DataFrame([derived(stats(draw())) for _ in range(NB2)])
            for k, v in est.items():
                lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                put("hh", sample=smp, measure=m, key=k, coef=v, se=bs[k].std(ddof=1), lo=lo, hi=hi, n=len(D),
                    n_persons=D["person_id"].nunique())
            print(f"  hh {smp} {m}", flush=True)
    flush("hh")
    # long table for welfare.py and the report: variances by income, third
    L = pd.read_csv(os.path.join(tr.OUT, "level_hh.csv"))
    rows = []
    for (smp, m), D in L.groupby(["sample", "measure"]):
        d = D.set_index("key")
        for inc in ("household", "individual"):
            for bn in tr.BINS:
                rows.append(dict(income=inc, classify="origin", sample=smp, measure=m, bin=bn,
                                 s2_perm=d.loc[f"{inc}.perm.{bn}", "coef"], s2_perm_se=d.loc[f"{inc}.perm.{bn}", "se"],
                                 s2_trans=d.loc[f"{inc}.trans.{bn}", "coef"], s2_trans_se=d.loc[f"{inc}.trans.{bn}", "se"],
                                 n=d["n"].iloc[0]))
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, "level_hh_variances.csv"), index=False, float_format="%.6g")


# ------------------------------------------------------------------ shk
def modal(W, m):
    S = W[W["ok"] & W[f"bin_{m}"].notna()]
    c = S.groupby(["person_id", f"bin_{m}"]).size().rename("n").reset_index().sort_values(["person_id", "n"])
    return S, c.groupby("person_id").tail(1).set_index("person_id")[f"bin_{m}"]


def shk_block(W, Gx, H):
    rng = np.random.default_rng(20261211)
    D = H[H["d1"].notna() & H["g"].notna()].reset_index(drop=True)
    for m in MEAS:
        S, mb = modal(W, m)
        groups = {"origin": D[f"bin_{m}_m2"].to_numpy(), "modal": D["person_id"].map(mb).to_numpy()}
        for smp in ("all", "employees", "se_known"):
            keep = np.ones(len(D), bool) if smp == "all" else (D["se"] == 0).to_numpy() if smp == "employees" \
                else D["se"].notna().to_numpy()
            Dk = D[keep].reset_index(drop=True)
            d1, d2 = Dk["d1"].to_numpy(float), Dk["g"].to_numpy(float)
            for cls, g in groups.items():
                if smp != "all" and cls == "modal":
                    continue
                g = g[keep]

                def stats(w):
                    out = {}
                    for bn in tr.BINS:
                        k = g == bn
                        out[f"perm.{bn}"], out[f"trans.{bn}"] = mom(d1[k], d2[k], w[k])
                    for c in ("perm", "trans"):
                        out[f"{c}.high_minus_low"] = out[f"{c}.high"] - out[f"{c}.low"]
                        out[f"{c}.high_over_low"] = out[f"{c}.high"] / out[f"{c}.low"]
                    return out

                est = stats(np.ones(len(Dk)))
                draw = pig_weights(Dk, rng)
                bs = pd.DataFrame([stats(draw()) for _ in range(NB2)])
                for k, v in est.items():
                    lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                    put("shk", estimator="two-year moments", classify=cls, sample=smp, measure=m, key=k, coef=v,
                        se=bs[k].std(ddof=1), lo=lo, hi=hi, n=len(Dk))
        # Carroll-Samwick with industry-aware intervals: resample clusters of men by their modal industry
        S = S.assign(mbin=S["person_id"].map(mb))
        mi = S.groupby(["person_id", "bea_code"]).size().rename("n").reset_index().sort_values(["person_id", "n"]) \
              .groupby("person_id").tail(1).set_index("person_id")["bea_code"].map(lambda c: tr.MAIN.get(c, c))
        S = S.assign(mind=S["person_id"].map(mi).fillna("none"))

        def cs(F):
            out = {}
            for bn in tr.BINS:
                Fb = F[F["mbin"] == bn]
                res, _ = ip.cs_variances(Fb, Fb["r"], unit="person_id", time="year", max_d=20, n_boot=2)
                out[f"perm.{bn}"], out[f"trans.{bn}"] = res["s2_perm"], res["s2_trans"]
            for c in ("perm", "trans"):
                out[f"{c}.high_minus_low"] = out[f"{c}.high"] - out[f"{c}.low"]
                out[f"{c}.high_over_low"] = out[f"{c}.high"] / out[f"{c}.low"]
            return out

        est = cs(S)
        inds = S["mind"].unique()
        groups_ = {k: v for k, v in S.groupby("mind")}
        draws = []
        for b in range(NB2):
            pick = rng.choice(inds, len(inds), replace=True)
            parts = []
            for j, k in enumerate(pick):
                F = groups_[k]
                parts.append(F.assign(person_id=F["person_id"].astype(str) + f"_{j}"))
            draws.append(cs(pd.concat(parts, ignore_index=True)))
        bs = pd.DataFrame(draws)
        for k, v in est.items():
            lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
            put("shk", estimator="Carroll-Samwick", classify="modal", sample="all", measure=m, key=k, coef=v,
                se=bs[k].std(ddof=1), lo=lo, hi=hi, n=S["person_id"].nunique())
        print(f"  shk {m}", flush=True)
    flush("shk")


# ------------------------------------------------------------------ tail
CUTS = [30, 50, 70, 100]


def tail_block(W, Gx, H):
    rng = np.random.default_rng(20261212)
    D = H[H["g"].notna()].reset_index(drop=True)
    g = D["g"].to_numpy(float)
    for m in MEAS:
        b = D[f"bin_{m}_m2"].to_numpy()

        def stats(w):
            out = {}
            for c in CUTS:
                for side, ind in (("loss", g <= -c / 100), ("gain", g >= c / 100)):
                    for bn in tr.BINS:
                        k = b == bn
                        out[f"{side}{c}.{bn}"] = (w[k] * ind[k]).sum() / w[k].sum() * 100
                    out[f"{side}{c}.gap"] = out[f"{side}{c}.high"] - out[f"{side}{c}.low"]
                    out[f"{side}{c}.rel"] = out[f"{side}{c}.high"] / out[f"{side}{c}.low"]
            return out

        est = stats(np.ones(len(D)))
        draw = pig_weights(D, rng)
        bs = pd.DataFrame([stats(draw()) for _ in range(NB2)])
        for k, v in est.items():
            lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
            put("tail", measure=m, key=k, coef=v, se=bs[k].std(ddof=1), lo=lo, hi=hi, n=len(D))
    flush("tail")


# ------------------------------------------------------------------ s97
def s97_block(W, Gx, H):
    rng = np.random.default_rng(20261213)
    for oc in ("loss30", "gain30", "drop_half"):
        D0 = Gx if oc == "drop_half" else H
        for per, keep in (("all", D0["t"] >= 0), ("1997+", D0["t"] - 2 >= 1997)):
            D = D0[keep & D0[[f"rank_{m}_m2" for m in MEAS]].notna().all(axis=1)].reset_index(drop=True)
            y = D[oc].to_numpy(float) * 100
            for sp, kw in (("A", {}), ("B", dict(grp=True)), ("A4", dict(occ=True, state=True, union=True))):
                Q = ctl_matrix(D, **kw)
                for m in MEAS:
                    x = D[f"rank_{m}_m2"].to_numpy(float)
                    b, se, n = fit(D, y, [x], Q)
                    p = R2.wild_w(D, y, x, [], f"lvl.s97.{oc}.{m}.{sp}.{per}", Q0=Q) if (NBOOT and oc != "drop_half") else np.nan
                    put("s97", kind="reg", period=per, outcome=oc, spec=sp, measure=m, key="rank", coef=b[0], se=se[0],
                        p_wild=p, n=n)
    D = H[(H["t"] - 2 >= 1997) & H["d1"].notna()].reset_index(drop=True)
    d1, d2, l = D["d1"].to_numpy(float), D["g"].to_numpy(float), D["loss30"].to_numpy(float) * 100
    for m in MEAS:
        b = D[f"bin_{m}_m2"].to_numpy()

        def stats(w):
            out = {}
            for bn in tr.BINS:
                k = b == bn
                out[f"perm.{bn}"], out[f"trans.{bn}"] = mom(d1[k], d2[k], w[k])
                out[f"loss30.{bn}"] = (w[k] * l[k]).sum() / w[k].sum()
            for c in ("perm", "trans", "loss30"):
                out[f"{c}.high_minus_low"] = out[f"{c}.high"] - out[f"{c}.low"]
            return out

        est = stats(np.ones(len(D)))
        draw = pig_weights(D, rng)
        bs = pd.DataFrame([stats(draw()) for _ in range(NB2)])
        for k, v in est.items():
            lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
            put("s97", kind="third", period="1997+", outcome="", spec="", measure=m, key=k, coef=v, se=bs[k].std(ddof=1),
                p_wild=np.nan, n=len(D), lo=lo, hi=hi)
    flush("s97")


# ------------------------------------------------------------------ inf
def ci_invert(D, y, x, Q, key, b, se, nb=1999):
    keep, A.NBOOT = A.NBOOT, min(A.NBOOT, nb)
    p = lambda b0: R2.wild_w(D, y - b0 * x, x, [], f"{key}.ci", Q0=Q)
    out = []
    for sgn in (-1, 1):
        inside, outside = b, b + sgn * 6 * se
        if p(outside) > 0.05:
            out.append(np.nan)
            continue
        for _ in range(12):
            mid = (inside + outside) / 2
            if p(mid) > 0.05:
                inside = mid
            else:
                outside = mid
        out.append((inside + outside) / 2)
    A.NBOOT = keep
    return out


def inf_block(W, Gx, H):
    D = H[H[[f"rank_{m}_m2" for m in MEAS]].notna().all(axis=1)].reset_index(drop=True)
    Q = ctl_matrix(D)
    sec = D["sec"].to_numpy().astype(object)
    pid = D["person_id"].to_numpy().astype(object)
    for oc in ("loss30", "gain30"):
        y = D[oc].to_numpy(float) * 100
        for m in MEAS:
            x = D[f"rank_{m}_m2"].to_numpy(float)
            b, se, n = fit(D, y, [x], Q)
            key = f"lvl.inf.{oc}.{m}"
            M = lambda v: v - Q @ (Q.T @ v)
            bs, Vs, _, _ = ex.ols_v(M(y), M(x)[:, None], np.column_stack([pid, sec]))
            lo, hi = ci_invert(D, y, x, Q, key, b[0], se[0])
            put("inf", outcome=oc, measure=m, coef=b[0], se_twoway=se[0], n=n,
                se_sector_twoway=float(np.sqrt(Vs[0, 0] * (n - 1) / (n - 1 - Q.shape[1]))), n_sectors=len(set(sec)),
                p_rademacher=R2.wild_w(D, y, x, [], key, Q0=Q),
                p_webb=R2.wild_w(D, y, x, [], key + ".webb", weights="webb", Q0=Q),
                p_sector=R2.wild_w(D, y, x, [], key + ".sec", ind=sec, Q0=Q, weights="webb"),
                ci_lo=lo, ci_hi=hi)
            print(f"  inf {oc} {m}", flush=True)
    flush("inf")


def sesh_block(W, Gx, H):
    """Share of self-employed windows (at t-2) by third, and the large-loss and halving shares of employees and the
    self-employed in each third."""
    for m in MEAS:
        for bn in tr.BINS:
            D = H[H[f"bin_{m}_m2"] == bn]
            X = Gx[Gx[f"bin_{m}_m2"] == bn]
            put("sesh", measure=m, bin=bn, what="se_share", value=D["se"].mean() * 100)
            for lab, k in (("emp", 0), ("se", 1)):
                put("sesh", measure=m, bin=bn, what=f"loss30_{lab}", value=D.loc[D["se"] == k, "loss30"].mean() * 100)
                put("sesh", measure=m, bin=bn, what=f"halve_{lab}", value=X.loc[X["se"] == k, "drop_half"].mean() * 100)
    flush("sesh")


def main():
    only = [b for b in os.environ.get("ONLY", "ctl,hh,shk,tail,s97,inf,sesh").split(",") if b]
    A.NBOOT = NBOOT
    W, Gx, H = load()
    for b in only:
        globals()[f"{b}_block"](W, Gx, H)


if __name__ == "__main__":
    main()
