"""Follow-ups from the outside (ChatGPT) review of 2026-12-09 of the report "When technology intensity rises".

Each block writes tech_risk/output/ai_est_<block>.csv in the usual long format (key, coef, se, p_wild, n, mean_y, k).

Blocks
  ident   what else moves with a software rise: industry-specific linear trends; the industry's own hours, real output,
          output per hour, pay per hour and labour share over t-2..t and t-4..t-2 (BEA-BLS production account, 61
          industries); the 'surprise' part of the rise (rise minus the industry's average two-year change over the
          previous six years); and alternative exposures: real software/sales (software deflated by the BEA software
          price index, output by the industry's own output price) and the growth of real software investment per hour
          worked. Alternative exposures are compared through a 'large rise' dummy for the same share of windows as the
          0.3-point rise, against all other windows (and the nominal measure on the same footing).
  infer   inference checks for the headline coefficients (large-rise dummy against flat windows; rise slope):
          clustering by person and 13 broad sectors; wild bootstrap with Webb six-point weights; an industry-year panel
          (worker outcomes residualised on worker controls, averaged by origin industry and year, industry and year
          dummies, cell-size weights, clustered by industry, wild bootstrap); and 95% wild-bootstrap intervals by test
          inversion (Rademacher, null imposed).
  wave    leave-one-wave-out: the two large waves of software rises (windows starting 1998-2002 and 2014-2020) are each
          left out, the model is fit on the rest, and the prediction for the left-out wave is compared with the wave's
          own estimate.
  mom     variance proper: the squared deviation of the two-year change from its fitted conditional mean (same
          regressors), next to the raw second moment used in the report.
  decomp  where the extra large losses come from (heads, windows where the PSID asks employer tenure): mutually exclusive
          categories of a large loss: self-employed at t or t+2; changed employer (a job ended in the interviews after
          t, t+1 or t+2, or tenure under 3 years at t+2); annual hours down 30+ log points with the same employer; else
          hourly pay down (which includes reporting error: annual earnings / annual hours). Also the share of the
          last group whose loss is gone by t+4.
  mix     moment-matched size of the extra shock (an alternative to the ratio 'depth of the extra losers'): a share pi of
          men in large-rise windows gets an extra fall of delta_h log points (h = 2, 4, 6 years) on top of a
          counterfactual change drawn from the flat windows; pi and delta_h are fitted to the effects on the shares
          losing 20, 30, 50, 70 and 100+ log points and on the mean change at each horizon (diagonal weights). Own
          earnings and household income (the project's income-process definition).

Usage: python3 -I tech_risk/scripts/ai_review2.py      ONLY=ident,infer ...   NBOOT=999 for a quick run.
"""
import json
import os
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import ai_review as RV  # noqa: E402
import extensions as ex  # noqa: E402
import intensity_changes as ic  # noqa: E402
import tech_risk as tr  # noqa: E402

put, flush, reg, est, base, rise_cols = A.put, A.flush, A.reg, A.est, A.base, A.rise_cols
band_cols = RV.band_cols
SPLIT, BIG = A.SPLIT, A.BIG
SECTOR = {"31": "mfg", "32": "mfg", "33": "mfg", "42": "trade", "44": "trade", "45": "trade", "48": "transp",
          "49": "transp", "11": "res", "21": "res", "22": "res", "23": "constr", "51": "info", "52": "fin", "53": "fin",
          "54": "prof", "55": "prof", "56": "prof", "61": "edhealth", "62": "edhealth", "71": "leis", "72": "leis",
          "81": "leis"}


def sector(D):
    key = pd.Series(tr.ind_key(D))
    return key.str[:2].map(SECTOR).fillna(key).to_numpy()


def at_ind(D, ser, k, col="bea_code_m2"):
    return pd.Series(list(zip(D[col], D["t"] + k)), index=D.index).map(ser).to_numpy(float)


# ------------------------------------------------------------------ industry series for ident
def bea_to_klems():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "psid", "scripts"))
    from bea_tech_intensity import KLEMS_IND
    d = pd.read_csv(A.BEA)
    d["grp"] = d["go_group"].fillna(d["bea_code"]).astype(str)
    d["ind"] = d["grp"].map(KLEMS_IND).fillna(d["bea_code"].map(KLEMS_IND))
    return d.dropna(subset=["ind"]).drop_duplicates("bea_code").set_index("bea_code")["ind"].astype(int)


def software_price():
    f = os.path.join(A.DL, "t50604.json")
    if not os.path.exists(f):
        url = ("https://apps.bea.gov/api/data/?UserID=" + os.environ["BEA_API_KEY"] +
               "&method=GetData&datasetname=NIPA&TableName=T50604&Frequency=A&Year=ALL&ResultFormat=JSON")
        subprocess.run(["curl", "-sf", "-o", f, url], check=True)
    rows = json.load(open(f))["BEAAPI"]["Results"]["Data"]
    s = {int(r["TimePeriod"]): float(r["DataValue"].replace(",", "")) for r in rows if r["LineNumber"] == "2"}
    return pd.Series(s).sort_index()


def industry_series():
    """Per BEA code and year: real software/sales x_real (base-year relative prices of t-2 applied, see ident) inputs and
    KLEMS levels (log hours, real output, output/hour, pay/hour, labour share) of the code's KLEMS industry."""
    k = A.klems_frame()
    k["l_pgo"] = np.log(k["go."] / k["goqi."])
    lv = k.set_index(["indnum", "year"])[["l_hrs", "l_q", "l_prod", "l_pay", "labshare", "l_pgo", "hrs"]]
    m = bea_to_klems()
    d = pd.read_csv(A.BEA)
    d["grp"] = d["go_group"].fillna(d["bea_code"]).astype(str)
    swg = d.groupby(["grp", "year"])["sw_inv"].transform("sum")
    d["s"] = np.where(d["go"].notna(), d["sw_inv"], swg)
    d["ind"] = d["bea_code"].map(m)
    out = d[["bea_code", "year", "s", "ind"]].dropna(subset=["ind"]).copy()
    out = out.join(lv, on=["ind", "year"])
    psw = software_price()
    out["l_psw"] = np.log(out["year"].map(psw))
    out = out.set_index(["bea_code", "year"]).sort_index()
    # mixed pseudo-industries: their largest member's series
    mix = {c: tr.MAIN[c] for c in getattr(tr, "MAIN", {})}
    if mix:
        add = []
        for c, mem in mix.items():
            if mem in out.index.get_level_values(0):
                x = out.loc[mem].copy()
                x["bea_code"] = c
                add.append(x.reset_index().set_index(["bea_code", "year"]))
        if add:
            out = pd.concat([out] + add).sort_index()
    return out


def attach_ident(D):
    I = industry_series()
    S, _ = ic.series()
    D = D.copy()
    for c in ["l_hrs", "l_q", "l_prod", "l_pay", "labshare"]:
        ser = I[c]
        x0, xm2, xm4 = at_ind(D, ser, 0), at_ind(D, ser, -2), at_ind(D, ser, -4)
        sc = 50 if c.startswith("l_") else 1                 # logs: % a year; shares: points over two years
        D[f"pc_{c}"] = (x0 - xm2) * sc
        D[f"pp_{c}"] = (xm2 - xm4) * sc
    # surprise: rise minus the average two-year change over t-8..t-2
    x = lambda k: at_ind(D, S["sw"], k)
    D["sw_trend"] = (x(-2) - x(-8)) / 3
    D["sw_surp"] = D["dx_sw"] - D["sw_trend"]
    # real software/sales: change of the ratio at t-2 relative prices
    rel = (at_ind(D, I["l_pgo"], 0) - at_ind(D, I["l_pgo"], -2)) - (at_ind(D, I["l_psw"], 0) - at_ind(D, I["l_psw"], -2))
    xm2 = x(-2)
    D["dx_real"] = xm2 * ((x(0) / xm2) * np.exp(rel) - 1)
    # real software investment per hour worked: growth over t-2..t, log points
    ls = np.log(at_ind(D, I["s"], 0)) - at_ind(D, I["l_psw"], 0) - at_ind(D, I["l_hrs"], 0)
    lsm2 = np.log(at_ind(D, I["s"], -2)) - at_ind(D, I["l_psw"], -2) - at_ind(D, I["l_hrs"], -2)
    D["dx_perhr"] = (ls - lsm2) * 100
    return D


def ident_block(H):
    D0 = attach_ident(H)
    D, dx, post = base(D0, "sw")
    y = A.yv(D, "loss30")
    bc, rc = band_cols(dx, post), rise_cols(dx, post)
    put("id.base.band", *_b(D, y, bc))
    put("id.base.rise", *_b(D, y, rc))
    # (a) industry-specific linear trends
    key = tr.ind_key(D)
    tt = (D["t"].to_numpy(float) - 2006) / 10
    TR = pd.get_dummies(pd.Series(key), dtype=float).to_numpy() * tt[:, None]
    TR = list(TR[:, 1:].T)
    put("id.trend.band", *_b(D, y, bc + TR))
    put("id.trend.rise", *_b(D, y, rc + TR))
    # (b) prior industry conditions (from 1990; zero before with a separate slope)
    conds = ["l_hrs", "l_q", "l_prod", "l_pay", "labshare"]
    have = D[[f"pc_{c}" for c in conds] + [f"pp_{c}" for c in conds]].notna().all(axis=1).to_numpy()
    Dk = D[have].reset_index(drop=True)
    dk, pk, yk = dx[have], post[have], y[have]
    C = [Dk[f"{w}_{c}"].to_numpy(float) * pk for w in ("pc", "pp") for c in conds] + \
        [Dk[f"{w}_{c}"].to_numpy(float) * (1 - pk) for w in ("pc", "pp") for c in conds]
    put("id.cond.n", int(pk.sum()), k=0)
    put("id.cond0.band", *_b(Dk, yk, band_cols(dk, pk)))
    put("id.cond0.rise", *_b(Dk, yk, rise_cols(dk, pk)))
    put("id.cond.band", *_b(Dk, yk, band_cols(dk, pk) + C))
    put("id.cond.rise", *_b(Dk, yk, rise_cols(dk, pk) + C))
    b, V, n = reg(Dk, yk, band_cols(dk, pk) + C)
    nb = len(band_cols(dk, pk))
    for i, (w, c) in enumerate([(w, c) for w in ("pc", "pp") for c in conds]):
        put(f"id.cond.{w}.{c}", b[nb + i], np.sqrt(V[nb + i, nb + i]))
    # do the industry conditions predict large losses on their own (without the software rise)?
    b, V, n = reg(Dk, yk, C + [dk * (1 - pk)])
    from numpy.linalg import pinv
    q = len(conds) * 2
    w_ = b[:q] @ pinv(V[:q, :q]) @ b[:q]
    put("id.cond.joint_chi2", w_, k=1)
    put("id.cond.joint_df", q, k=0)
    from scipy.stats import chi2
    put("id.cond.joint_p", float(chi2.sf(w_, q)), k=3)
    # (c) surprise vs trend part of the rise
    ok = D["sw_surp"].notna().to_numpy()
    Ds = D[ok].reset_index(drop=True)
    s_, tr_, ps, ys = Ds["sw_surp"].to_numpy(float), Ds["sw_trend"].to_numpy(float), post[ok], y[ok]
    put("id.surp.n", int(ps.sum()), k=0)
    put("id.surp.base_rise", *_b(Ds, ys, rise_cols(dx[ok], ps)))
    put("id.surp.rise", *_b(Ds, ys, rise_cols(s_, ps)))
    b, V, n = reg(Ds, ys, rise_cols(s_, ps) + rise_cols(tr_, ps))
    put("id.surp.joint_surp", b[0], np.sqrt(V[0, 0]), n=n)
    put("id.surp.joint_trend", b[3], np.sqrt(V[3, 3]), n=n)
    put("id.surp.corr", float(np.corrcoef(s_[ps == 1], dx[ok][ps == 1])[0, 1]), k=2)
    # (d) alternative exposures on one footing: top-share dummy vs all other windows, and per-SD rise slope
    share = float(((dx >= BIG) & (post == 1)).sum() / (post == 1).sum())
    put("id.alt.share", share * 100, k=1)
    for nm, col in [("nominal", "dx_sw"), ("real", "dx_real"), ("perhr", "dx_perhr")]:
        ok = D[col].notna().to_numpy() & np.isfinite(D[col].to_numpy(float))
        Dm = D[ok].reset_index(drop=True)
        xm, pm_, ym = Dm[col].to_numpy(float), post[ok], y[ok]
        cut = np.quantile(xm[pm_ == 1], 1 - share)
        big = ((xm >= cut) & (pm_ == 1)).astype(float)
        sd = xm[pm_ == 1].std()
        bb, V, n = reg(Dm, ym, [big, xm * (1 - pm_)])
        put(f"id.alt.{nm}.big", bb[0], np.sqrt(V[0, 0]), n=int(big.sum()))
        bb, V, n = reg(Dm, ym, rise_cols(xm / sd, pm_))
        put(f"id.alt.{nm}.sd", bb[0], np.sqrt(V[0, 0]), n=n)
        put(f"id.alt.{nm}.cut", cut, k=2)
        if nm != "nominal":
            both = ok & D["dx_sw"].notna().to_numpy()
            put(f"id.alt.{nm}.corr", float(np.corrcoef(D.loc[both, col], D.loc[both, "dx_sw"])[0, 1]), k=2)
            put(f"id.alt.{nm}.overlap", float(((xm >= cut) & (Dm["dx_sw"].to_numpy(float) >= BIG) & (pm_ == 1)).sum()
                                               / max(big.sum(), 1) * 100), k=0)
    flush("ident")


def _b(D, y, cols, i=0):
    b, V, n = reg(D, y, cols)
    return b[i], np.sqrt(V[i, i]), np.nan, n


# ------------------------------------------------------------------ inference
def reg_cl(D, y, cols, cl):
    k = len(cols)
    X = np.column_stack(cols).astype(float)
    Q = A._ctl_basis(D, "bea")
    M = lambda v: v - Q @ (Q.T @ v)
    b, V, n, _ = ex.ols_v(M(y), M(X), cl)
    V = V * (n - k) / (n - k - Q.shape[1])
    return b[:k], V[:k, :k], n


WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])


def wild_w(D, y, x, others, key, weights="rademacher", ind=None, Q0=None):
    """A.wild with a choice of weights (and optional cluster ids / basis); returns p."""
    Q0 = A._ctl_basis(D, "bea") if Q0 is None else Q0
    M0 = lambda v: v - Q0 @ (Q0.T @ v)
    O = M0(np.column_stack(list(others))) if len(others) else np.zeros((len(D), 0))
    Q = np.column_stack([Q0, A.rc.basis(O)]) if O.shape[1] else Q0
    yt, xt = y - Q @ (Q.T @ y), x - Q @ (Q.T @ x)
    sxx = xt @ xt
    b = xt @ yt / sxx
    ind = pd.factorize(tr.ind_key(D) if ind is None else ind)[0]
    G = ind.max() + 1
    order = np.argsort(ind, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(ind[order])) + 1]
    csum = lambda Z: np.add.reduceat(Z[order], starts, axis=0)
    t0 = abs(b) / np.sqrt((csum(xt * (yt - b * xt)) ** 2).sum() / sxx ** 2)
    xy, xx = csum(xt * yt), csum(xt * xt)
    Kmat = np.diag(xy) - csum(Q * xt[:, None]) @ csum(Q * yt[:, None]).T
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    vals = np.array([-1.0, 1.0]) if weights == "rademacher" else WEBB
    hits, done = 0, 0
    while done < A.NBOOT:
        nb = min(200, A.NBOOT - done)
        Wg = rng.choice(vals, (G, nb))
        bs = xy @ Wg / sxx
        sc = Kmat @ Wg - xx[:, None] * bs[None, :]
        ts = np.abs(bs) / np.sqrt((sc ** 2).sum(axis=0) / sxx ** 2)
        hits += int((ts >= t0).sum())
        done += nb
    return (hits + 1) / (A.NBOOT + 1)


def ci_invert(D, y, cols, key, est_b, se):
    """95% wild-bootstrap interval for the first column by test inversion (bisection on each side)."""
    keep, A.NBOOT = A.NBOOT, min(A.NBOOT, int(os.environ.get("NBOOT_GRID", 1999)))
    p = lambda b0: A.wild(D, y - b0 * cols[0], cols[0], cols[1:], f"{key}.ci")[0]
    out = []
    for sgn in (-1, 1):
        inside, outside = est_b, est_b + sgn * 6 * se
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


def infer_block(H):
    D, dx, post = base(H, "sw")
    y = A.yv(D, "loss30")
    pid = D["person_id"].to_numpy().astype(object)
    sec = sector(D).astype(object)
    for nm, cols in [("band", band_cols(dx, post)), ("rise", rise_cols(dx, post))]:
        b, V, n = reg(D, y, cols)
        put(f"inf.{nm}.base", b[0], np.sqrt(V[0, 0]), n=n)
        b2, V2, _ = reg_cl(D, y, cols, np.column_stack([pid, sec]))
        put(f"inf.{nm}.sector_cl", b2[0], np.sqrt(V2[0, 0]))
        put(f"inf.{nm}.n_sectors", len(set(sec)), k=0)
        p_sec = wild_w(D, y, cols[0], cols[1:], f"inf.{nm}.sec", ind=sec)
        put(f"inf.{nm}.sector_wild_p", p_sec, k=3)
        p_webb = wild_w(D, y, cols[0], cols[1:], f"inf.{nm}.webb", weights="webb")
        put(f"inf.{nm}.webb_p", p_webb, k=3)
        lo, hi = ci_invert(D, y, cols, f"inf.{nm}", b[0], np.sqrt(V[0, 0]))
        put(f"inf.{nm}.ci_lo", lo), put(f"inf.{nm}.ci_hi", hi)
        print("  infer", nm, flush=True)
    # industry-year panel: residualise on worker controls (age, education, occupation, state, union), average by cell
    W = A.controls(D, None)
    Z = np.column_stack([np.ones(len(D)), W])
    Qw = A.rc.basis(Z)
    yr = y - Qw @ (Qw.T @ y)
    cell = pd.Series(tr.ind_key(D)).astype(str) + "_" + D["t"].astype(str)
    G = pd.DataFrame({"cell": cell, "ind": tr.ind_key(D), "t": D["t"].to_numpy(), "y": yr, "dx": dx, "post": post})
    C = G.groupby("cell").agg(ind=("ind", "first"), t=("t", "first"), y=("y", "mean"), dx=("dx", "first"),
                              post=("post", "first"), n=("y", "size")).reset_index()
    sw_ = np.sqrt(C["n"].to_numpy(float))
    dxc, pc = C["dx"].to_numpy(float), C["post"].to_numpy(float)
    FE = np.column_stack([np.ones(len(C)), pd.get_dummies(C["ind"], drop_first=True, dtype=float).to_numpy(),
                          pd.get_dummies(C["t"], drop_first=True, dtype=float).to_numpy()]) * sw_[:, None]
    Qc = A.rc.basis(FE)
    put("inf.cell.n_cells", len(C), k=0)
    for nm, cols in [("band", band_cols(dxc, pc)), ("rise", rise_cols(dxc, pc))]:
        X = np.column_stack(cols) * sw_[:, None]
        yy = C["y"].to_numpy(float) * sw_
        M = lambda v: v - Qc @ (Qc.T @ v)
        b, V, n, _ = ex.ols_v(M(yy), M(X), C["ind"].to_numpy().astype(object))
        p = wild_w(C.assign(person_id=0), yy, X[:, 0], [X[:, j] for j in range(1, X.shape[1])], f"inf.cell.{nm}",
                   ind=C["ind"].to_numpy(), Q0=Qc)
        put(f"inf.cell.{nm}", b[0], np.sqrt(V[0, 0]), p, n)
    flush("infer")


# ------------------------------------------------------------------ leave one wave out
WAVES = {"dotcom": (1998, 2002), "late2010s": (2014, 2020)}


def wave_block(H):
    D, dx, post = base(H, "sw")
    y = A.yv(D, "loss30")
    t = D["t"].to_numpy()
    for nm, (a, z) in WAVES.items():
        inw = (t >= a) & (t <= z)
        put(f"wv.{nm}.n_big", int(((dx >= BIG) & inw).sum()), k=0)
        put(f"wv.{nm}.share_of_big", float(((dx >= BIG) & inw & (post == 1)).sum() / ((dx >= BIG) & (post == 1)).sum() * 100), k=0)
        for spec, f in [("band", band_cols), ("rise", rise_cols)]:
            Dr = D[~inw].reset_index(drop=True)
            br, Vr, _ = reg(Dr, y[~inw], f(dx[~inw], post[~inw]))
            Dw = D[inw].reset_index(drop=True)
            pw = post[inw]
            cols = f(dx[inw], pw)[:-1] if pw.min() == 1 else f(dx[inw], pw)
            bw, Vw, nw = reg(Dw, y[inw], cols)
            put(f"wv.{nm}.{spec}.rest", br[0], np.sqrt(Vr[0, 0]))
            put(f"wv.{nm}.{spec}.wave", bw[0], np.sqrt(Vw[0, 0]), n=nw)
            put(f"wv.{nm}.{spec}.diff", bw[0] - br[0], np.sqrt(Vw[0, 0] + Vr[0, 0]))
            if spec == "rise":
                xr = np.maximum(dx[inw], 0)
                put(f"wv.{nm}.pred_extra", br[0] * xr.mean(), k=2)
                put(f"wv.{nm}.obs_extra", bw[0] * xr.mean(), k=2)
    flush("wave")


# ------------------------------------------------------------------ variance proper
def mom_block(H):
    D, dx, post = base(H, "sw")
    g = D["g"].to_numpy(float)
    cols = rise_cols(dx, post)
    X = np.column_stack(cols)
    Q = A._ctl_basis(D, "bea")
    M = lambda v: v - Q @ (Q.T @ v)
    Xt = M(X)
    b = np.linalg.lstsq(Xt, M(g), rcond=None)[0]
    e = M(g) - Xt @ b                         # residual of the full regression
    for nm, yy in [("raw", g ** 2), ("centred", e ** 2)]:
        est(f"mm.{nm}", D, yy, cols, k=3, boot=True)
    flush("mom")


# ------------------------------------------------------------------ mutually exclusive sources of the extra losses
def decomp_block(H):
    pan = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "annual_hours", "self_employment", "fid", "survey_year",
                                         "role"], low_memory=False).drop_duplicates(["person_id", "year"]).set_index(["person_id", "year"])
    jr = pd.read_parquet(os.path.join(os.path.dirname(tr.PANEL), "psid_jobreasons_family_year.parquet")).set_index(["survey_year", "fid"])
    D, dx, post = base(H, "sw")
    pid, t = D["person_id"].to_numpy(), D["t"].to_numpy()
    row = lambda k: pan.reindex(pd.MultiIndex.from_arrays([pid, t + k]))
    r0, r2 = row(0), row(2)

    def fam(k, col):
        r = row(k)
        head = r["role"].astype(str).str.lower().str.startswith("head").to_numpy()
        v = jr[col].reindex(pd.MultiIndex.from_arrays([r["survey_year"].to_numpy(), r["fid"].to_numpy()])).to_numpy()
        return np.where(head, v, np.nan)
    ended = np.vstack([fam(k, "job_ended") for k in (0, 1, 2)])
    ten2 = fam(2, "tenure_years")
    seen = ~np.isnan(ended).all(axis=0) & ~np.isnan(ten2)
    se_ = np.isin(r0["self_employment"].to_numpy(), [2, 3]) | np.isin(r2["self_employment"].to_numpy(), [2, 3])
    moved = (np.nanmax(np.where(np.isnan(ended), 0, ended), axis=0) > 0) | (ten2 < 3)
    h0, h2 = r0["annual_hours"].to_numpy(float), r2["annual_hours"].to_numpy(float)
    dh = np.log(np.maximum(h2, 1)) - np.log(np.maximum(h0, 1))
    hcut = (dh <= -0.3) | (h2 < 100)
    l = D["loss30"].to_numpy(float)
    ok = seen & (h0 >= 100)
    cats = {"self": se_, "employer": ~se_ & moved, "hours": ~se_ & ~moved & hcut, "pay": ~se_ & ~moved & ~hcut}
    Dk, dk, pk, lk = D[ok].reset_index(drop=True), dx[ok], post[ok], l[ok]
    g4 = D["g4"].to_numpy(float)[ok]
    put("dc.n_post", int(pk.sum()), k=0)
    put("dc.rate", float(lk[pk == 1].mean() * 100), k=1)
    est("dc.all.band", Dk, lk * 100, band_cols(dk, pk), boot=True)
    est("dc.all.rise", Dk, lk * 100, rise_cols(dk, pk))
    for nm, c in cats.items():
        ck = c[ok].astype(float)
        put(f"dc.{nm}.rate", float((lk * ck)[pk == 1].mean() * 100), k=1)
        put(f"dc.{nm}.share_ord", float((lk * ck)[pk == 1].sum() / lk[pk == 1].sum() * 100), k=0)
        est(f"dc.{nm}.band", Dk, lk * ck * 100, band_cols(dk, pk))
        est(f"dc.{nm}.rise", Dk, lk * ck * 100, rise_cols(dk, pk))
    # hourly-pay losses that are gone two years later (reporting error or a one-off)
    pay = cats["pay"][ok]
    gone = pay & (lk == 1) & np.isfinite(g4) & (g4 > -0.1)
    okg = np.isfinite(g4)
    Dg = Dk[okg].reset_index(drop=True)
    est("dc.pay_gone.band", Dg, gone[okg] * 100.0, band_cols(dk[okg], pk[okg]))
    put("dc.pay_gone.rate", float(gone[okg & (pk == 1)].mean() * 100), k=1)
    put("dc.pay_gone.share_of_pay", float(gone[okg & (pk == 1)].sum() / max((pay & (lk == 1))[okg & (pk == 1)].sum(), 1) * 100), k=0)
    flush("decomp")


# ------------------------------------------------------------------ moment-matched shock size
CUTS = [20, 30, 50, 70, 100]


def _fit_mix(F0, mom, se, cuts, H_):
    """F0[h]: sorted counterfactual changes (log points); mom[(h, c)] effects on the loss shares (pp), mom[(h,'mean')]
    effect on the mean (log points). Fits pi and delta_h. Returns params, their SEs (Gauss-Newton), chi2 and df."""
    from scipy.optimize import least_squares
    keys = list(mom)
    m_ = np.array([mom[k] for k in keys])
    s_ = np.array([se[k] for k in keys])
    cdf = lambda h, v: np.searchsorted(F0[h], v, side="right") / len(F0[h])

    def pred(th):
        pi, dl = th[0], dict(zip(H_, th[1:]))
        out = []
        for h, c in keys:
            if c == "mean":
                out.append(-pi * dl[h])
            else:
                out.append(pi * (cdf(h, -c + dl[h]) - cdf(h, -c)) * 100)
        return np.array(out)
    best = None
    for p0 in (0.02, 0.05, 0.1):
        for d0 in (30, 60, 100):
            r = least_squares(lambda th: (pred(th) - m_) / s_, x0=[p0] + [d0] * len(H_),
                              bounds=([0] + [0] * len(H_), [0.6] + [300] * len(H_)), diff_step=1e-3)
            if best is None or r.cost < best.cost:
                best = r
    J = best.jac
    try:
        cov = np.linalg.pinv(J.T @ J)
        ses = np.sqrt(np.diag(cov))
    except Exception:
        ses = np.full(len(best.x), np.nan)
    return best.x, ses, 2 * best.cost, len(m_) - len(best.x), dict(zip(keys, pred(best.x)))


def mix_block(H):
    Hh, _ = RV.hh_frame(H)
    for unit, cols_h, cuts in [("own", {2: "g", 4: "g4", 6: "g6"}, CUTS), ("hh", {2: "gh", 4: "gh4", 6: "gh6"}, [20, 30, 50, 70])]:
        D, dx, post = base(Hh, "sw", list(cols_h.values()))
        bc = band_cols(dx, post)
        flat = (post == 1) & A.inband(dx, -0.03, 0.03)
        F0, mom, se = {}, {}, {}
        for h, c in cols_h.items():
            g = D[c].to_numpy(float) * 100
            F0[h] = np.sort(g[flat])
            for cut in cuts:
                b, V, n = reg(D, (g <= -cut).astype(float) * 100, bc)
                mom[(h, cut)], se[(h, cut)] = b[0], np.sqrt(V[0, 0])
                put(f"mx.{unit}.m.{h}.{cut}", b[0], np.sqrt(V[0, 0]))
            b, V, n = reg(D, g, bc)
            mom[(h, "mean")], se[(h, "mean")] = b[0], np.sqrt(V[0, 0])
            put(f"mx.{unit}.m.{h}.mean", b[0], np.sqrt(V[0, 0]), k=1)
        put(f"mx.{unit}.n", int(post.sum()), k=0)
        th, ses, chi, df, pr = _fit_mix(F0, mom, se, cuts, [2, 4, 6])
        put(f"mx.{unit}.pi", th[0] * 100, ses[0] * 100)
        for i, h in enumerate([2, 4, 6]):
            put(f"mx.{unit}.delta.{h}", th[1 + i], ses[1 + i], k=0)
        put(f"mx.{unit}.chi2", chi, k=1), put(f"mx.{unit}.df", df, k=0)
        from scipy.stats import chi2
        put(f"mx.{unit}.p_fit", float(chi2.sf(chi, df)), k=2)
        for (h, c), v in pr.items():
            put(f"mx.{unit}.fit.{h}.{c}", v)
        # 2-year moments only (the full own-earnings sample, not just the men seen at t+6)
        if unit == "own":
            D2, dx2, post2 = base(H, "sw")
            bc2 = band_cols(dx2, post2)
            g = D2["g"].to_numpy(float) * 100
            fl = (post2 == 1) & A.inband(dx2, -0.03, 0.03)
            F2 = {2: np.sort(g[fl])}
            m2, s2 = {}, {}
            for cut in cuts:
                b, V, n = reg(D2, (g <= -cut).astype(float) * 100, bc2)
                m2[(2, cut)], s2[(2, cut)] = b[0], np.sqrt(V[0, 0])
            b, V, n = reg(D2, g, bc2)
            m2[(2, "mean")], s2[(2, "mean")] = b[0], np.sqrt(V[0, 0])
            th2, ses2, chi2_, df2, _ = _fit_mix(F2, m2, s2, cuts, [2])
            put("mx.own2.pi", th2[0] * 100, ses2[0] * 100)
            put("mx.own2.delta.2", th2[1], ses2[1], k=0)
            put("mx.own2.chi2", chi2_, k=1), put("mx.own2.df", df2, k=0)
        print("  mix", unit, np.round(th, 3), round(chi, 1), flush=True)
    flush("mix")


def main():
    only = os.environ.get("ONLY", "")
    run = lambda k: not only or k in only.split(",")
    os.makedirs(A.DL, exist_ok=True)
    W, Gx, H = A.prepare_all(1)
    for nm, fn in [("ident", ident_block), ("infer", infer_block), ("wave", wave_block), ("mom", mom_block),
                   ("decomp", decomp_block), ("mix", mix_block)]:
        if run(nm):
            fn(H)
    RV.stamp("ai_review2.py")


if __name__ == "__main__":
    main()
