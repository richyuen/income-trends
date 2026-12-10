"""Rising technology intensity and earnings risk: the analyses behind the report "When technology intensity rises".

Question (Richard, 2026-12-04): AI adoption will raise industries' technology intensity. What happened to workers'
earnings risk in the past when their industry's technology intensity rose, and did the industry itself do well?

Design (revised 2026-12-04 after the quant review of the first version):
  exposure   the origin industry's change in software/sales (main) or R&D/sales (second) over the TWO YEARS BEFORE
             the earnings window, x(t) - x(t-2), in percentage points of sales. It is fixed before the earnings
             change y(t) -> y(t+2). (The first version used the four-year change x(t+2) - x(t-2), which overlaps
             the window; its own timing table showed that only the pre-window half mattered.)
  main spec  rises and falls enter separately, from 1990; changes before 1990 have their own slope:
             y = b_rise * max(dx,0) * post + b_fall * min(dx,0) * post + b_pre * dx * pre + dummies.
             Every "per 1-point rise" in the report is b_rise. The "any change" slope (dx * post) is reported once.
  dummies    BEA industry, year, five-year age band, education group. SEs clustered two ways (person, industry).
  inference  wild cluster bootstrap by industry (Rademacher, null imposed, 9,999 draws, one seed per test taken
             from the test's name, so a p-value does not depend on which other tests were run).

All estimates go to one long table, tech_risk/output/ai_est_<block>.csv (key, coef, se, p_wild, n, mean_y, k =
decimals), plus a few list tables (ai_leverage.csv, ai_bandcomp.csv, ai_bea_*.csv, ai_industry_panel.csv).
build_ai_report.py reads them; every number on the page is a key in these tables.

Usage: python3 -I tech_risk/scripts/ai_changes.py [PANEL_CSV]     (about 25 minutes; most of it is the bootstrap)
       ONLY=main,dose python3 -I ...     blocks: bea, main, dose, lev, checks, persist, who, hours, timing, rif, pt,
                                         size, alt, women, extra, level, industry, scenario
       NBOOT=999 for a quick run.
"""
import os
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extensions as ex  # noqa: E402
import intensity_changes as ic  # noqa: E402
import review_checks as rc  # noqa: E402
import tech_risk as tr  # noqa: E402

SPLIT = 1990
MEAS = ["sw", "rdgo"]
OUTC = {"loss30": 100, "gain30": 100, "g_ann": 1, "sq": 1, "drop_half": 100, "exit": 100, "switched": 100}
DEC = {"sq": 3}
# bands of the two-year change (percentage points of sales); the middle band is the reference
BANDS = [(-99, -0.1, "fall10"), (-0.1, -0.03, "fall03"), (-0.03, 0.03, "ref"), (0.03, 0.1, "rise03"),
         (0.1, 0.3, "rise10"), (0.3, 99, "rise30")]
BIG = 0.3


def inband(dx, lo, hi):
    """Band membership with one convention everywhere: lo <= dx < hi, so the large-rise band is "0.3 or more" (as
    dx >= BIG elsewhere). No window lies exactly on a cut-off, so this matches the earlier (lo, hi] coding."""
    return (dx >= lo) & (dx < hi)
NBOOT = int(os.environ.get("NBOOT", 9999))
BEA = os.path.join(os.path.dirname(tr.TECH), "bea_tech_intensity.csv")
KLEMS_URL = "https://www.bea.gov/sites/default/files/2020-11/KLEMS-Research-Tables-Underlying-Data_0.xlsx"
ILPA_URL = "https://www.bea.gov/sites/default/files/2026-04/BEA-BLS-industry-level-production-account-1997-2024.xlsx"
DL = os.environ.get("BEA_DL", "/tmp/bea_dl")

EST = []


def put(key, coef, se=np.nan, p=np.nan, n=np.nan, mean=np.nan, k=2):
    EST.append(dict(key=key, coef=coef, se=se, p_wild=p, n=n, mean_y=mean, k=k))


def flush(block):
    global EST
    pd.DataFrame(EST).to_csv(os.path.join(tr.OUT, f"ai_est_{block}.csv"), index=False, float_format="%.6g")
    print("wrote", f"ai_est_{block}.csv", len(EST), flush=True)
    EST = []
    _provenance(block)


def _provenance(block):
    """Record, per estimate block, when it was written, by which script and commit, and with what settings
    (output/ai_blocks.json). build_ai_report.py uses it to refuse a build whose derived blocks are older than the
    blocks they read (DEPS there)."""
    import datetime
    import json
    f = os.path.join(tr.OUT, "ai_blocks.json")
    d = json.load(open(f)) if os.path.exists(f) else {}
    root = os.path.dirname(os.path.dirname(HERE))
    commit = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    d[block] = dict(at=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    script=os.path.basename(sys.argv[0]), commit=commit, nboot=NBOOT,
                    worker_controls=WORKER, panel=os.path.basename(tr.PANEL))
    json.dump(d, open(f, "w"), indent=1, sort_keys=True)


def out(rows, name):
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, name), index=False, float_format="%.6g")
    print("wrote", name, flush=True)


WORKER = os.environ.get("AI_WORKER", "1") == "1"      # worker controls (occupation, union coverage, state) on PSID data
WCOLS = ("occ_cell", "state_ctl", "union_ctl")


def controls(D, fe="bea"):
    """Industry, year, age-band and education dummies (ex.controls) plus, on PSID windows and when WORKER is on, the
    worker controls measured at t-2: a dummy for each occupation code within its Census coding vintage, a dummy for
    each state of residence (a missing value is its own category) and the union coverage of the origin industry (0
    plus a missing dummy where unknown)."""
    C = ex.controls(D, fe)
    if not WORKER or not all(c in D for c in WCOLS):
        return C
    dum = lambda c: pd.get_dummies(D[c], drop_first=True, dummy_na=True, dtype=np.float32).to_numpy()
    u = D["union_ctl"].to_numpy(float)
    return np.column_stack([C, dum("occ_cell"), dum("state_ctl"), np.nan_to_num(u), np.isnan(u).astype(float)])


def add_worker_cols(D, pan, st, un):
    """Attach the worker controls (measured at the interview row t-2) to a window frame."""
    key = pd.Series(list(zip(D["person_id"], D["t"] - 2)), index=D.index)
    occ = key.map(pan["occupation_code"])
    vint = key.map(pan["occupation_vintage"]).astype(str)
    D["occ_cell"] = (vint + ":" + occ.astype("Int64").astype(str)).where(occ.notna())
    fk = pd.Series(list(zip(key.map(pan["survey_year"]), key.map(pan["fid"]))), index=D.index)
    D["state_ctl"] = fk.map(st)
    yr = (D["t"] - 2).clip(lower=1983)
    D["union_ctl"] = pd.Series(list(zip(D["bea_code_m2"], yr)), index=D.index).map(un).astype(float)


_QC = {}


def _ctl_basis(D, fe):
    """Orthonormal basis of [1, controls(D, fe)], cached by sample (the worker dummies make this the costly step)."""
    import hashlib
    h = hashlib.sha1()
    for c in ("person_id", "t", "bea_code_m2"):
        h.update(pd.util.hash_pandas_object(D[c], index=False).to_numpy().tobytes())
    key = (fe, len(D), WORKER, h.hexdigest())
    if key not in _QC:
        if len(_QC) >= 3:
            _QC.pop(next(iter(_QC)))
        _QC[key] = rc.basis(np.column_stack([np.ones(len(D)), controls(D, fe)]))
    return _QC[key]


def reg(D, y, cols, fe="bea"):
    """OLS of y on cols + industry, year, age and education dummies (+ worker controls, see controls); two-way
    clustered. The dummies are partialled out first (Frisch-Waugh-Lovell): same coefficients and sandwich as the full
    regression, with the small-sample factor set for the full number of regressors. Returns b, V (cols), n."""
    k = len(cols)
    X = np.column_stack(cols).astype(float)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if not ok.all():
        D, y, X = D[ok].reset_index(drop=True), y[ok], X[ok]
    Q = _ctl_basis(D, fe)
    M = lambda v: v - Q @ (Q.T @ v)
    yt, Xt = M(y), M(X)
    b, V, n, _ = ex.ols_v(yt, Xt, tr.clusters(D))
    V = V * (n - k) / (n - k - Q.shape[1])
    return b[:k], V[:k, :k], n


def wild(D, y, x, others, key, fe="bea"):
    """Coefficient of x with the other regressors and dummies partialled out; wild cluster bootstrap-t by origin
    industry with the null imposed (NBOOT draws, seed from the key). Returns p, the industry-clustered SE and each
    industry's share of the identifying variation (the squared residualised regressor). The bootstrap works on
    industry sums: with weights constant within an industry every draw's score is a small matrix product."""
    Q0 = _ctl_basis(D, fe)
    M0 = lambda v: v - Q0 @ (Q0.T @ v)
    O = M0(np.column_stack(list(others))) if len(others) else np.zeros((len(D), 0))
    Q = np.column_stack([Q0, rc.basis(O)]) if O.shape[1] else Q0
    yt, xt = y - Q @ (Q.T @ y), x - Q @ (Q.T @ x)
    sxx = xt @ xt
    b = xt @ yt / sxx
    ind = pd.factorize(tr.ind_key(D))[0]
    G, n = ind.max() + 1, len(D)
    order = np.argsort(ind, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(ind[order])) + 1]
    csum = lambda A: np.add.reduceat(A[order], starts, axis=0)          # sums within industry
    v_i = (csum(xt * (yt - b * xt)) ** 2).sum() / sxx ** 2
    t0 = abs(b) / np.sqrt(v_i)
    # bootstrap y* = yt * w_g (null imposed: yt is the residual without x); residualise on Q and regress on xt
    xy, xx = csum(xt * yt), csum(xt * xt)
    Agq = csum(Q * yt[:, None])                 # G x q: industry sums of Q * yt
    Pgq = csum(Q * xt[:, None])                 # G x q: industry sums of Q * xt
    Kmat = np.diag(xy) - Pgq @ Agq.T            # score of draw = Kmat @ w - xx * b*
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    hits, done = 0, 0
    while done < NBOOT:
        nb = min(200, NBOOT - done)
        Wg = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), (G, nb)).astype(float)
        bs = xy @ Wg / sxx
        sc = Kmat @ Wg - xx[:, None] * bs[None, :]
        ts = np.abs(bs) / np.sqrt((sc ** 2).sum(axis=0) / sxx ** 2)
        hits += int((ts >= t0).sum())
        done += nb
    share = pd.Series(xt ** 2).groupby(tr.ind_key(D)).sum() / sxx
    return (hits + 1) / (NBOOT + 1), np.sqrt(v_i), share.sort_values(ascending=False)


def rise_cols(dx, post):
    return [np.maximum(dx, 0) * post, np.minimum(dx, 0) * post, dx * (1 - post)]


def any_cols(dx, post):
    return [dx * post, dx * (1 - post)]


def base(D0, m, extra=()):
    D = D0[D0[[f"dx_{m}", *extra]].notna().all(axis=1)].reset_index(drop=True)
    return D, D[f"dx_{m}"].to_numpy(float), (D["t"] >= SPLIT).to_numpy(float)


def est(key, D, y, cols, i=0, k=2, boot=False, extra=()):
    """Run one regression and store coefficient i under key; with boot, add its wild bootstrap p."""
    cols = list(cols) + list(extra)
    b, V, n = reg(D, y, cols)
    p = np.nan
    if boot:
        p, _, _ = wild(D, y, cols[i], [c for j, c in enumerate(cols) if j != i], key)
    put(key, b[i], np.sqrt(V[i, i]), p, n, float(np.nanmean(y[(D["t"] >= SPLIT).to_numpy()])), k)
    return b, V


# ------------------------------------------------------------------ data
def extend(W, Gx, H):
    S, P = ic.series()
    H, Gx = ic.attach(H, S), ic.attach(Gx, S)
    pan = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "annual_hours", "person_weight", "occupation_code",
                                         "occupation_vintage"], low_memory=False).set_index(["person_id", "year"])
    r = W.set_index(["person_id", "year"])["r"]
    d = pd.read_csv(BEA)
    d["grp"] = d["go_group"].fillna(d["bea_code"]).astype(str)
    swg = d.groupby(["grp", "year"])["sw_inv"].transform("sum")
    d["s"] = np.where(d["go"].notna(), d["sw_inv"], swg)
    d["gg"] = np.where(d["go"].notna(), d["go"], d["go_den"])
    sg = d.set_index(["bea_code", "year"])[["s", "gg"]]
    lag = sg.copy()
    lag.index = pd.MultiIndex.from_arrays([lag.index.get_level_values(0), lag.index.get_level_values(1) + 2])
    lag = lag.reindex(sg.index)
    # parts of the two-year change in software/sales ending in each year, per BEA industry (then mixed industries)
    parts = tr.add_mix_series(pd.DataFrame({"num": (sg["s"] - lag["s"]) / sg["gg"] * 100,
                                            "den": (lag["s"] / sg["gg"] - lag["s"] / lag["gg"]) * 100}))
    for D in (H, Gx):
        ind = D["bea_code_m2"]
        at = lambda ser, k: pd.Series(list(zip(ind, D["t"] + k)), index=D.index).map(ser)
        for m in ["sw", "rdgo", "rd", "ict"]:
            D[f"dx_{m}"] = D[f"{m}_L0"]                      # the exposure: x(t) - x(t-2)
        D["dlgo2"] = (at(P["lgo"], 0) - at(P["lgo"], -2)) * 100  # sales growth over the same two years, log points
        D["sw_num"], D["sw_den"] = at(parts["num"], 0), at(parts["den"], 0)   # spending part, sales part
        D["sw_lvl"] = at(S["sw"], -2)
        D["exit"] = (~D["ok_p2"].fillna(False).astype(bool)).astype(float).where(D["drop_half"].notna()) \
            if "drop_half" in D else np.nan
        pm = lambda c, k: pd.Series(list(zip(D["person_id"], D["t"] + k)), index=D.index).map(pan[c])
        D["wt"] = pm("person_weight", 0)
        D["hrs0"] = pm("annual_hours", 0)
        oc, vt = pm("occupation_code", -2), pm("occupation_vintage", -2)
        cler = np.where(vt.astype(str).str.startswith("census1970"), oc.between(301, 395),
                        np.where(vt == "census2000_3d", oc.between(500, 593), oc.between(5000, 5940)))
        D["clerical"] = pd.Series(cler, index=D.index).astype(float).where(oc.notna() & (oc > 0))
        rr = lambda k: pd.Series(list(zip(D["person_id"], D["t"] + k)), index=D.index).map(r)
        avg = (D["r_m2"] + rr(-4)) / 2                       # relative earnings averaged over t-2 and t-4
        D["earn3"] = avg.groupby(D["t"]).transform(lambda v: pd.qcut(v, 3, labels=["bottom", "middle", "top"]).astype(object)
                                                  if v.notna().sum() >= 30 else np.nan)
    pw = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "occupation_code", "occupation_vintage", "fid", "survey_year"],
                     low_memory=False).set_index(["person_id", "year"])
    fam = pd.read_parquet(os.path.join(os.path.dirname(tr.PANEL), "psid_family_year.parquet"), columns=["year", "fid", "state_fips"])
    st = fam.dropna().drop_duplicates(["year", "fid"]).set_index(["year", "fid"])["state_fips"]
    un = pd.read_csv(os.path.join(tr.OUT, "union_density_bea.csv")).set_index(["bea_code", "year"])["union_cov"]
    for D in (H, Gx):
        add_worker_cols(D, pw, st, un)
    rr = lambda k: pd.Series(list(zip(H["person_id"], H["t"] + k)), index=H.index).map(r)
    H["d1a"], H["d2a"] = H["r_0"] - rr(-1), rr(1) - H["r_0"]
    H["switched"] = (H["switch"] == "switcher").astype(float).where(H["switch"].notna())
    H["g4"], H["g6"], H["pre"] = rr(4) - H["r_0"], rr(6) - H["r_0"], H["r_m2"] - rr(-4)
    for c, s in [("g4", "loss30_4"), ("g6", "loss30_6"), ("pre", "pre_loss30")]:
        H[s] = (H[c] <= -0.3).astype(float).where(H[c].notna())
    for c, yrs in [("g", 2), ("g4", 4), ("g6", 6), ("pre", 2)]:
        H[c + "_ann"] = H[c] / yrs * 100
    return W, Gx, H


def prepare_all(sex=1):
    if sex == 1:
        W, Gx, H = ex.prepare()
    else:
        orig = tr.load
        tr.load = lambda s: orig(2)
        try:
            W, Gx, H = ex.prepare()
        finally:
            tr.load = orig
    return extend(W, Gx, H)


def data_for(oc, H, Gx):
    return Gx if oc in ("drop_half", "exit") else H


def yv(D, oc):
    return D[oc].to_numpy(float) * OUTC.get(oc, 1)


TITLES = None


def title(code):
    global TITLES
    if TITLES is None:
        TITLES = pd.read_csv(tr.TECH, usecols=["bea_code", "bea_title"]).drop_duplicates("bea_code").set_index("bea_code")["bea_title"]
    return TITLES.get(code, code)


# ------------------------------------------------------------------ BEA descriptives
def bea_block(H):
    d = pd.read_csv(BEA)
    d = d[~d["bea_code"].str.endswith("X")].copy()
    S, _ = ic.series()
    rows = []
    for y, D in d[d["year"] >= 1963].groupby("year"):
        gd = D.drop_duplicates("go_group")["go_den"].sum()
        rows.append(dict(year=int(y), sw_go=D["sw_inv"].sum() / gd * 100,
                         rd_go=D.drop_duplicates("go_group")["rd_go_num"].sum() / gd * 100))
    out(rows, "ai_bea_trend.csv")
    x = S.reset_index()
    x = x[~x["bea_code"].str.endswith("X") & ~x["bea_code"].isin(tr.MAIN)]
    g = d.set_index(["bea_code", "year"])["go_den"]
    x["go"] = pd.Series(list(zip(x["bea_code"], x["year"])), index=x.index).map(g)
    x = x.sort_values(["bea_code", "year"])
    rows = []
    for m in MEAS:
        x["c2"] = x[m] - x.groupby("bea_code")[m].shift(2)
        for y, D in x[x["year"] >= 1965].groupby("year"):
            D = D[D["c2"].notna() & D["go"].notna()]
            if len(D) < 20:
                continue
            w, c = D["go"] / D["go"].sum(), D["c2"]
            rows.append(dict(measure=m, end_year=int(y), n_ind=len(D), mean_change=(w * c).sum(),
                             share_big=(w * (c >= BIG)).sum(), share_rise05=(w * (c >= 0.5)).sum(),
                             share_fall=(w * (c < 0)).sum()))
    out(rows, "ai_bea_changes.csv")
    men = H[H["t"].between(2016, 2020) & H["bea_code_m2"].notna()]["bea_code_m2"].value_counts(normalize=True)
    hist = H[(H["t"] >= SPLIT) & H["dx_sw"].notna()]["dx_sw"].to_numpy()
    rows = []
    for code in sorted(set(S.index.get_level_values(0))):
        if code not in men.index:
            continue
        v = lambda m, y: S[m].get((code, y), np.nan)
        rows.append(dict(bea_code=code, bea_title=title(code), men_share=men.get(code, 0.0),
                         sw_2021=v("sw", 2021), sw_2023=v("sw", 2023), sw_2025=v("sw", 2025),
                         sw_c_2019_21=v("sw", 2021) - v("sw", 2019), sw_c_2021_23=v("sw", 2023) - v("sw", 2021),
                         sw_c_2023_25=v("sw", 2025) - v("sw", 2023),
                         sw_c_2023_25_pct=(hist < v("sw", 2025) - v("sw", 2023)).mean() * 100))
    out(rows, "ai_bea_recent.csv")
    put("men.big.hist", (hist >= BIG).mean() * 100, k=0)


# ------------------------------------------------------------------ stages 1-3: main estimates
def main_block(H, Gx):
    for m in MEAS:
        for oc in OUTC:
            D, dx, post = base(data_for(oc, H, Gx), m, ["dlgo2"])
            y, k = yv(D, oc), DEC.get(oc, 2)
            b, V = est(f"{m}.{oc}.rise", D, y, rise_cols(dx, post), k=k, boot=oc != "switched")
            put(f"{m}.{oc}.fall", b[1], np.sqrt(V[1, 1]), k=k)
            put(f"{m}.{oc}.rmf", b[0] - b[1], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]), k=k)
            b, V = est(f"{m}.{oc}.any", D, y, any_cols(dx, post), k=k, boot=(oc == "loss30"))
            put(f"{m}.{oc}.pre", b[1], np.sqrt(V[1, 1]), k=k)
            put(f"{m}.{oc}.eradiff", b[0] - b[1], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]), k=k)
            go = D["dlgo2"].to_numpy(float)
            est(f"{m}.{oc}.rise_sales", D, y, rise_cols(dx, post), k=k, extra=[go * post / 10, go * (1 - post) / 10])
            if oc == "loss30":
                b, V, n = reg(D, y, [dx])
                put(f"{m}.{oc}.pooled", b[0], np.sqrt(V[0, 0]), n=n)
            print("  main", m, oc, flush=True)
        D, dx, post = base(H, m)
        p = dx[post == 1]
        put(f"{m}.sd", p.std())
        put(f"{m}.mean_rise", p[p > 0].mean())
        put(f"{m}.share_rising", (p > 0).mean() * 100, k=0)
        put(f"{m}.share_1pt", (p >= 1).mean() * 100, k=1)
        put(f"{m}.n_all", len(D), k=0)
        put(f"{m}.n_post", int(post.sum()), k=0)
    flush("main")


def dose_block(H, Gx):
    for m in MEAS:
        for oc in ["loss30", "gain30", "g_ann", "drop_half"]:
            D, dx, post = base(data_for(oc, H, Gx), m)
            y = yv(D, oc)
            cols, names = [], []
            for lo, hi, nm in BANDS:
                if nm != "ref":
                    cols.append(inband(dx, lo, hi).astype(float) * post)
                    names.append(nm)
            b, V, n = reg(D, y, cols + [dx * (1 - post)])
            for i, nm in enumerate(names):
                p = np.nan
                if nm == "rise30" and oc == "loss30":
                    p, _, _ = wild(D, y, cols[i], cols[:i] + cols[i + 1:] + [dx * (1 - post)], f"{m}.{oc}.band.{nm}")
                put(f"{m}.{oc}.band.{nm}", b[i], np.sqrt(V[i, i]), p, n)
            for lo, hi, nm in BANDS:
                sel = (post == 1) & inband(dx, lo, hi)
                put(f"{m}.{oc}.band.{nm}.n", int(sel.sum()), k=0)
                put(f"{m}.{oc}.band.{nm}.chg", float(dx[sel].mean()))
                put(f"{m}.{oc}.band.{nm}.rate", float(np.nanmean(y[sel])), k=1)
        # other cut-offs for "a large rise": dummy for a rise of c or more against all other windows from 1990
        D, dx, post = base(H, m)
        y = yv(D, "loss30")
        for c in (0.2, 0.25, 0.3, 0.4, 0.5):
            big = ((dx >= c) & (post == 1)).astype(float)
            b, V, n = reg(D, y, [big, dx * (1 - post)])
            put(f"{m}.cut.{int(c * 100)}", b[0], np.sqrt(V[0, 0]), n=int(big.sum()), mean=float(dx[big == 1].mean()))
        print("  dose", m, flush=True)
    flush("dose")


def lev_block(H):
    """Which industries and years the main estimate rests on (finding 5 of the review)."""
    lev, comp = [], []
    for m in MEAS:
        D, dx, post = base(H, m)
        y, key, t = yv(D, "loss30"), tr.ind_key(D), D["t"].to_numpy()
        cols = rise_cols(dx, post)
        _, _, share = wild(D, y, cols[0], cols[1:], f"{m}.lev")
        put(f"{m}.effn", 1 / (share ** 2).sum(), k=0)
        put(f"{m}.top3share", share.head(3).sum() * 100, k=0)
        big = (post == 1) & (dx >= BIG)
        bshare = pd.Series(key[big]).value_counts(normalize=True)
        for rk, (code, sh) in enumerate(share.head(10).items(), 1):
            sel = (key == code) & (post == 1)
            lev.append(dict(measure=m, rank=rk, bea_code=code, bea_title=title(code), share=sh, n_post=int(sel.sum()),
                            sd_dx=float(dx[sel].std()), band_share=float(bshare.get(code, 0.0))))
        for rk, (code, sh) in enumerate(bshare.head(10).items(), 1):
            sel = (key == code) & (post == 1)
            comp.append(dict(measure=m, kind="industry", rank=rk, label=title(code), bea_code=code, share=sh,
                             n_post=int(sel.sum()), var_share=float(share.get(code, 0.0))))
        for yr, sh in pd.Series(t[big]).value_counts(normalize=True).sort_index().items():
            comp.append(dict(measure=m, kind="year", rank=0, label=str(int(yr)), bea_code="", share=sh))
        put(f"{m}.band.n_ind", len(set(key[big])), k=0)
        put(f"{m}.band.n_indyears", len(set(zip(key[big], t[big]))), k=0)
        top3 = list(share.index[:3])
        lev.append(dict(measure=m, rank=0, bea_code=";".join(top3), bea_title="top3", share=share.head(3).sum()))
        # without the three most influential industries, each outcome
        for oc in ["loss30", "gain30", "g_ann", "sq"]:
            keep = ~np.isin(key, top3)
            Dk = D[keep].reset_index(drop=True)
            est(f"{m}.{oc}.rise.notop3", Dk, yv(Dk, oc), rise_cols(dx[keep], post[keep]), k=DEC.get(oc, 2))
        bs = []
        for code in share.index[:25]:
            keep = key != code
            Dk = D[keep].reset_index(drop=True)
            b, V, n = reg(Dk, y[keep], rise_cols(dx[keep], post[keep]))
            bs.append(b[0])
        put(f"{m}.loo.lo", min(bs)), put(f"{m}.loo.hi", max(bs))
        bs = []
        for yr in sorted(set(t[post == 1])):
            keep = t != yr
            Dk = D[keep].reset_index(drop=True)
            b, V, n = reg(Dk, y[keep], rise_cols(dx[keep], post[keep]))
            bs.append(b[0])
        put(f"{m}.loy.lo", min(bs)), put(f"{m}.loy.hi", max(bs))
        print("  lev", m, flush=True)
    out(lev, "ai_leverage.csv")
    out(comp, "ai_bandcomp.csv")
    flush("lev")


def checks_block(H):
    """Every check of the main software estimate (rise slope, large losses), one row each."""
    m = "sw"
    D, dx, post = base(H, m)
    y, key, t = yv(D, "loss30"), tr.ind_key(D), D["t"].to_numpy()

    def sub(name, keep):
        Dk = D[keep].reset_index(drop=True)
        est(f"chk.{name}", Dk, y[keep], rise_cols(dx[keep], post[keep]))
    dot, cri = np.isin(t, [1998, 2000, 2002]), np.isin(t, [2006, 2008])
    fin = np.array([k.startswith("52") for k in key])
    inf = np.array([k.startswith("51") for k in key])
    sub("nodot", ~dot), sub("nocrisis", ~cri), sub("noboth", ~(dot | cri))
    sub("nofin", ~fin), sub("nofininfo", ~(fin | inf)), sub("noeduadmin", ~np.isin(key, ["6100", "6100X", "5610"]))
    # sector-by-year dummies
    sec = pd.Series(key).str[:2].replace(
        {"31": "mfg", "32": "mfg", "33": "mfg", "42": "trade", "44": "trade", "45": "trade", "48": "transp", "49": "transp",
         "11": "res", "21": "res", "22": "res", "23": "constr", "51": "info", "52": "fin", "53": "fin", "54": "prof",
         "55": "prof", "56": "prof", "61": "edhealth", "62": "edhealth", "71": "leis", "72": "leis", "81": "leis"})
    SY = pd.get_dummies(sec + "_" + pd.Series(t).astype(str), drop_first=True).to_numpy(float)
    est("chk.sectoryear", D, y, rise_cols(dx, post), extra=[SY[:, j] for j in range(SY.shape[1])])
    put("chk.n_sectors", sec.nunique(), k=0)
    del SY
    # the two halves of the period
    for a, z, nm in [(1990, 2005, "h1"), (2006, 2022, "h2")]:
        pe = ((t >= a) & (t <= z)).astype(float)
        est(f"chk.{nm}", D, y, rise_cols(dx, pe), extra=[dx * (post - pe)])
    for yr in (1985, 1995, 2000):
        est(f"chk.split{yr}", D, y, rise_cols(dx, (t >= yr).astype(float)))
    # spending part and sales part of the change
    Dk = D[D[["sw_num", "sw_den"]].notna().all(axis=1)].reset_index(drop=True)
    dk, pk = Dk["dx_sw"].to_numpy(float), (Dk["t"] >= SPLIT).to_numpy(float)
    b, V, n = reg(Dk, yv(Dk, "loss30"), [Dk["sw_num"].to_numpy(float) * pk, Dk["sw_den"].to_numpy(float) * pk, dk * (1 - pk)])
    put("chk.num", b[0], np.sqrt(V[0, 0]), n=n), put("chk.den", b[1], np.sqrt(V[1, 1]), n=n)
    # worker controls
    Dk, dk, pk = base(H, m, ["r_m2", "d1"])
    hist = [Dk["r_m2"].to_numpy(float), Dk["r_m2"].to_numpy(float) ** 2, Dk["d1"].to_numpy(float)]
    est("chk.hist", Dk, yv(Dk, "loss30"), rise_cols(dk, pk), extra=hist)
    for oc in ["loss30", "g_ann", "gain30"]:
        yy = yv(D, oc)
        C = np.column_stack(rise_cols(dx, post) + [controls(D, "bea")])
        pid = pd.factorize(D["person_id"])[0]
        multi = np.bincount(pid)[pid] > 1
        Dm = D[multi].reset_index(drop=True)
        gi = pd.factorize(Dm["person_id"])[0]
        bb, V, n, _ = ex.ols_v(ex.demean(yy[multi][:, None], gi)[:, 0], ex.demean(C[multi], gi), tr.clusters(Dm))
        put(f"chk.pfe.{oc}", bb[0], np.sqrt(V[0, 0]), n=n)
    # sample weights
    w = D["wt"].to_numpy(float)
    ok = np.isfinite(w) & (w > 0)
    Dk = D[ok].reset_index(drop=True)
    sw_ = np.sqrt(w[ok] / w[ok].mean())
    X = np.column_stack(rise_cols(dx[ok], post[ok]) + [np.ones(ok.sum()), controls(Dk, "bea")]) * sw_[:, None]
    bb, V, n, _ = ex.ols_v(y[ok] * sw_, X, tr.clusters(Dk))
    put("chk.weighted", bb[0], np.sqrt(V[0, 0]), n=n)
    # other timings of the change (one at a time, rise slope) and the original four-year change
    for col, nm in [("sw_L2", "lag"), ("sw_D", "during"), ("sw_F", "after"), ("sw_c4", "four"), ("sw_lag4", "lag4"),
                    ("sw_pre4", "pre4"), ("sw_pre6", "pre6")]:
        if col == "sw_pre4":                                 # longer changes that still end before the window
            H[col] = H["sw_L0"] + H["sw_L2"]                 # x(t) - x(t-4)
        elif col == "sw_pre6":
            H[col] = H["sw_L0"] + H["sw_lag4"]               # x(t) - x(t-6)
        elif col not in H:
            S, _ = ic.series()
            a = pd.Series(list(zip(H["bea_code_m2"], H["t"] - 2)), index=H.index).map(S["sw"])
            b_ = pd.Series(list(zip(H["bea_code_m2"], H["t"] - 6)), index=H.index).map(S["sw"])
            H[col] = a - b_
        Dk = H[H[col].notna()].reset_index(drop=True)
        xk, pk = Dk[col].to_numpy(float), (Dk["t"] >= SPLIT).to_numpy(float)
        est(f"chk.{nm}", Dk, yv(Dk, "loss30"), rise_cols(xk, pk), boot=nm in ("four", "pre4", "pre6"))
    flush("checks")


def persist_block(H):
    for m in MEAS:
        for oc in ["pre_loss30", "loss30", "loss30_4", "loss30_6", "pre_ann", "g_ann", "g4_ann", "g6_ann"]:
            D, dx, post = base(H, m, [oc])
            y = D[oc].to_numpy(float) * (100 if "loss" in oc else 1)
            est(f"{m}.per.{oc}", D, y, rise_cols(dx, post), boot=(oc == "pre_loss30" and m == "sw"))
        # the same men followed to t+6: lasting and recovered losses
        D, dx, post = base(H, m, ["g4", "g6"])
        l2, l4, l6 = [D[c].to_numpy(float) for c in ["loss30", "loss30_4", "loss30_6"]]
        for nm, yy in [("l2", l2), ("l4", l4), ("l6", l6), ("last6", l2 * l6), ("rec6", l2 * (1 - l6)), ("new6", (1 - l2) * l6),
                       ("last4", l2 * l4), ("rec4", l2 * (1 - l4))]:
            est(f"{m}.same.{nm}", D, yy * 100, rise_cols(dx, post), boot=(nm in ("l2", "last6", "rec6") and m == "sw"))
        put(f"{m}.same.lastshare", (l2 * l6)[post == 1].sum() / l2[post == 1].sum() * 100, k=0)
        D, dx, post = base(H, m)
        est(f"{m}.per.observed6", D, D["g6"].notna().to_numpy(float) * 100, rise_cols(dx, post))
        print("  persist", m, flush=True)
    flush("persist")


def who_block(H, Gx):
    H = H.assign(level=H["bin_rdgo_m2"].where(H["bin_rdgo_m2"].isin(tr.BINS)))
    Gx = Gx.assign(level=Gx["bin_rdgo_m2"].where(Gx["bin_rdgo_m2"].isin(tr.BINS)))
    for m in MEAS:
        for oc in ["loss30", "gain30", "g_ann", "drop_half", "exit"]:
            for dim in ["earn3", "earn_grp", "college", "age_grp", "switch", "level"]:
                if dim == "switch" and oc in ("drop_half", "exit"):
                    continue
                D0 = data_for(oc, H, Gx)
                D, dx, post = base(D0[D0[dim].notna()], m)
                y, g = yv(D, oc), D[dim].astype(str)
                lv = sorted(g.unique())
                rise = np.maximum(dx, 0) * post
                cols = [rise * (g == v).to_numpy(float) for v in lv]
                rest = [np.minimum(dx, 0) * post, dx * (1 - post)]
                b, V, n = reg(D, y, cols + rest)
                for i, v in enumerate(lv):
                    sel = (g == v).to_numpy() & (post == 1)
                    p = np.nan
                    if m == "sw" and dim == "earn3" and oc in ("loss30", "gain30") and v in ("bottom", "top"):
                        p, _, _ = wild(D, y, cols[i], cols[:i] + cols[i + 1:] + rest, f"{m}.who.{oc}.{dim}.{v}")
                    put(f"{m}.who.{oc}.{dim}.{v.replace(' ', '_').replace('-', '_')}", b[i], np.sqrt(V[i, i]), p,
                        int(sel.sum()), float(np.nanmean(y[sel])))
                if dim in ("earn3", "earn_grp"):
                    i, j = lv.index("bottom"), lv.index("top")
                    put(f"{m}.who.{oc}.{dim}.bot_minus_top", b[i] - b[j], np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]))
                    j = lv.index("middle")
                    put(f"{m}.who.{oc}.{dim}.bot_minus_mid", b[i] - b[j], np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]))
        print("  who", m, flush=True)
    flush("who")


def hours_block(H):
    hrs = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "annual_hours"]).set_index(["person_id", "year"])["annual_hours"]
    h0 = pd.Series(list(zip(H["person_id"], H["t"])), index=H.index).map(hrs)
    h2 = pd.Series(list(zip(H["person_id"], H["t"] + 2)), index=H.index).map(hrs)
    ok = (h0 >= 100) & (h2 >= 100) & H["g_raw"].notna()
    D0 = H[ok].copy()
    D0["dh"] = np.log(h2[ok]) - np.log(h0[ok])
    D0["dw"] = D0["g_raw"] - D0["dh"]
    for c in ["dh", "dw", "g_raw"]:
        D0[c + "_r"] = D0[c] - D0.groupby("t")[c].transform("mean")
    D0["hloss"], D0["wloss"], D0["eloss"] = [(D0[c] <= -0.3).astype(float) for c in ["dh_r", "dw_r", "g_raw_r"]]
    for m in MEAS:
        for oc in ["eloss", "hloss", "wloss"]:
            D, dx, post = base(D0, m)
            b, V = est(f"{m}.hrs.{oc}", D, D[oc].to_numpy(float) * 100, rise_cols(dx, post))
            put(f"{m}.hrs.{oc}.fall", b[1], np.sqrt(V[1, 1]))
    flush("hours")


def timing_block(H, Gx):
    """Rises in four consecutive two-year pieces entered together: t-4 to t-2, t-2 to t (the exposure), t to t+2
    (during the earnings window) and t+2 to t+4 (after it: a placebo). Falls and pre-1990 changes of each piece are
    in the same regression."""
    for m in MEAS:
        for oc in ["loss30", "gain30", "g_ann", "drop_half"]:
            D0 = data_for(oc, H, Gx)
            ks = [f"{m}_{k}" for k in ["L2", "L0", "D", "F"]]
            D = D0[D0[ks].notna().all(axis=1)].reset_index(drop=True)
            post = (D["t"] >= SPLIT).to_numpy(float)
            xs = [D[k].to_numpy(float) for k in ks]
            X = ([np.maximum(x, 0) * post for x in xs] + [np.minimum(x, 0) * post for x in xs] + [x * (1 - post) for x in xs])
            b, V, n = reg(D, yv(D, oc), X)
            for i, nm in enumerate(["L2", "L0", "D", "F"]):
                put(f"{m}.tim.{oc}.{nm}", b[i], np.sqrt(V[i, i]), n=n)
    flush("timing")


QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def rif_ref(g, q, ref):
    """RIF of the q-quantile with the quantile and kernel density taken from the reference windows (from 1990, as the
    report describes), applied to every window. Before 2026-12-09 the pooled 1968-2022 distribution was used.
    Returns (rif, quantile, density) like extensions.rif."""
    _, qv, fd = ex.rif(g[ref], q)
    return qv + (q - (g <= qv)) / fd, qv, fd


def rif_block(H):
    for m in MEAS:
        D, dx, post = base(H, m)
        g = D["g"].to_numpy(float)
        R = {q: rif_ref(g, q, post == 1) for q in QS}
        Y = {f"p{int(q * 100)}": R[q][0] for q in QS}
        Y["p90_p10"], Y["p75_p25"] = R[0.9][0] - R[0.1][0], R[0.75][0] - R[0.25][0]
        for k, y in Y.items():
            est(f"{m}.rif.{k}", D, y * 100, rise_cols(dx, post), k=1, boot=(m == "sw" and k in ("p5", "p10")))
        for q in QS:
            put(f"{m}.rif.p{int(q * 100)}.q", R[q][1] * 100, k=0)
        if m == "sw":
            key = tr.ind_key(D)
            keep = ~np.isin(key, pd.read_csv(os.path.join(tr.OUT, "ai_leverage.csv")).query("measure=='sw' and rank==0")["bea_code"].iloc[0].split(";"))
            Dk = D[keep].reset_index(drop=True)
            est("sw.rif.p5.notop3", Dk, R[0.05][0][keep] * 100, rise_cols(dx[keep], post[keep]), k=1)
        print("  rif", m, flush=True)
    flush("rif")


def pt_block(H):
    """Stage 5: permanent and transitory variances as conditional moments (see the report's method section)."""
    for m in MEAS:
        for era, k in [("two", 2), ("one", 1)]:
            a, b = ("d1", "g") if k == 2 else ("d1a", "d2a")
            D0 = H if k == 2 else H[H["t"] <= 1996]
            D, dx, post = base(D0, m, [a, b])
            d1, d2 = D[a].to_numpy(float), D[b].to_numpy(float)
            d1 = d1 - pd.Series(d1).groupby(D["t"].to_numpy()).transform("mean").to_numpy()
            d2 = d2 - pd.Series(d2).groupby(D["t"].to_numpy()).transform("mean").to_numpy()
            for nm, y in {"tr": -d1 * d2, "pm": (d2 ** 2 + 2 * d1 * d2) / k}.items():
                cols = rise_cols(dx, post) if k == 2 else [np.maximum(dx, 0), np.minimum(dx, 0)]
                bb, V, n = reg(D, y, cols)
                put(f"{m}.pt.{era}.{nm}", bb[0], np.sqrt(V[0, 0]), n=n, k=4,
                    mean=float(np.mean(y[post == 1])) if k == 2 else float(np.mean(y)))
        print("  pt", m, flush=True)
    flush("pt")


def size_block(H):
    """How large are the extra losses (for the life-cycle guidance)?"""
    D, dx, post = base(H, "sw")
    g, loss = D["g"].to_numpy(float) * 100, D["loss30"].to_numpy(float)
    put("size.avg_loss", float(g[(loss == 1) & (post == 1)].mean()), k=0)
    put("size.med_loss", float(np.median(g[(loss == 1) & (post == 1)])), k=0)
    est("size.mean_change", D, g, rise_cols(dx, post), k=1)
    est("size.loss_part", D, g * loss, rise_cols(dx, post), k=1)       # contribution of large losses to the mean change
    est("size.other_part", D, g * (1 - loss), rise_cols(dx, post), k=1)
    for c, nm in [(-0.5, "loss50"), (-0.2, "loss20")]:
        est(f"size.{nm}", D, (D["g"].to_numpy(float) <= c).astype(float) * 100, rise_cols(dx, post))
        put(f"size.{nm}.rate", float((D["g"].to_numpy(float) <= c)[post == 1].mean() * 100), k=1)
    flush("size")


def alt_block(H):
    """Capital-share measures (two-year change in the R&D and ICT share of the net capital stock)."""
    for m in ["rd", "ict"]:
        for oc in ["loss30", "gain30", "g_ann", "sq"]:
            D, dx, post = base(H, m)
            est(f"{m}.{oc}.rise", D, yv(D, oc), rise_cols(dx, post), k=DEC.get(oc, 2))
    flush("alt")


def women_block(Hf, Gxf, H):
    for m in MEAS:
        for oc in ["loss30", "gain30", "g_ann", "drop_half"]:
            D, dx, post = base(data_for(oc, Hf, Gxf), m)
            est(f"{m}.women.{oc}", D, yv(D, oc), rise_cols(dx, post))
    D, dx, post = base(Hf, "sw")
    y = yv(D, "loss30")
    put("women.n_post", int(post.sum()), k=0)
    # women working full time at the start of the window
    ft = (D["hrs0"] >= 1500).to_numpy()
    Dk = D[ft].reset_index(drop=True)
    est("sw.women.fulltime", Dk, y[ft], rise_cols(dx[ft], post[ft]))
    put("women.share_fulltime", ft[post == 1].mean() * 100, k=0)
    # office and administrative support occupations against the rest, women and men
    for lab, DD in [("women", Hf), ("men", H)]:
        D, dx, post = base(DD[DD["clerical"].notna()], "sw")
        y, c = yv(D, "loss30"), D["clerical"].to_numpy(float)
        rise = np.maximum(dx, 0) * post
        b, V, n = reg(D, y, [rise * c, rise * (1 - c), np.minimum(dx, 0) * post, dx * (1 - post), c])
        put(f"sw.{lab}.clerical", b[0], np.sqrt(V[0, 0]), n=int(((c == 1) & (post == 1)).sum()))
        put(f"sw.{lab}.nonclerical", b[1], np.sqrt(V[1, 1]), n=int(((c == 0) & (post == 1)).sum()))
        put(f"{lab}.share_clerical", c[post == 1].mean() * 100, k=0)
    flush("women")


def extra_block(H, Hf):
    """Review checks (2026-12-05): (1) the six- and four-year 'still down' ratios with a delta-method SE and a
    wild-bootstrap test-inversion (Fieller-type) 95% interval; (2) women minus men in one pooled model with every
    control interacted with sex; (3) office minus other occupations within women and within men, tested directly."""
    global NBOOT
    keep, NBOOT = NBOOT, int(os.environ.get("NBOOT_GRID", 1999))
    D, dx, post = base(H, "sw", ["g4", "g6"])
    l2, l4, l6 = [D[c].to_numpy(float) * 100 for c in ["loss30", "loss30_4", "loss30_6"]]
    cols = rise_cols(dx, post)
    b2, _, _ = reg(D, l2, cols)
    for nm, lk in [("ratio6", l2 * l6 / 100), ("ratio4", l2 * l4 / 100)]:
        bk, _, _ = reg(D, lk, cols)
        R = bk[0] / b2[0]
        bz, Vz, n = reg(D, lk - R * l2, cols)
        se = np.sqrt(Vz[0, 0]) / abs(b2[0])
        grid = np.round(np.arange(-0.2, 1.21, 0.02), 2)
        ps = [wild(D, lk - r * l2, cols[0], cols[1:], f"{nm}.{r}")[0] for r in grid]
        acc = grid[np.array(ps) > 0.05]
        lo, hi = (acc.min(), acc.max()) if len(acc) else (np.nan, np.nan)
        put(f"sw.{nm}", R * 100, se * 100, n=n, k=0)
        put(f"sw.{nm}.lo", lo * 100, k=0)
        put(f"sw.{nm}.hi", hi * 100, k=0)
        put(f"sw.{nm}.open_lo", float(lo <= grid.min() + 1e-9) if len(acc) else np.nan, k=0)
        put(f"sw.{nm}.open_hi", float(hi >= grid.max() - 1e-9) if len(acc) else np.nan, k=0)
        print("  ratio", nm, round(R, 3), round(se, 3), lo, hi, flush=True)
    # (2) women minus men, pooled
    for oc in ["loss30", "gain30", "g_ann"]:
        Dm, dxm, pm = base(H, "sw")
        Dw, dxw, pw = base(Hf, "sw")
        D = pd.concat([Dm.assign(fem=0.0), Dw.assign(fem=1.0)], ignore_index=True)
        f, dx, post = D["fem"].to_numpy(), np.r_[dxm, dxw], np.r_[pm, pw]
        y = yv(D, oc)
        rc_ = rise_cols(dx, post)
        cols = rc_ + [c * f for c in rc_] + [f]
        Cf = ex.controls(D, "bea") * f[:, None]
        X = np.column_stack(cols + [np.ones(len(D)), controls(D, "bea"), Cf])
        b, V, n, _ = ex.ols_v(y, X, tr.clusters(D))
        p = wild(D, y, cols[3], [c for j, c in enumerate(cols) if j != 3] + [Cf], f"women_minus_men.{oc}")[0] if oc == "loss30" else np.nan
        put(f"sw.women_minus_men.{oc}", b[3], np.sqrt(V[3, 3]), p, n)
        print("  women-men", oc, round(b[3], 2), round(np.sqrt(V[3, 3]), 2), p, flush=True)
    # (3) office minus other, within each sex
    for lab, DD in [("women", Hf), ("men", H)]:
        D, dx, post = base(DD[DD["clerical"].notna()], "sw")
        y, c = yv(D, "loss30"), D["clerical"].to_numpy(float)
        rise = np.maximum(dx, 0) * post
        cols = [rise * c, rise, np.minimum(dx, 0) * post, dx * (1 - post), c]
        est(f"sw.{lab}.office_minus_other", D, y, cols, boot=True)
    NBOOT = keep
    flush("extra")


def level_block(H, Gx):
    """Being technology-intensive (levels): men's outcomes by third of the origin industry's R&D/sales and
    software/sales, ranked within each year. Raw means and the high-minus-low gap (year, age, education dummies;
    two-way clustered)."""
    for m, src in [("rdgo", None), ("sw", "sw_lvl")]:
        for D0, ocs in [(H, ["loss30", "gain30", "g_ann", "tr", "pm"]), (Gx, ["drop_half"])]:
            D = D0.copy()
            if src is None:
                D["third"] = D["bin_rdgo_m2"].where(D["bin_rdgo_m2"].isin(["low", "mid", "high"]))
            else:
                priv = D[src].notna()
                D["third"] = D[src].where(priv).groupby(D["t"]).transform(
                    lambda v: pd.qcut(v.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(object))
            D = D[D["third"].notna()].reset_index(drop=True)
            if "d1" in D:
                d1 = D["d1"] - D.groupby("t")["d1"].transform("mean")
                d2 = D["g"] - D.groupby("t")["g"].transform("mean")
                D["tr"], D["pm"] = -d1 * d2, (d2 ** 2 + 2 * d1 * d2) / 2
            for oc in ocs:
                Dk = D[D[oc].notna()].reset_index(drop=True)
                y = Dk[oc].to_numpy(float) * {"loss30": 100, "gain30": 100, "drop_half": 100}.get(oc, 1)
                k = 3 if oc in ("tr", "pm") else (2 if oc == "g_ann" else 1)
                for th in ["low", "mid", "high"]:
                    sel = (Dk["third"] == th).to_numpy()
                    put(f"lvl.{m}.{oc}.{th}", float(y[sel].mean()), n=int(sel.sum()), k=k)
                b, V, n = reg(Dk, y, [(Dk["third"] == "high").to_numpy(float), (Dk["third"] == "mid").to_numpy(float)], fe=None)
                put(f"lvl.{m}.{oc}.gap", b[0], np.sqrt(V[0, 0]), n=n, k=k)
        if src:
            D = H[H[src].notna()]
            th = D[src].groupby(D["t"]).transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
            for i, nm in enumerate(["low", "mid", "high"]):
                put(f"lvl.sw.median.{nm}", float(D[src][th == i].median()))
    flush("level")


# ------------------------------------------------------------------ the industry side
def klems_extend(k):
    """Carry the research file (1963-2016) forward with the official BEA-BLS production account (1997-2024, same 61
    private industries in the same order): from 1997 each series is the research file's 1997 level times the official
    series' growth since 1997, so pre-1997 levels are kept and the official (revised) figures drive every later year."""
    f = os.path.join(DL, "ilpa.xlsx")
    if not os.path.exists(f):
        subprocess.run(["curl", "-sfL", "-A", "Mozilla/5.0", "-o", f, ILPA_URL], check=True)
    sheets = {"go.": "Gross Output", "va": "Value Added", "vlcol.": "Labor_Col Compensation", "vln.": "Labor_NoCol Compensation",
              "goqi.": "Gross Output_Quantity", "hrs": "Labor Hours_Quantity"}
    names = k.drop_duplicates("indnum").set_index("indnum")["Description"]
    off = None
    for col, sh in sheets.items():
        d = pd.read_excel(f, sh, header=1).iloc[:61]
        d.insert(0, "indnum", np.arange(1, 62))
        for i in (1, 13, 28, 41, 53, 61):       # same industries in the same order as the research file
            assert str(d.loc[i - 1, "Industry Description"]).strip()[:12].lower() == names[i].strip()[:12].lower(), (i, d.loc[i - 1, "Industry Description"], names[i])
        d = d.drop(columns="Industry Description").melt("indnum", var_name="year", value_name=col)
        d["year"] = d["year"].astype(float).astype(int)
        off = d if off is None else off.merge(d, on=["indnum", "year"])
    k = k.copy()
    k["va"] = k["go."] - k["ii."]
    base = k[k["year"] == 1997].set_index("indnum")
    o97 = off[off["year"] == 1997].set_index("indnum")
    ext = off[off["year"] > 1997].copy()
    for col in sheets:
        ext[col] = ext[col] / ext["indnum"].map(o97[col]) * ext["indnum"].map(base[col])
    ext.loc[ext["indnum"] == 44, ["vlcol.", "vln."]] = np.nan    # funds and trusts: official labour compensation is erratic (negative in 2020)
    ext["Description"] = ext["indnum"].map(names)
    cols = ["indnum", "Description", "year"] + list(sheets)
    return pd.concat([k.loc[k["year"] <= 1997, cols], ext[cols]]).sort_values(["indnum", "year"]).reset_index(drop=True)


def industry_block():
    """Did the industry itself do well when its software/sales rose? Industry-year panel from the BEA-BLS integrated
    industry-level production account (research file 1963-1997 carried forward with the official 1997-2024 file,
    61 private industries): hours, real gross output,
    output per hour, labour compensation per hour, the labour share of value added and the college share of labour
    compensation. Same exposure as the worker analysis (the industry's rise over t-2 to t, rises and falls
    separately), industry and year dummies, clustered by industry, weighted by the industry's average hours."""
    k = klems_frame()
    outs = {"l_hrs": "hours", "l_q": "real output", "l_prod": "output per hour", "l_pay": "pay per hour",
            "labshare": "labour share", "colshare": "college share of pay"}
    g = k.groupby("indnum")
    for c in outs:
        logv = c.startswith("l_")
        for nm, a, z in [("during", -2, 0), ("next2", 0, 2), ("next4", 0, 4)]:
            ch = g[c].shift(-z) - (g[c].shift(-a) if a else k[c])
            k[f"{c}_{nm}"] = ch * (100 / (z - a) if logv else 1)       # logs: % a year; shares: points over the span
    P = k[(k["year"] >= SPLIT) & k["dx"].notna()].copy()
    wts = P.groupby("indnum")["hrs"].transform("mean")
    P["w"] = wts / wts.mean()
    P.to_csv(os.path.join(tr.OUT, "ai_industry_panel.csv"), index=False, float_format="%.6g",
             columns=["indnum", "Description", "year", "x", "dx", "w"] + [f"{c}_{nm}" for c in outs for nm in ["during", "next2", "next4"]])
    _industry_fit(P, outs)


def klems_frame():
    """Industry-year frame of the 61 BEA-BLS industries with software/sales (x), its two-year change (dx) and the
    level series used on the industry side (l_hrs, l_q, l_prod, l_pay in logs; labshare, colshare in %)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "psid", "scripts"))
    from bea_tech_intensity import KLEMS_IND
    os.makedirs(DL, exist_ok=True)
    f = os.path.join(DL, "klems.xlsx")
    if not os.path.exists(f):
        subprocess.run(["curl", "-sfL", "-A", "Mozilla/5.0", "-o", f, KLEMS_URL], check=True)
    k = pd.read_excel(f, "1963-2016", header=1)
    k = k[k["indnum"] <= 61].rename(columns={"yr": "year"})
    k = klems_extend(k)
    k["lab"] = k["vlcol."] + k["vln."]
    d = pd.read_csv(BEA)
    d = d[~d["bea_code"].str.endswith("X")]
    d["grp"] = d["go_group"].fillna(d["bea_code"]).astype(str)
    d["ind"] = d["grp"].map(KLEMS_IND).fillna(d["bea_code"].map(KLEMS_IND))
    sw = d.groupby(["ind", "year"])["sw_inv"].sum().rename("sw_inv").reset_index().rename(columns={"ind": "indnum"})
    k = k.merge(sw, on=["indnum", "year"], how="left").sort_values(["indnum", "year"])
    k["x"] = k["sw_inv"] / k["go."] * 100
    k["l_hrs"], k["l_q"] = np.log(k["hrs"]), np.log(k["goqi."])
    k["l_prod"], k["l_pay"] = k["l_q"] - k["l_hrs"], np.log(k["lab"] / k["hrs"])
    k["labshare"], k["colshare"] = k["lab"] / k["va"] * 100, k["vlcol."] / k["lab"] * 100
    g = k.groupby("indnum")
    k["dx"] = k["x"] - g["x"].shift(2)
    return k


def _industry_fit(P, outs):
    def fit(y, cols, ind, yr, w):
        ok = np.isfinite(y) & np.all(np.isfinite(np.column_stack(cols)), axis=1)
        X = np.column_stack([np.column_stack(cols)[ok], pd.get_dummies(ind[ok], drop_first=False).to_numpy(float),
                             pd.get_dummies(yr[ok], drop_first=True).to_numpy(float)])
        sw_ = np.sqrt(w[ok])
        Xw, yw = X * sw_[:, None], y[ok] * sw_
        XtXi = np.linalg.pinv(Xw.T @ Xw)
        b = XtXi @ Xw.T @ yw
        e = yw - Xw @ b
        gi = pd.factorize(ind[ok])[0]
        G = gi.max() + 1
        sc = np.zeros((G, X.shape[1]))
        np.add.at(sc, gi, Xw * e[:, None])
        V = XtXi @ (sc.T @ sc) @ XtXi * G / (G - 1)
        return b, V, int(ok.sum()), G
    dxv, ind, yr = P["dx"].to_numpy(float), P["indnum"].to_numpy(), P["year"].to_numpy()
    for wn, w in [("w", P["w"].to_numpy(float)), ("u", np.ones(len(P)))]:
        for c in outs:
            for nm in ["during", "next2", "next4"]:
                y = P[f"{c}_{nm}"].to_numpy(float)
                b, V, n, G = fit(y, [np.maximum(dxv, 0), np.minimum(dxv, 0)], ind, yr, w)
                put(f"ind.{wn}.{c}.{nm}.rise", b[0], np.sqrt(V[0, 0]), n=n, mean=float(np.nanmean(y)))
                b, V, n, G = fit(y, [(dxv >= BIG).astype(float)], ind, yr, w)
                put(f"ind.{wn}.{c}.{nm}.big", b[0], np.sqrt(V[0, 0]), n=n)
    put("ind.n_ind", P["indnum"].nunique(), k=0), put("ind.n_obs", len(P), k=0)
    put("ind.n_big", int((dxv >= BIG).sum()), k=0), put("ind.sd_dx", float(dxv.std()))
    put("ind.last_year", int(P["year"].max()), k=0)
    flush("industry")


def scenario_block():
    """Apply the 1990-2022 estimates to industries' actual changes in 2021-2023 and 2023-2025."""
    E = pd.concat([pd.read_csv(os.path.join(tr.OUT, f"ai_est_{b}.csv")) for b in ("main", "dose")]).set_index("key")
    R = pd.read_csv(os.path.join(tr.OUT, "ai_bea_recent.csv"))
    w = R["men_share"] / R["men_share"].sum()
    for per in ["2019_21", "2021_23", "2023_25"]:
        c = R[f"sw_c_{per}"]
        share_big = (w * (c >= BIG)).sum()
        mean_rise = (w * c.clip(lower=0).fillna(0)).sum()
        put(f"sc.{per}.share_big", share_big * 100, k=0)
        put(f"sc.{per}.mean_rise", mean_rise)
        put(f"sc.{per}.band", share_big * E.loc["sw.loss30.band.rise30", "coef"], share_big * E.loc["sw.loss30.band.rise30", "se"])
        put(f"sc.{per}.slope", mean_rise * E.loc["sw.loss30.rise", "coef"], mean_rise * E.loc["sw.loss30.rise", "se"])
    flush("scenario")


def main():
    only = os.environ.get("ONLY", "")
    run = lambda k: not only or k in only.split(",")
    if run("industry"):
        industry_block()
    need = [b for b in "bea main dose lev checks persist who hours timing rif pt size alt women extra level".split() if run(b)]
    if need:
        W, Gx, H = prepare_all(1)
        if run("bea"):
            bea_block(H)
            flush("bea")
        for nm, fn in [("main", lambda: main_block(H, Gx)), ("dose", lambda: dose_block(H, Gx)), ("lev", lambda: lev_block(H)),
                       ("checks", lambda: checks_block(H)), ("persist", lambda: persist_block(H)), ("who", lambda: who_block(H, Gx)),
                       ("hours", lambda: hours_block(H)), ("timing", lambda: timing_block(H, Gx)), ("rif", lambda: rif_block(H)),
                       ("pt", lambda: pt_block(H)), ("size", lambda: size_block(H)), ("alt", lambda: alt_block(H)),
                       ("level", lambda: level_block(H, Gx))]:
            if run(nm):
                fn()
        if run("women") or run("extra"):
            _, Gxf, Hf = prepare_all(2)
            if run("women"):
                women_block(Hf, Gxf, H)
            if run("extra"):
                extra_block(H, Hf)
    if run("scenario"):
        scenario_block()
    import ai_review
    ai_review.stamp("ai_changes.py")


if __name__ == "__main__":
    main()
