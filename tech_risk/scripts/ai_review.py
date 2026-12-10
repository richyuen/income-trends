"""Follow-up analyses for the report "When technology intensity rises", from Richard's review of 2026-12-09.

Each block writes one long estimate table tech_risk/output/ai_est_<block>.csv in the same format as ai_changes.py
(key, coef, se, p_wild, n, mean_y, k), so build_ai_report.py picks every number up through {v:key} tokens. Helpers
(regressions, wild bootstrap, the rise/fall/pre-1990 exposure columns) are imported from ai_changes.py.

Blocks
  recov    recovery as the share of the loss regained: the same men's change in relative log earnings at 2, 4 and 6
           years (mean and the 10th and 25th percentiles), and the average depth of the EXTRA losses at each horizon
           (effect on loss x change / effect on the loss rate)
  sizeq    size of the extra losses: thresholds 20-100 log points, the extra losses by depth bin, their average depth,
           and the loss in 2025 dollars and present value for a typical man
  cycle    national unemployment at the start of the window: slopes in tight and slack labour markets, recovery by both
  sample   sample checks: windows across the 2003 change in Census industry codes, and which men drop out of the
           window sample (no origin industry, exits, missing at t+2)

Usage: python3 -I tech_risk/scripts/ai_review.py           ONLY=recov,cycle ...   NBOOT=999 for a quick run.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_changes as A  # noqa: E402
import extensions as ex  # noqa: E402
import intensity_changes as ic  # noqa: E402
import tech_risk as tr  # noqa: E402

put, flush, reg, est, base, rise_cols = A.put, A.flush, A.reg, A.est, A.base, A.rise_cols
SPLIT, BIG = A.SPLIT, A.BIG


def band_cols(dx, post):
    """The band version: dummies for each band except the flat reference (from 1990) plus the pre-1990 slope. The
    large-rise dummy (0.3+) comes first."""
    cols = [A.inband(dx, lo, hi).astype(float) * post for lo, hi, nm in A.BANDS if nm != "ref"]
    order = [4, 0, 1, 2, 3]                                   # rise30 first
    return [cols[i] for i in order] + [dx * (1 - post)]


def ratio(D, num, den, cols, key, k=1, boot=False, grid=None):
    """R = b(num) / b(den) for the first column of cols, with a delta-method SE (regress num - R den) and optionally a
    wild-bootstrap test-inversion (Fieller-type) 95% interval over grid."""
    bn, _, _ = reg(D, num, cols)
    bd, _, _ = reg(D, den, cols)
    R = bn[0] / bd[0]
    bz, Vz, n = reg(D, num - R * den, cols)
    put(key, R, np.sqrt(Vz[0, 0]) / abs(bd[0]), n=n, k=k)
    if boot:
        keep, A.NBOOT = A.NBOOT, min(A.NBOOT, int(os.environ.get("NBOOT_GRID", 1999)))
        ps = np.array([A.wild(D, num - r * den, cols[0], cols[1:], f"{key}.{r:.3f}")[0] for r in grid])
        A.NBOOT = keep
        acc = grid[ps > 0.05]
        put(key + ".lo", acc.min() if len(acc) else np.nan, k=k)
        put(key + ".hi", acc.max() if len(acc) else np.nan, k=k)
        # an accepted set touching a grid end means the interval may be unbounded on that side
        put(key + ".open_lo", float(len(acc) > 0 and acc.min() <= grid.min()), k=0)
        put(key + ".open_hi", float(len(acc) > 0 and acc.max() >= grid.max()), k=0)
    return R


# ------------------------------------------------------------------ item 1: recovery in log points
def recov_block(H):
    D, dx, post = base(H, "sw", ["g4", "g6"])
    pm = post == 1
    l2 = D["loss30"].to_numpy(float)
    gs = {h: D[c].to_numpy(float) * 100 for h, c in [(2, "g"), (4, "g4"), (6, "g6")]}
    put("rc.n", int(pm.sum()), k=0)
    for spec, cols in [("rise", rise_cols(dx, post)), ("band", band_cols(dx, post))]:
        for h, g in gs.items():
            est(f"rc.{spec}.mean.{h}", D, g, cols, k=1, boot=(spec == "rise" and h == 6))
            for q in (0.10, 0.25):
                _, qv, fd = ex.rif(g[pm], q)                    # quantile and density of the post-1990 distribution
                y = qv + (q - (g <= qv)) / fd
                est(f"rc.{spec}.p{int(q * 100)}.{h}", D, y, cols, k=1)
                if spec == "rise":
                    put(f"rc.p{int(q * 100)}.{h}.q", qv, k=0)
            # average change of the extra losers: effect on (large loss at 2 yrs) x (change to h) / effect on the loss
            ratio(D, g * l2, l2, cols, f"rc.{spec}.depth.{h}", k=0)
        # share of the two-year loss regained by year h: 1 - depth_h / depth_2
        for h in (4, 6):
            num, den = gs[h] * l2, gs[2] * l2
            R = ratio(D, num, den, cols, f"rc.{spec}.left.{h}", k=2,
                      boot=(spec == "rise"), grid=np.round(np.arange(-1.0, 2.01, 0.05), 3))
            print("  recov", spec, h, "left", round(R, 3), flush=True)
    # ordinary large losers, for comparison (post-1990 means)
    o = pm & (l2 == 1)
    for h, g in gs.items():
        put(f"rc.ord.depth.{h}", float(g[o].mean()), k=0)
        put(f"rc.ord.depth.{h}.med", float(np.median(g[o])), k=0)
    for h in (4, 6):
        put(f"rc.ord.left.{h}", float(gs[h][o].mean() / gs[2][o].mean()), k=2)
    flush("recov")


# ------------------------------------------------------------------ item 9: baselines and counts
def cut_block(H):
    """Table 6 with both baselines: a rise of c or more against (a) all other windows from 1990 (one dummy) and (b)
    the flat group (bands as in the headline: falls of 0.1+, falls of 0.03-0.1, rises of 0.03-0.1, rises of 0.1 to c,
    rises of c+; flat is the base). At c = 0.3 this is exactly the headline regression (sw.loss30.band.rise30)."""
    D, dx, post = base(H, "sw")
    y = A.yv(D, "loss30")
    for c in (0.2, 0.25, 0.3, 0.4, 0.5):
        b_ = lambda lo, hi: A.inband(dx, lo, hi).astype(float) * post
        cols = [b_(c, 99), b_(0.03, 0.1), b_(0.1, c), b_(-0.1, -0.03), b_(-99, -0.1), dx * (1 - post)]
        b, V, n = reg(D, y, cols)
        put(f"cut.flat.{int(c * 100)}", b[0], np.sqrt(V[0, 0]), n=int(cols[0].sum()))
    # windows behind each check of Table 11 (the windows where the tested slope applies)
    t = D["t"].to_numpy()
    pm = post == 1
    put("cnt.post", int(pm.sum()), k=0)
    put("cnt.h1", int((pm & (t <= 2005)).sum()), k=0)
    put("cnt.h2", int((pm & (t >= 2006)).sum()), k=0)
    for yr in (1985, 1995, 2000):
        put(f"cnt.split{yr}", int((t >= yr).sum()), k=0)
    put("cnt.nodot", int((pm & ~np.isin(t, [1998, 2000, 2002])).sum()), k=0)
    put("cnt.nocrisis", int((pm & ~np.isin(t, [2006, 2008])).sum()), k=0)
    put("cnt.noboth", int((pm & ~np.isin(t, [1998, 2000, 2002, 2006, 2008])).sum()), k=0)
    flush("cut")


# ------------------------------------------------------------------ item 2: size of the extra losses
CUTS = [20, 30, 50, 70, 100]
BINS_L = [(30, 50), (50, 70), (70, 100), (100, 999)]


def sizeq_block(H):
    D, dx, post = base(H, "sw")
    g = D["g"].to_numpy(float) * 100
    pm = post == 1
    for spec, cols in [("rise", rise_cols(dx, post)), ("band", band_cols(dx, post))]:
        for c in CUTS:
            y = (g <= -c).astype(float) * 100
            est(f"sz.{spec}.loss{c}", D, y, cols, boot=(c in (70, 100) and spec == "band"))
        for lo, hi in BINS_L:
            y = ((g <= -lo) & (g > -hi)).astype(float) * 100
            est(f"sz.{spec}.bin{lo}", D, y, cols)
        l30 = (g <= -30).astype(float)
        ratio(D, g * l30, l30, cols, f"sz.{spec}.depth", k=0)
    for c in CUTS:
        put(f"sz.rate{c}", float((g[pm] <= -c).mean() * 100), k=1)
    for lo, hi in BINS_L:
        put(f"sz.ratebin{lo}", float(((g[pm] <= -lo) & (g[pm] > -hi)).mean() * 100), k=1)
    put("sz.ord.depth", float(g[pm & (g <= -30)].mean()), k=0)
    # dollars: men in large-rise windows from 1990, earnings at the start of the window (2025 dollars)
    big = pm & (dx >= BIG)
    y0 = D["labor_earnings_0"].to_numpy(float)
    put("sz.earn_med_big", float(np.median(y0[big])), k=0)
    put("sz.earn_med_all", float(np.median(y0[pm])), k=0)
    put("sz.age_med_big", float(np.median(D["age_0"].to_numpy(float)[big])), k=0)
    flush("sizeq")


def pv_path(earn, depth, age, r=0.03, retire=65, persist=True):
    """Present value at the start of the window of the earnings lost by one extra loser: depth = {2: d2, 4: d4, 6: d6}
    in log points below his starting earnings (relative to peers). Years 1-2 at d2, 3-4 at d4, 5-6 at d6; from year 7
    either d6 lasts to the retirement age (persist) or nothing is lost."""
    pv, lost6 = 0.0, 0.0
    for yr in range(1, retire - int(age) + 1):
        d = depth[2] if yr <= 2 else depth[4] if yr <= 4 else depth[6] if yr <= 6 else (depth[6] if persist else 0.0)
        loss = earn * (1 - np.exp(-max(d, 0) / 100))
        pv += loss / (1 + r) ** yr
        if yr <= 6:
            lost6 += loss
    return pv, lost6


def dollars_block():
    """The extra losses in 2025 dollars: one extra loser with the median starting earnings and age of men in
    large-rise windows, his loss path (same men, log points below his start relative to peers), discounted at 3% a
    year. Paths: 'band' = the large-rise (band) estimates of the depth at 2, 4, 6 years, matching the band
    probability used for the expected cost (main since 2026-12-09; the earlier version used the continuous-slope path
    'pt'); 'pt' = continuous-slope path; 'mm' = moment-matched extra fall (ai_review2 mix: pi, delta_h); 'ordinary' =
    the path of ordinary large losses. 'Recovers' = nothing lost after six years; 'lasts' = the six-year loss stays to
    65. Expected cost per man in a large-rise industry = probability x cost per extra loser (band probability for
    band, pt and ordinary; the fitted pi for mm). Reads the CURRENT dose/recov/sizeq/mix outputs; build_ai_report.py
    checks exp = pv x p."""
    E = pd.concat([pd.read_csv(os.path.join(tr.OUT, f"ai_est_{b}.csv")) for b in ("recov", "sizeq", "dose", "mix")]).set_index("key")["coef"]
    earn, age = E["sz.earn_med_big"], E["sz.age_med_big"]
    p = E["sw.loss30.band.rise30"] / 100
    put("usd.p", p * 100, k=2)
    put("usd.p_mm", E["mx.own.pi"], k=2)
    paths = {"band": ({h: -E[f"rc.band.depth.{h}"] for h in (2, 4, 6)}, p),
             "pt": ({h: -E[f"rc.rise.depth.{h}"] for h in (2, 4, 6)}, p),
             "mm": ({h: E[f"mx.own.delta.{h}"] for h in (2, 4, 6)}, E["mx.own.pi"] / 100),
             "ord": ({h: -E[f"rc.ord.depth.{h}"] for h in (2, 4, 6)}, p)}
    for nm, (d, pr) in paths.items():
        for keep in (False, True):
            pv, l6 = pv_path(earn, d, age, persist=keep)
            tag = f"{nm}.{'lasts' if keep else 'recovers'}"
            put(f"usd.{tag}.pv", pv, k=0)
            put(f"usd.{tag}.six", l6, k=0)
            put(f"usd.{tag}.exp", pv * pr, k=0)
            put(f"usd.{tag}.pct", pv / sum(earn / 1.03 ** y for y in range(1, 65 - int(age) + 1)) * 100, k=1)
    flush("dollars")


# ------------------------------------------------------------------ item 8: the job market at the start
def cycle_block(H):
    u = pd.read_csv(os.path.join(tr.OUT, "unrate_annual.csv")).set_index("year")["unrate"]
    D, dx, post = base(H, "sw", [])
    U = D["t"].map(u).to_numpy(float)
    pm = post == 1
    med = float(np.median(np.unique(U[pm & np.isfinite(U)])))      # median over window start years from 1990
    put("cy.u_median", med, k=1)
    slack = (U >= med).astype(float)
    put("cy.share_big_slack", float(((dx >= BIG) & pm & (slack == 1)).sum() / ((dx >= BIG) & pm).sum() * 100), k=0)
    yrs = sorted(set(D["t"][pm]))
    put("cy.n_slack_years", sum(u[y] >= med for y in yrs), k=0)
    put("cy.n_years", len(yrs), k=0)
    rise, fall, pre = rise_cols(dx, post)
    uc = (U - np.nanmean(U[pm])) * post
    for oc in ["loss30", "gain30", "g_ann"]:
        y = A.yv(D, oc)
        b, V, n = reg(D, y, [rise * (1 - slack), rise * slack, fall, pre])
        put(f"cy.{oc}.tight", b[0], np.sqrt(V[0, 0]), n=int((pm & (slack == 0)).sum()))
        put(f"cy.{oc}.slack", b[1], np.sqrt(V[1, 1]), n=int((pm & (slack == 1)).sum()))
        put(f"cy.{oc}.diff", b[1] - b[0], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
        b, V, n = reg(D, y, [rise, rise * uc, fall, pre])
        put(f"cy.{oc}.inter", b[1], np.sqrt(V[1, 1]), n=n)
        big = ((dx >= BIG) & pm).astype(float)
        b, V, n = reg(D, y, [big * (1 - slack), big * slack, pre])
        put(f"cy.{oc}.big_tight", b[0], np.sqrt(V[0, 0]))
        put(f"cy.{oc}.big_slack", b[1], np.sqrt(V[1, 1]))
        put(f"cy.{oc}.big_diff", b[1] - b[0], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
    # recovery by market: share of the two-year loss (log points) regained by six years, extra losers
    D, dx, post = base(H, "sw", ["g4", "g6"])
    U = D["t"].map(u).to_numpy(float)
    slack = (U >= med).astype(float)
    l2 = D["loss30"].to_numpy(float)
    g2, g6 = D["g"].to_numpy(float) * 100, D["g6"].to_numpy(float) * 100
    rise, fall, pre = rise_cols(dx, post)
    for nm, s in [("tight", 1 - slack), ("slack", slack)]:
        cols = [rise * s, rise * (1 - s), fall, pre]
        ratio(D, g6 * l2, g2 * l2, cols, f"cy.left6.{nm}", k=2)
        est(f"cy.l2.{nm}", D, l2 * 100, cols)
        ratio(D, g6 * l2, l2, cols, f"cy.depth6.{nm}", k=0)
    flush("cycle")


# ------------------------------------------------------------------ follow-up: bargaining power or displacement?
def bargain_block(H, Gx):
    """Where does the slack-vs-tight growth gap sit? (a) unemployment timing: at t-2, at t (main), averaged over t..t+2;
    (b) growth split into additive parts by what happened to the man's industry over the window (stayed in the origin
    industry, moved to another, industry unknown at t+2), plus exits from Gx; (c) growth among industry stayers only
    (conditions on an outcome: descriptive); (d) union coverage of the origin industry (above/below median)."""
    u = pd.read_csv(os.path.join(tr.OUT, "unrate_annual.csv")).set_index("year")["unrate"]
    un = pd.read_csv(os.path.join(tr.OUT, "union_density_bea.csv")).set_index(["bea_code", "year"])["union_cov"]

    def slack_of(D, when):
        t = D["t"]
        if when == "m2":
            U = (t - 2).map(u)
        elif when == "win":
            U = (t.map(u) + (t + 1).map(u) + (t + 2).map(u)) / 3
        else:
            U = t.map(u)
        U = U.to_numpy(float)
        pm = (D["t"] >= SPLIT).to_numpy()
        med = float(np.median(np.unique(U[pm & np.isfinite(U)])))
        return (U >= med).astype(float), med

    def split(key, D, y, dx, post, s, k=2):
        rise, fall, pre = rise_cols(dx, post)
        b, V, n = reg(D, y, [rise * (1 - s), rise * s, fall, pre])
        put(f"{key}.tight", b[0], np.sqrt(V[0, 0]), n=int(((post == 1) & (s == 0)).sum()), k=k)
        put(f"{key}.slack", b[1], np.sqrt(V[1, 1]), n=int(((post == 1) & (s == 1)).sum()), k=k)
        put(f"{key}.diff", b[1] - b[0], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]), k=k)

    D, dx, post = base(H, "sw")
    # (a) timing of the unemployment measure
    for when in ["m2", "t", "win"]:
        s, med = slack_of(D, when)
        put(f"bg.u_med.{when}", med, k=1)
        for oc in ["loss30", "gain30", "g_ann"]:
            split(f"bg.{when}.{oc}", D, A.yv(D, oc), dx, post, s)
    s, _ = slack_of(D, "t")
    # (b) additive parts of growth (% a year) by industry path over the window
    o, e2 = D["bea_code_m2"].astype(str), D["bea_code_p2"]
    stay = (e2.astype(str) == o).to_numpy()
    unk = e2.isna().to_numpy()
    move = ~stay & ~unk
    g = A.yv(D, "g_ann")
    pm = post == 1
    for nm, m in [("stay", stay), ("move", move), ("unk", unk)]:
        put(f"bg.share.{nm}", float(m[pm].mean() * 100), k=1)
        split(f"bg.part.{nm}", D, g * m, dx, post, s)
        split(f"bg.prob.{nm}", D, m.astype(float) * 100, dx, post, s)
        for oc in ["loss30", "gain30"]:
            split(f"bg.part.{nm}.{oc}", D, A.yv(D, oc) * m, dx, post, s)
    # (c) stayers only: growth, losses, gains
    Ds, dxs, ps = D[stay].reset_index(drop=True), dx[stay], post[stay]
    ss = s[stay]
    for oc in ["g_ann", "loss30", "gain30"]:
        split(f"bg.stayers.{oc}", Ds, A.yv(Ds, oc), dxs, ps, ss)
    # stayers: hours or hourly pay?
    hrs = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "annual_hours"]).set_index(["person_id", "year"])["annual_hours"]
    h0 = pd.Series(list(zip(Ds["person_id"], Ds["t"])), index=Ds.index).map(hrs)
    h2 = pd.Series(list(zip(Ds["person_id"], Ds["t"] + 2)), index=Ds.index).map(hrs)
    okh = ((h0 >= 100) & (h2 >= 100) & Ds["g_raw"].notna()).to_numpy()
    Dh = Ds[okh].copy().reset_index(drop=True)
    Dh["dh"] = (np.log(h2[okh].to_numpy()) - np.log(h0[okh].to_numpy()))
    Dh["dw"] = Dh["g_raw"] - Dh["dh"]
    for c in ["dh", "dw"]:
        Dh[c + "_r"] = Dh[c] - Dh.groupby("t")[c].transform("mean")
    for c, nm in [("dh_r", "hours"), ("dw_r", "wage")]:
        split(f"bg.stayers.{nm}", Dh, Dh[c].to_numpy(float) * 50, dxs[okh], ps[okh], ss[okh])
        split(f"bg.stayers.{nm}loss", Dh, (Dh[c] <= -0.3).to_numpy(float) * 100, dxs[okh], ps[okh], ss[okh])
    # exits (Gx sample)
    Dg, dxg, pg = base(Gx, "sw")
    sg, _ = slack_of(Dg, "t")
    for oc in ["exit", "drop_half"]:
        split(f"bg.{oc}", Dg, A.yv(Dg, oc), dxg, pg, sg)
    # (d) union coverage of the origin industry at t (nearest year from 1983)
    yr = D["t"].clip(lower=1983)
    cov = pd.Series(list(zip(D["bea_code_m2"], yr)), index=D.index).map(un).to_numpy(float)
    ok = np.isfinite(cov)
    medc = float(np.median(cov[ok & pm]))
    put("bg.union_med", medc * 100, k=1)
    put("bg.union_cover", float((ok & pm).sum() / pm.sum() * 100), k=1)
    Du, dxu, pu, su = D[ok].reset_index(drop=True), dx[ok], post[ok], s[ok]
    hi = (cov[ok] >= medc).astype(float)
    rise, fall, pre = rise_cols(dxu, pu)
    for oc in ["g_ann", "loss30", "gain30"]:
        y = A.yv(Du, oc)
        cols = [rise * (1 - hi) * (1 - su), rise * (1 - hi) * su, rise * hi * (1 - su), rise * hi * su, fall, pre]
        b, V, n = reg(Du, y, cols)
        nm = ["lo.tight", "lo.slack", "hi.tight", "hi.slack"]
        for i, x in enumerate(nm):
            put(f"bg.union.{oc}.{x}", b[i], np.sqrt(V[i, i]), k=2)
        for grp, (i, j) in [("lo", (0, 1)), ("hi", (2, 3))]:
            put(f"bg.union.{oc}.{grp}.diff", b[j] - b[i], np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]), k=2)
        c = np.array([1, -1, -1, 1.0])   # (hi slack - hi tight) - (lo slack - lo tight)
        put(f"bg.union.{oc}.dd", float(c @ b[:4]), float(np.sqrt(c @ V[:4, :4] @ c)), k=2)
    flush("bargain")


# ------------------------------------------------------------------ item 10: sample checks
def sample_block(H):
    # (b) the 2003 change in industry codes: drop windows whose rows at t-2, t and t+2 do not share one vintage
    pan = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "industry_vintage"]).set_index(["person_id", "year"])["industry_vintage"]
    vin = {k: pd.Series(list(zip(H["person_id"], H["t"] + k)), index=H.index).map(pan) for k in (-2, 0, 2)}
    v70 = {k: v.astype(str).str.startswith("census1970") for k, v in vin.items()}
    span = (v70[-2] != v70[2]) | (v70[-2] != v70[0])
    H = H.assign(span=span.to_numpy())
    D, dx, post = base(H, "sw")
    sp = D["span"].to_numpy()
    put("smp.span.n", int((sp & (post == 1)).sum()), k=0)
    for y in sorted(set(D["t"][sp & (post == 1)])):
        put(f"smp.span.y{int(y)}", int((sp & (post == 1) & (D["t"] == y).to_numpy()).sum()), k=0)
    keep = ~sp
    Dk = D[keep].reset_index(drop=True)
    for oc in ["loss30", "gain30", "g_ann"]:
        est(f"smp.nospan.{oc}", Dk, A.yv(Dk, oc), rise_cols(dx[keep], post[keep]), boot=(oc == "loss30"))
    t = D["t"].to_numpy()
    keep = ~np.isin(t, [1996, 1997, 1998, 2000, 2002])
    Dk = D[keep].reset_index(drop=True)
    est("smp.no9602.loss30", Dk, A.yv(Dk, "loss30"), rise_cols(dx[keep], post[keep]))
    # band version without the spanning windows
    keep = ~sp
    Dk = D[keep].reset_index(drop=True)
    b, V, n = reg(Dk, A.yv(Dk, "loss30"), band_cols(dx[keep], post[keep]))
    put("smp.nospan.band", b[0], np.sqrt(V[0, 0]), n=n)
    # (c) who drops out: every man-year t from 1990 with earnings above the floor at t, aged 25-58
    W, _ = tr.load(1)
    W = tr.residualize(W)
    W = tr.add_bins(W)
    G = tr.growth_panel(W)
    S, _ = ic.series()
    G = ic.attach(G, S)
    G["dx_sw"] = G["sw_L0"]
    U = G[G["ok_0"].fillna(False).astype(bool) & G["age_0"].between(27, 58) & (G["t"] >= SPLIT)].copy()
    hasorig = U["bin_rd_m2"].isin(tr.BINS) & U["ok_m2"].fillna(False).astype(bool)
    priv_known = U["dx_sw"].notna() & hasorig
    U["status"] = np.select(
        [~U["ok_m2"].fillna(False).astype(bool), ~hasorig, U["g"].notna(),
         U["labor_earnings_p2"].notna() & (U["age_0"] <= 58)],
        ["no_t2", "no_origin", "in", "exit"], "missing_t2")
    # men whose window is private with a known rise; status at t+2
    tot = len(U)
    for s in ["in", "exit", "missing_t2", "no_t2", "no_origin"]:
        put(f"smp.drop.{s}", float((U["status"] == s).mean() * 100), n=int((U["status"] == s).sum()), k=1)
    put("smp.drop.n", tot, k=0)
    # characteristics at t of each group (relative earnings third at t, education, age)
    U["third_t"] = U.groupby("t")["r_0"].transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
    for s in ["in", "exit", "missing_t2", "no_t2", "no_origin"]:
        Q = U[U["status"] == s]
        put(f"smp.drop.{s}.bottom", float((Q["third_t"] == 0).mean() * 100), k=0)
        put(f"smp.drop.{s}.college", float((Q["educ4_0"] == "col").mean() * 100), k=0)
        put(f"smp.drop.{s}.age", float(Q["age_0"].mean()), k=0)
        put(f"smp.drop.{s}.earn_med", float(Q["labor_earnings_0"].median()), k=0)
    # among windows with a private origin and a known rise: is falling out related to the rise?
    P = U[priv_known].reset_index(drop=True)
    P = P[P["educ4_m2"].notna()].reset_index(drop=True)
    dxp = P["dx_sw"].to_numpy(float)
    post = np.ones(len(P))
    for s in ["in", "exit", "missing_t2"]:
        y = (P["status"] == s).to_numpy(float) * 100
        b, V, n = reg(P, y, [np.maximum(dxp, 0), np.minimum(dxp, 0)])
        put(f"smp.dropreg.{s}", b[0], np.sqrt(V[0, 0]), n=n, mean=float(y.mean()))
        big = (dxp >= BIG).astype(float)
        b, V, n = reg(P, y, [big])
        put(f"smp.dropreg.{s}.big", b[0], np.sqrt(V[0, 0]), n=n)
    put("smp.dropreg.n", len(P), k=0)
    flush("sample")


# ------------------------------------------------------------------ item 4: stock returns
FF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF48 = {  # BEA industry -> Fama-French 48-industry portfolio (by the SIC content of the BEA industry, judged by title)
    "110C": "Agric", "113F": "Agric", "2110": "Oil", "2120": "Mines", "2130": "Oil", "2211": "Util", "2212": "Util",
    "2213": "Util", "2300": "Cnstr", "3110": "Food", "3120": "Beer", "313T": "Txtls", "315A": "Clths", "3210": "BldMt",
    "3220": "Paper", "3230": "Books", "3240": "Oil", "3250": "Chems", "3250X": "Chems", "3260": "Rubbr", "3270": "BldMt",
    "3310": "Steel", "3320": "FabPr", "3330": "Mach", "3340": "Chips", "3350": "ElcEq", "336M": "Autos", "336O": "Aero",
    "336OX": "Ships", "3370": "Hshld", "3380": "MedEq", "3390": "Toys", "4210": "Whlsl", "4220": "Whlsl",
    "4410": "Rtail", "442R": "Rtail", "4450": "Rtail", "4520": "Rtail", "4810": "Trans", "4820": "Trans",
    "4830": "Trans", "4840": "Trans", "4850": "Trans", "4860": "Trans", "487S": "Trans", "4930": "Trans",
    "5110": "BusSv", "5110X": "Books", "5120": "Fun", "5130": "Telcm", "5140": "BusSv", "5210": "Banks",
    "5221": "Banks", "5223": "Banks", "5229": "Banks", "5230": "Fin", "5243": "Insur", "524A": "Insur", "5250": "Fin",
    "5310": "RlEst", "5320": "BusSv", "5411": "BusSv", "5412": "BusSv", "5412X": "BusSv", "5415": "BusSv",
    "5500": "Fin", "5610": "BusSv", "5620": "BusSv", "6100": "PerSv", "6100X": "PerSv", "6210": "Hlth",
    "622H": "Hlth", "6230": "Hlth", "6240": "PerSv", "711A": "Fun", "7130": "Fun", "7210": "Meals", "7220": "Meals",
    "8100": "PerSv"}


def ff_annual(fname, marker, zipname):
    import io
    import subprocess
    import zipfile
    f = os.path.join(A.DL, zipname)
    if not os.path.exists(f):
        subprocess.run(["curl", "-sfL", "-o", f, FF_URL + zipname], check=True)
    txt = zipfile.ZipFile(f).read(fname).decode("latin-1").splitlines()
    i = next(j for j, ln in enumerate(txt) if marker in ln)
    rows = []
    for ln in txt[i + 1:]:
        if not ln.strip():
            if rows:
                break
            continue
        rows.append(ln)
    d = pd.read_csv(io.StringIO("\n".join(rows)))
    d = d.rename(columns={d.columns[0]: "year"})
    d["year"] = d["year"].astype(int)
    return d.set_index("year").replace([-99.99, -999], np.nan)


def returns_block(H):
    """Do the extra losses come when stocks do well or badly? (a) Industry-year: the industry's stock return relative
    to the market around a software rise. (b) Worker windows: the loss slope when the market (or the man's own
    industry) did well or badly over the earnings window t to t+2. Annual returns, Ken French data library
    (value-weighted 48-industry portfolios; market = Mkt-RF + RF)."""
    ind = ff_annual("48_Industry_Portfolios.csv", "Average Value Weighted Returns -- Annual", "48_Industry_Portfolios_CSV.zip")
    fac = ff_annual("F-F_Research_Data_Factors.csv", "Annual Factors", "F-F_Research_Data_Factors_CSV.zip")
    mkt = (fac["Mkt-RF"] + fac["RF"]) / 100
    lr = np.log1p(ind / 100).sub(np.log1p(mkt), axis=0) * 100           # log return relative to the market, % points
    lm = np.log1p(mkt) * 100
    two = lambda s, a, z: sum(s.shift(-k) for k in range(a, z))          # sum of annual log returns over years a..z-1
    # (a) industry-year panel: BEA industries with a portfolio, private, 1990-2022
    S, _ = ic.series()
    sw = S["sw"].reset_index()
    sw = sw[sw["bea_code"].isin(FF48)]
    sw["ff"] = sw["bea_code"].map(FF48)
    sw = sw.sort_values(["bea_code", "year"])
    sw["dx"] = sw["sw"] - sw.groupby("bea_code")["sw"].shift(2)
    R = lr.stack().rename("r").reset_index().rename(columns={"level_1": "ff"})
    R = R.set_index(["ff", "year"])["r"]
    for nm, a, z in [("during", -1, 1), ("next2", 1, 3), ("next4", 1, 5)]:       # years t-1..t, t+1..t+2, t+1..t+4
        sw[f"r_{nm}"] = sum(pd.Series(list(zip(sw["ff"], sw["year"] + k)), index=sw.index).map(R) for k in range(a, z))
    P = sw[(sw["year"] >= SPLIT) & (sw["year"] <= 2022) & sw["dx"].notna()].reset_index(drop=True)
    # one row per portfolio-year (average the BEA industries that share a portfolio; their returns are identical)
    P = P.groupby(["ff", "year"]).agg(dx=("dx", "mean"), **{c: (c, "first") for c in ["r_during", "r_next2", "r_next4"]}).reset_index()
    for nm in ["during", "next2", "next4"]:
        Q = P[P[f"r_{nm}"].notna()].reset_index(drop=True)
        X = np.column_stack([np.maximum(Q["dx"], 0), np.minimum(Q["dx"], 0),
                             pd.get_dummies(Q["ff"], drop_first=True).to_numpy(float),
                             pd.get_dummies(Q["year"], drop_first=True).to_numpy(float), np.ones(len(Q))])
        y = Q[f"r_{nm}"].to_numpy(float)
        b, V, n, _ = ex.ols_v(y, X, np.column_stack([Q["ff"].to_numpy().astype(object)] * 2))
        put(f"ret.ind.{nm}.rise", b[0], np.sqrt(V[0, 0]), n=n)
        big = (Q["dx"] >= BIG).astype(float).to_numpy()
        X2 = np.column_stack([big, X[:, 2:]])
        b, V, n, _ = ex.ols_v(y, X2, np.column_stack([Q["ff"].to_numpy().astype(object)] * 2))
        put(f"ret.ind.{nm}.big", b[0], np.sqrt(V[0, 0]), n=int(big.sum()))
    put("ret.ind.n_port", P["ff"].nunique(), k=0)
    # (b) worker windows: market return over the earnings window (years t+1, t+2) and the man's industry return
    D, dx, post = base(H, "sw")
    D = D.assign(ff=D["bea_code_m2"].map(lambda c: FF48.get(c)))
    m2 = D["t"].map(lm.shift(-1) + lm.shift(-2)).to_numpy(float)
    i2 = pd.Series(list(zip(D["ff"], D["t"] + 1)), index=D.index).map(R) + pd.Series(list(zip(D["ff"], D["t"] + 2)), index=D.index).map(R)
    rise, fall, pre = rise_cols(dx, post)
    y = A.yv(D, "loss30")
    pm = post == 1
    med = float(np.median(np.unique(m2[pm])))
    put("ret.mkt_median", med, k=0)
    up = (m2 >= med).astype(float)
    b, V, n = reg(D, y, [rise * up, rise * (1 - up), fall, pre])
    put("ret.w.mkt_up", b[0], np.sqrt(V[0, 0]), n=int((pm & (up == 1)).sum()))
    put("ret.w.mkt_down", b[1], np.sqrt(V[1, 1]), n=int((pm & (up == 0)).sum()))
    put("ret.w.mkt_diff", b[0] - b[1], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
    put("ret.share_big_up", float(((dx >= BIG) & pm & (up == 1)).sum() / ((dx >= BIG) & pm).sum() * 100), k=0)
    ok = np.isfinite(i2.to_numpy(float))
    Dk = D[ok].reset_index(drop=True)
    ii = i2.to_numpy(float)[ok]
    medi = float(np.median(ii[pm[ok]]))
    upi = (ii >= medi).astype(float)
    r_, f_, p_ = rise[ok], fall[ok], pre[ok]
    b, V, n = reg(Dk, y[ok], [r_ * upi, r_ * (1 - upi), f_, p_])
    put("ret.w.ind_up", b[0], np.sqrt(V[0, 0]), n=int((pm[ok] & (upi == 1)).sum()))
    put("ret.w.ind_down", b[1], np.sqrt(V[1, 1]), n=int((pm[ok] & (upi == 0)).sum()))
    put("ret.w.ind_diff", b[0] - b[1], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
    # continuous: the slope's change per 10 log points of market or own-industry relative return
    mc = (m2 - np.nanmean(m2[pm])) / 10 * post
    b, V, n = reg(D, y, [rise, rise * mc, fall, pre])
    put("ret.w.mkt_inter", b[1], np.sqrt(V[1, 1]), n=n)
    ic_ = (ii - np.nanmean(ii[pm[ok]])) / 10 * post[ok]
    b, V, n = reg(Dk, y[ok], [r_, r_ * ic_, f_, p_])
    put("ret.w.ind_inter", b[1], np.sqrt(V[1, 1]), n=n)
    put("ret.w.ind_n", int(ok.sum()), k=0)
    flush("returns")


# ------------------------------------------------------------------ item 5: occupation AI exposure
OCC_SRC = {
    "aioe.xlsx": "https://raw.githubusercontent.com/AIOE-Data/AIOE/main/AIOE_DataAppendix.xlsx",
    "gpt_occ.csv": "https://raw.githubusercontent.com/openai/GPTs-are-GPTs/main/data/occ_level.csv",
    "occ2010.xls": "https://www2.census.gov/programs-surveys/demo/guidance/industry-occupation/2010-occ-codes-with-crosswalk-from-2002-2011.xls",
    "occ1970_dd.zip": "https://www.ddorn.net/data/occ1970_occ1990dd.zip",
    "occ2000_dd.zip": "https://www.ddorn.net/data/occ2000_occ1990dd.zip",
    "occ2010_dd.zip": "https://www.ddorn.net/data/occ2010_occ1990dd.zip"}


def occ_scores():
    """AI exposure by Dorn's harmonized occ1990dd occupation: Felten, Raj and Seamans (2021) AIOE and Eloundou,
    Manning, Mishkin and Rock (2024) GPT exposure (human rating, beta = direct exposure + half of exposure with
    complementary tools), both by 2010 SOC, mapped to Census 2010 occupation codes (Census list) and on to occ1990dd
    (Autor and Dorn crosswalks); a simple mean over the SOC codes in each occ1990dd. Returns {vintage: {code: (aioe,
    gpt)}} for the PSID occupation vintages."""
    import subprocess
    import zipfile
    for f, u in OCC_SRC.items():
        fp = os.path.join(A.DL, f)
        if not os.path.exists(fp):
            subprocess.run(["curl", "-sfL", "-A", "Mozilla/5.0", "-o", fp, u], check=True)
        if f.endswith(".zip"):
            zipfile.ZipFile(fp).extractall(A.DL)
    ai = pd.read_excel(os.path.join(A.DL, "aioe.xlsx"), "Appendix A").rename(columns={"SOC Code": "soc", "AIOE": "aioe"})
    gp = pd.read_csv(os.path.join(A.DL, "gpt_occ.csv"))
    gp["soc"] = gp["O*NET-SOC Code"].str[:7]
    gp = gp.groupby("soc")["human_rating_beta"].mean().rename("gpt").reset_index()
    sc = ai[["soc", "aioe"]].merge(gp, on="soc", how="outer")
    cl = pd.read_excel(os.path.join(A.DL, "occ2010.xls"), "2010summ", header=None, dtype=str).iloc[3:, 1:3]
    cl.columns = ["soc", "c2010"]
    cl = cl.dropna()
    cl["soc"], cl["c2010"] = cl["soc"].str.strip(), cl["c2010"].str.strip()
    rows = []
    for r in cl.itertuples():
        stem = r.soc.rstrip("0X")                       # aggregated SOC (e.g. 11-2020, 51-30XX) -> prefix match
        m = sc[sc["soc"] == r.soc] if not r.soc.endswith(("0", "X")) or (sc["soc"] == r.soc).any() else sc[sc["soc"].str.startswith(stem)]
        if len(m):
            rows.append(dict(c2010=r.c2010, aioe=m["aioe"].mean(), gpt=m["gpt"].mean()))
    c10 = pd.DataFrame(rows)
    dd10 = pd.read_stata(os.path.join(A.DL, "occ2010_occ1990dd.dta"))
    dd10["c2010"] = dd10["occ"].astype(str).str.zfill(4)
    by_dd = c10.merge(dd10, on="c2010").groupby("occ1990dd")[["aioe", "gpt"]].mean()
    out = {}
    for vint, f in [("census1970", "occ1970_occ1990dd.dta"), ("census2000", "occ2000_occ1990dd.dta"), ("census2010", "occ2010_occ1990dd.dta")]:
        d = pd.read_stata(os.path.join(A.DL, f))
        d["code"] = d["occ"].astype(str).astype(int)
        d = d.merge(by_dd, left_on="occ1990dd", right_index=True)
        out[vint] = d.set_index("code")[["aioe", "gpt"]]
    put("occ.n_dd", len(by_dd), k=0)
    put("occ.corr", float(by_dd.corr().iloc[0, 1]))
    return out


def occ_block(H):
    sc = occ_scores()
    pan = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "occupation_code", "occupation_vintage"]).set_index(["person_id", "year"])
    key = pd.Series(list(zip(H["person_id"], H["t"] - 2)), index=H.index)
    oc, vt = key.map(pan["occupation_code"]), key.map(pan["occupation_vintage"]).astype(str)
    for m in ["aioe", "gpt"]:
        v = pd.Series(np.nan, index=H.index)
        for vint, tab in sc.items():
            sel = vt.str.startswith(vint) & oc.notna()
            v[sel] = oc[sel].astype(int).map(tab[m])
        H[m] = v
    D, dx, post = base(H, "sw", ["aioe", "gpt"])
    pm = post == 1
    put("occ.n", int(pm.sum()), k=0)
    put("occ.matched", float(pm.sum() / (H["t"] >= SPLIT).sum() * 100), k=0)
    rise, fall, pre = rise_cols(dx, post)
    y = A.yv(D, "loss30")
    for m in ["aioe", "gpt"]:
        x = D[m].to_numpy(float)
        th = pd.Series(x).groupby(D["t"].to_numpy()).transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False)).to_numpy()
        hi, lo = (th == 2).astype(float), (th == 0).astype(float)
        mid = 1 - hi - lo
        b, V, n = reg(D, y, [rise * lo, rise * mid, rise * hi, fall, pre, hi, mid])
        for i, nm in enumerate(["low", "mid", "high"]):
            put(f"occ.{m}.{nm}", b[i], np.sqrt(V[i, i]), n=int((pm & ([lo, mid, hi][i] == 1)).sum()),
                mean=float(y[pm & ([lo, mid, hi][i] == 1)].mean()))
        put(f"occ.{m}.hml", b[2] - b[0], np.sqrt(V[2, 2] + V[0, 0] - 2 * V[0, 2]))
        # band version: a large rise, by exposure third
        big = ((dx >= BIG) & pm).astype(float)
        b, V, n = reg(D, y, [big * lo, big * mid, big * hi, pre, hi, mid])
        for i, nm in enumerate(["low", "mid", "high"]):
            put(f"occ.{m}.big.{nm}", b[i], np.sqrt(V[i, i]), n=int((big * [lo, mid, hi][i]).sum()))
        # continuous: slope per standard deviation of exposure
        z = (x - x[pm].mean()) / x[pm].std()
        est(f"occ.{m}.inter", D, y, [rise * z, rise, fall, pre, z], boot=(m == "aioe"))
        for gname in ["gain30", "g_ann"]:
            yy = A.yv(D, gname)
            b, V, n = reg(D, yy, [rise * lo, rise * mid, rise * hi, fall, pre, hi, mid])
            put(f"occ.{m}.{gname}.high", b[2], np.sqrt(V[2, 2])), put(f"occ.{m}.{gname}.low", b[0], np.sqrt(V[0, 0]))
    flush("occ")


# ------------------------------------------------------------------ item 3: household income
FAM = "/mnt/project-files/psid/psid_family_year.parquet"


def hh_block(H):
    """The main and same-men results on household income as the project's income process defines it (Cocco, Gomes
    and Maenhout 2005: head and spouse labour income, unemployment and workers' compensation, Social Security, SSI,
    other welfare, child support, help from relatives: cgm_inc), for men who are the family head at t-2, t and t+2.
    Relative household income = log real cgm_inc minus a year-specific cubic in the head's age (fitted on male heads
    25-60 with cgm_inc above the same $2,000-of-1992 floor). The man's own earnings change in the same windows is
    reported alongside, so the difference is what the spouse and transfers absorb."""
    H, bus = hh_frame(H)
    _hh_estimates(H, bus)


def hh_frame(H):
    """H with relative household income attached: gh, gh4, gh6 (changes from t to t+2/4/6) and lossh."""
    pan = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "survey_year", "fid", "role", "sex", "age"])
    pan = pan[(pan["sex"] == 1) & (pan["role"] == "head")]
    fam = pd.read_parquet(FAM, columns=["year", "income_year", "fid", "cgm_inc", "buslab_h"]).rename(columns={"year": "survey_year"})
    cpi = pd.read_csv(tr.CPI).set_index("year")["cpi_u_2025"]
    floor = 2000.0 / cpi.loc[1992]
    X = pan.merge(fam, on=["survey_year", "fid"], how="inner")
    X["inc"] = X["cgm_inc"] / X["income_year"].map(cpi)
    X = X[X["age"].between(25, 60) & (X["inc"] >= floor)].copy()
    a = (X["age"].to_numpy(float) - 40) / 10
    X["r_hh"] = np.nan
    for y, idx in X.groupby("year").groups.items():
        S = X.loc[idx]
        aa = (S["age"].to_numpy(float) - 40) / 10
        M = np.column_stack([aa ** p for p in range(4)])
        ly = np.log(S["inc"].to_numpy(float))
        bb, *_ = np.linalg.lstsq(M, ly, rcond=None)
        X.loc[idx, "r_hh"] = ly - M @ bb
    r = X.set_index(["person_id", "year"])["r_hh"]
    bus = X.set_index(["person_id", "year"])["buslab_h"]
    at = lambda k: pd.Series(list(zip(H["person_id"], H["t"] + k)), index=H.index).map(r)
    H = H.assign(h_m2=at(-2), h_0=at(0), h_2=at(2), h_4=at(4), h_6=at(6))
    H["gh"], H["gh4"], H["gh6"] = H["h_2"] - H["h_0"], H["h_4"] - H["h_0"], H["h_6"] - H["h_0"]
    H["lossh"] = (H["gh"] <= -0.3).astype(float).where(H["gh"].notna())
    return H, bus


def _hh_estimates(H, bus):
    D, dx, post = base(H, "sw", ["gh", "h_m2"])
    pm = post == 1
    put("hh.n_post", int(pm.sum()), k=0)
    put("hh.rate", float(D["lossh"][pm].mean() * 100), k=1)
    put("hh.rate_own", float(D["loss30"][pm].mean() * 100), k=1)
    for spec, cols in [("rise", rise_cols(dx, post)), ("band", band_cols(dx, post))]:
        est(f"hh.{spec}.loss", D, D["lossh"].to_numpy(float) * 100, cols, boot=True)
        est(f"hh.{spec}.loss_own", D, D["loss30"].to_numpy(float) * 100, cols)
        est(f"hh.{spec}.mean", D, D["gh"].to_numpy(float) * 100, cols, k=1)
        est(f"hh.{spec}.mean_own", D, D["g"].to_numpy(float) * 100, cols, k=1)
        g, l = D["gh"].to_numpy(float) * 100, D["loss30"].to_numpy(float)
        # household income change of the men pushed into a large OWN-earnings loss (depth in household terms)
        ratio(D, g * l, l, cols, f"hh.{spec}.depth_of_own", k=0)
        ratio(D, D["g"].to_numpy(float) * 100 * l, l, cols, f"hh.{spec}.own_depth", k=0)
        for c in (50, 70):
            est(f"hh.{spec}.loss{c}", D, (D["gh"].to_numpy(float) <= -c / 100).astype(float) * 100, cols)
        _, qv, fd = ex.rif(g[pm], 0.10)
        est(f"hh.{spec}.p10", D, qv + (0.10 - (g <= qv)) / fd, cols, k=1)
    put("hh.ord.depth_of_own", float((D["gh"] * 100)[pm & (D["loss30"] == 1).to_numpy()].mean()), k=0)
    # same men followed: household-income depth of the extra own-earnings losers at 2, 4, 6 years
    D, dx, post = base(H, "sw", ["gh", "gh4", "gh6", "g4", "g6"])
    pm = post == 1
    l = D["loss30"].to_numpy(float)
    for spec, cols in [("rise", rise_cols(dx, post)), ("band", band_cols(dx, post))]:
        for h, c in [(2, "gh"), (4, "gh4"), (6, "gh6")]:
            ratio(D, D[c].to_numpy(float) * 100 * l, l, cols, f"hh.{spec}.path.{h}", k=0)
        for h in (4, 6):
            ratio(D, D[f"gh{h}"].to_numpy(float) * 100 * l, D["gh"].to_numpy(float) * 100 * l, cols, f"hh.{spec}.left.{h}", k=2)
    for h, c in [(2, "gh"), (4, "gh4"), (6, "gh6")]:
        put(f"hh.ord.path.{h}", float((D[c] * 100)[pm & (l == 1)].mean()), k=0)
    put("hh.path.n_post", int(pm.sum()), k=0)
    # sample check (item 10): men with business labour income at t-2 or t (a self-employment proxy, 1993 on)
    b_ = lambda k: pd.Series(list(zip(H["person_id"], H["t"] + k)), index=H.index).map(bus)
    H["bus"] = ((b_(-2).fillna(0) > 0) | (b_(0).fillna(0) > 0)).astype(float).where(b_(0).notna())
    D, dx, post = base(H, "sw", ["bus"])
    D = D[D["t"] >= 1994].reset_index(drop=True)
    dx, post = D["dx_sw"].to_numpy(float), np.ones(len(D))
    put("smp.bus.share", float(D["bus"].mean() * 100), k=1)
    keep = D["bus"].to_numpy() == 0
    Dk = D[keep].reset_index(drop=True)
    b, V, n = reg(Dk, A.yv(Dk, "loss30"), [np.maximum(dx[keep], 0), np.minimum(dx[keep], 0)])
    put("smp.nobus.loss30", b[0], np.sqrt(V[0, 0]), n=n)
    b, V, n = reg(D, A.yv(D, "loss30"), [np.maximum(dx, 0), np.minimum(dx, 0)])
    put("smp.bus94.loss30", b[0], np.sqrt(V[0, 0]), n=n)
    flush("hh")


# ------------------------------------------------------------------ item 10: the PSID self-employment item
def se_block(H):
    """Sample check with the PSID's own self-employment question (extract 7, J368162: "do you work for someone
    else, yourself, or what?" on the main job, asked at the interview after each earnings year; heads every wave,
    spouses 1976 and 1979 on). A window counts as self-employed if the man answered "self" or "both" at t-2 or at t.
    The main slope and the large-rise band are re-estimated on the windows where the item is known, with and without
    the self-employed, and with the earlier business-income proxy alongside on its own 1994+ head sample."""
    pan = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "self_employment"]).set_index(["person_id", "year"])["self_employment"]
    at = lambda k: pd.Series(list(zip(H["person_id"], H["t"] + k)), index=H.index).map(pan)
    s0, sm2 = at(0), at(-2)
    known = s0.notna() | sm2.notna()
    H = H.assign(se=((s0 >= 2) | (sm2 >= 2)).astype(float).where(known), se_self_only=((s0 == 3) | (sm2 == 3)).astype(float).where(known))
    D, dx, post = base(H, "sw")
    pm = post == 1
    put("se.known", float(D["se"].notna()[pm].mean() * 100), k=1)
    D, dx, post = base(H, "sw", ["se"])
    pm = post == 1
    put("se.share", float(D["se"][pm].mean() * 100), n=int(pm.sum()), k=1)
    put("se.share_self_only", float(D["se_self_only"][pm].mean() * 100), k=1)
    put("se.rate_se", float(D["loss30"][pm & (D["se"] == 1).to_numpy()].mean() * 100), k=1)
    put("se.rate_emp", float(D["loss30"][pm & (D["se"] == 0).to_numpy()].mean() * 100), k=1)
    y = A.yv(D, "loss30")
    est("se.all.slope", D, y, rise_cols(dx, post))
    est("se.all.big", D, y, band_cols(dx, post))
    keep = D["se"].to_numpy() == 0
    Dk = D[keep].reset_index(drop=True)
    yk = A.yv(Dk, "loss30")
    est("se.emp.slope", Dk, yk, rise_cols(dx[keep], post[keep]), boot=True)
    est("se.emp.big", Dk, yk, band_cols(dx[keep], post[keep]), boot=True)
    keep = D["se_self_only"].to_numpy() == 0
    Dk = D[keep].reset_index(drop=True)
    est("se.noselfonly.big", Dk, A.yv(Dk, "loss30"), band_cols(dx[keep], post[keep]))
    # the self-employed themselves: does the large-rise effect differ? (interaction on the band dummy)
    sev = D["se"].to_numpy(float)
    cols = band_cols(dx, post)
    est("se.inter.big", D, y, [cols[0] * sev] + cols + [sev])
    flush("selfemp")


# ------------------------------------------------------------------ item 7: a holdout for the choice of exposure
TIMINGS = [("L2", "t-4 to t-2"), ("L0", "t-2 to t"), ("D", "t to t+2"), ("c4", "t-2 to t+2"), ("pre4", "t-4 to t"),
           ("pre6", "t-6 to t"), ("lag4", "t-6 to t-2")]


def holdout_block(H):
    """Pick the timing of the software/sales change by the rule 'largest t-statistic for large losses in windows
    starting 1990-2005', then test only that timing on windows starting 2006-2022 (the holdout half). Each half is
    estimated on its own windows (no pre-1990 term), with the usual dummies."""
    H = H.copy()
    H["sw_pre4"] = H["sw_L0"] + H["sw_L2"]
    S, _ = ic.series()
    a = pd.Series(list(zip(H["bea_code_m2"], H["t"] - 2)), index=H.index).map(S["sw"])
    b_ = pd.Series(list(zip(H["bea_code_m2"], H["t"] - 6)), index=H.index).map(S["sw"])
    H["sw_lag4"] = a - b_
    H["sw_pre6"] = H["sw_L0"] + H["sw_lag4"]
    best, bt = None, -np.inf
    for nm, _ in TIMINGS:
        for half, (lo, hi) in [("h1", (1990, 2005)), ("h2", (2006, 2022))]:
            D = H[H[f"sw_{nm}"].notna() & H["t"].between(lo, hi)].reset_index(drop=True)
            x = D[f"sw_{nm}"].to_numpy(float)
            y = A.yv(D, "loss30")
            b, V, n = reg(D, y, [np.maximum(x, 0), np.minimum(x, 0)])
            put(f"ho.{nm}.{half}", b[0], np.sqrt(V[0, 0]), n=n)
            if half == "h1" and b[0] / np.sqrt(V[0, 0]) > bt:
                best, bt = nm, b[0] / np.sqrt(V[0, 0])
    put("ho.pick", [nm for nm, _ in TIMINGS].index(best), k=0)
    D = H[H[f"sw_{best}"].notna() & H["t"].between(2006, 2022)].reset_index(drop=True)
    x = D[f"sw_{best}"].to_numpy(float)
    est("ho.test", D, A.yv(D, "loss30"), [np.maximum(x, 0), np.minimum(x, 0)], boot=True)
    big = (x >= BIG).astype(float)
    est("ho.test.big", D, A.yv(D, "loss30"), [big, np.minimum(x, 0)], boot=True)
    # the PSID with one-year changes (annual interviews, windows starting 1990-1995), the horizon of the CPS test
    D = H[H["d2a"].notna() & H["dx_sw"].notna() & H["t"].between(1990, 1995)].reset_index(drop=True)
    x = D["dx_sw"].to_numpy(float)
    est("ho.psid1yr", D, (D["d2a"] <= -0.3).to_numpy(float) * 100, [np.maximum(x, 0), np.minimum(x, 0)])
    flush("holdout")


# ------------------------------------------------------------------ item 6: software by type
INV_URL = "https://apps.bea.gov/national/FA2004/Details/xls/detailnonres_inv1.xlsx"


def sw_type_series():
    """Software/sales split into purchased (prepackaged ENS1 + custom ENS2) and own-account (ENS3, which BEA builds
    mostly from the pay of the programmers who write it). Same gross-output denominators and group handling as the
    total; pseudo-industries take their parent industry's split (5110X: printing, as for its other values)."""
    import subprocess
    f = os.path.join(A.DL, "detailnonres_inv1.xlsx")
    os.makedirs(A.DL, exist_ok=True)
    if not os.path.exists(f):
        subprocess.run(["curl", "-sfL", "-A", "Mozilla/5.0", "-o", f, INV_URL], check=True)
    x = pd.read_excel(f, "Datasets")
    x = x.rename(columns={x.columns[0]: "series"})
    x["industry"], x["asset"] = x.series.str[3:7], x.series.str[8:].str.replace(".A", "", regex=False)
    x = x[x.asset.isin(["ENS1", "ENS2", "ENS3"])].drop(columns="series").melt(["industry", "asset"], var_name="year", value_name="v")
    x["year"] = x["year"].astype(int)
    x = x.pivot_table(index=["industry", "year"], columns="asset", values="v", aggfunc="sum")
    d = pd.read_csv(A.BEA)
    par = d["bea_code"].map(lambda c: "3230" if c == "5110X" else c[:-1] if c.endswith("X") else c)
    key = list(zip(par, d["year"]))
    tot = x.sum(axis=1)
    d["sh_pur"] = pd.Series(key, index=d.index).map((x["ENS1"] + x["ENS2"]) / tot)
    d["sh_own"] = pd.Series(key, index=d.index).map(x["ENS3"] / tot)
    chk = pd.Series(key, index=d.index).map(tot)
    ok = d["sw_inv"].notna() & chk.notna() & (d["year"] >= 1963) & ~d["bea_code"].str.endswith("X")
    put("swt.max_abs_diff", float((d.loc[ok, "sw_inv"] - chk[ok]).abs().max()), k=3)    # totals agree with the main file
    d["grp"] = d["go_group"].fillna(d["bea_code"]).astype(str)
    S = {}
    for nm in ["pur", "own"]:
        d[f"sw_{nm}"] = d["sw_inv"] * d[f"sh_{nm}"].fillna(0.0)
        g = d.groupby(["grp", "year"])[f"sw_{nm}"].transform("sum")
        S[nm] = pd.Series(np.where(d["go"].notna(), d[f"sw_{nm}"] / d["go"], g / d["go_den"]) * 100,
                          index=pd.MultiIndex.from_frame(d[["bea_code", "year"]]))
    S = tr.add_mix_series(pd.DataFrame(S))
    # private-economy totals
    agg = d[~d.bea_code.str.endswith("X")].groupby("year").agg(pur=("sw_pur", "sum"), own=("sw_own", "sum"))
    gd = d[~d.bea_code.str.endswith("X")].drop_duplicates(["go_group", "year"]).groupby("year")["go_den"].sum()
    return S, agg.div(gd, axis=0) * 100


def swtype_block(H, Gx):
    S, agg = sw_type_series()
    for y in (1990, 2000, 2010, 2022):
        put(f"swt.pur.{y}", agg.loc[y, "pur"]), put(f"swt.own.{y}", agg.loc[y, "own"])
    out = []
    for D0, ocs in [(H, ["loss30", "gain30", "g_ann"]), (Gx, ["drop_half"])]:
        D0 = D0.copy()
        ind = D0["bea_code_m2"]
        for nm in ["pur", "own"]:
            at = lambda k: pd.Series(list(zip(ind, D0["t"] + k)), index=D0.index).map(S[nm])
            D0[f"dx_{nm}"] = at(0) - at(-2)
        D = D0[D0[["dx_sw", "dx_pur", "dx_own"]].notna().all(axis=1)].reset_index(drop=True)
        post = (D["t"] >= SPLIT).to_numpy(float)
        xp, xo = D["dx_pur"].to_numpy(float), D["dx_own"].to_numpy(float)
        for oc in ocs:
            y = A.yv(D, oc)
            for nm, xx in [("pur", xp), ("own", xo)]:
                est(f"swt.{nm}.{oc}", D, y, rise_cols(xx, post), boot=(oc == "loss30"))
            cols = rise_cols(xp, post) + rise_cols(xo, post)
            b, V, n = reg(D, y, cols)
            put(f"swt.joint.pur.{oc}", b[0], np.sqrt(V[0, 0]), n=n)
            put(f"swt.joint.own.{oc}", b[3], np.sqrt(V[3, 3]), n=n)
            if oc == "loss30":
                pm = post == 1
                put("swt.sd.pur", float(xp[pm].std())), put("swt.sd.own", float(xo[pm].std()))
                put("swt.corr", float(np.corrcoef(xp[pm], xo[pm])[0, 1]))
                put("swt.big.pur", float((xp[pm] >= BIG).mean() * 100), k=1)
                put("swt.big.own", float((xo[pm] >= BIG).mean() * 100), k=1)
                for nm, xx in [("pur", xp), ("own", xo)]:
                    big = ((xx >= BIG) & pm).astype(float)
                    b, V, n = reg(D, y, [big, xx * (1 - post)])
                    put(f"swt.{nm}.big", b[0], np.sqrt(V[0, 0]), n=int(big.sum()))
    flush("swtype")


def stamp(script):
    """Record when the estimates were computed and from which worker panel (read by the report footer)."""
    import datetime
    import json
    f = os.path.join(tr.OUT, "ai_run.json")
    d = json.load(open(f)) if os.path.exists(f) else {}
    man = os.path.join(os.path.dirname(tr.PANEL), "MANIFEST.json")
    import subprocess
    root = os.path.dirname(os.path.dirname(HERE))
    commit = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", root, "status", "--porcelain", "--", "tech_risk/scripts"], capture_output=True,
                                text=True).stdout.strip())
    d[script] = dict(finished=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
                     panel_built=json.load(open(man))["built"][:10] if os.path.exists(man) else "unknown",
                     # provenance (review 2026-12-09): code commit, uncommitted script edits, blocks and run settings
                     commit=commit + ("+dirty" if dirty else ""), only=os.environ.get("ONLY", "all"),
                     nboot=os.environ.get("NBOOT", "9999"),
                     at=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    json.dump(d, open(f, "w"), indent=1, sort_keys=True)


# ------------------------------------------------------------------ added controls (Richard, 2026-12-09)
def controls_block(H):
    """The headline large-rise estimate and slope with extra controls, each measured before the window (row t-2):
    occupation (dummies for each Census occupation code within its coding vintage), union coverage of the origin
    industry (share covered, nearest year from 1983), and state of residence (dummies; region = Census region).
    Each alone and all together, on the windows where every control is known, with the baseline on that same sample."""
    A.WORKER = False                                   # this block compares with and without the worker controls
    pan = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "occupation_code", "occupation_vintage", "fid", "survey_year"])
    pan = pan.set_index(["person_id", "year"])
    key = pd.Series(list(zip(H["person_id"], H["t"] - 2)), index=H.index)
    occ = key.map(pan["occupation_code"])
    vint = key.map(pan["occupation_vintage"]).astype(str)
    H["occ_cell"] = (vint + ":" + occ.astype("Int64").astype(str)).where(occ.notna())
    fam = pd.read_parquet(os.path.join(os.path.dirname(tr.PANEL), "psid_family_year.parquet"), columns=["year", "fid", "state_fips"])
    st = fam.dropna().drop_duplicates(["year", "fid"]).set_index(["year", "fid"])["state_fips"]
    fk = pd.Series(list(zip(key.map(pan["survey_year"]), key.map(pan["fid"]))), index=H.index)
    H["state"] = fk.map(st)
    un = pd.read_csv(os.path.join(tr.OUT, "union_density_bea.csv")).set_index(["bea_code", "year"])["union_cov"]
    yr = (H["t"] - 2).clip(lower=1983)
    H["union"] = pd.Series(list(zip(H["bea_code_m2"], yr)), index=H.index).map(un).astype(float)
    REG = {**{s_: 1 for s_ in (9, 23, 25, 33, 44, 50, 34, 36, 42)}, **{s_: 2 for s_ in (17, 18, 26, 39, 55, 19, 20, 27, 29, 31, 38, 46)},
           **{s_: 4 for s_ in (4, 8, 16, 30, 32, 35, 49, 56, 2, 6, 15, 41, 53)}}
    H["region"] = H["state"].map(lambda v: REG.get(int(v), 3) if np.isfinite(v) else np.nan)
    D, dx, post = base(H, "sw")
    pm = post == 1
    ok = D[["occ_cell", "state", "union"]].notna().all(axis=1).to_numpy()
    put("ctl.share", float((ok & pm).sum() / pm.sum() * 100), k=1)          # windows from 1990 with every control known
    for c in ["occ_cell", "state", "union"]:
        put(f"ctl.known.{c}", float(D.loc[pm, c].notna().mean() * 100), k=1)
    put("ctl.n_occ", int(D["occ_cell"].nunique()), k=0)
    put("ctl.n_state", int(D["state"].nunique()), k=0)
    # same windows as the headline: a missing control gets its own category (union: 0 plus a missing dummy)
    dum = lambda c: [v for v in pd.get_dummies(D[c], drop_first=True, dummy_na=True, dtype=float).to_numpy().T]
    um = D["union"].isna().to_numpy(float)
    union = [D["union"].fillna(0).to_numpy(float), um]
    sets = {"base": [], "occ": dum("occ_cell"), "union": union, "region": dum("region"), "state": dum("state"),
            "all": dum("occ_cell") + union + dum("state")}
    y = A.yv(D, "loss30")
    for nm, ex_ in sets.items():
        bc = band_cols(dx, post)
        est(f"ctl.{nm}.band", D, y, bc, boot=(nm in ("base", "all")), extra=ex_)
        est(f"ctl.{nm}.rise", D, y, rise_cols(dx, post), boot=(nm in ("base", "all")), extra=ex_)
        print("  ", nm, flush=True)
    A.WORKER = True
    flush("ctl")


# ------------------------------------------------------------------ reviewer notes: numerator vs denominator, window, persistence
def rev_block(H):
    """Three checks asked for by readers. (1) Software spending against gross output (the denominator): the two-year
    change split into a spending part and a sales part, each with rises and falls separate; the same in log changes;
    large rises split by which part drove them; large rises with flexible output-growth controls. (2) The length and
    placement of the window over which the rise is measured (1-6 years ending at t; windows ending before and after t).
    (3) What the persistence estimates can say: bootstrap tests that the share of the extra loss still there at 4 and
    6 years is 0 (all temporary), 1 (all permanent) or the ordinary losers' share."""
    S, P = ic.series()
    at = lambda D, ser, k: pd.Series(list(zip(D["bea_code_m2"], D["t"] + k)), index=D.index).map(ser)
    # (1) numerator and denominator
    D, dx, post = base(H, "sw", ["sw_num", "sw_den", "dlgo2"])
    y = A.yv(D, "loss30")
    num, den = D["sw_num"].to_numpy(float), D["sw_den"].to_numpy(float)
    put("rev.n_parts", int(post.sum()), k=0)
    put("rev.share_num", float(np.mean(np.abs(num[post == 1]) > np.abs(den[post == 1])) * 100), k=0)
    cols = [np.maximum(num, 0) * post, np.minimum(num, 0) * post, np.maximum(den, 0) * post, np.minimum(den, 0) * post,
            dx * (1 - post)]
    b, V = est("rev.num_up", D, y, cols, i=0, boot=True)
    est("rev.den_up", D, y, cols, i=2, boot=True)
    put("rev.num_dn", b[1], np.sqrt(V[1, 1])), put("rev.den_dn", b[3], np.sqrt(V[3, 3]))
    put("rev.num_minus_den", b[0] - b[2], np.sqrt(V[0, 0] + V[2, 2] - 2 * V[0, 2]))
    # log changes of spending and of gross output (per 10 log points)
    D2 = D.copy()
    D2["dls"] = (at(D2, P["lsw"], 0) - at(D2, P["lsw"], -2)) * 100
    D2 = D2[D2["dls"].notna() & np.isfinite(D2["dls"])].reset_index(drop=True)
    dx2, p2 = D2["dx_sw"].to_numpy(float), (D2["t"] >= SPLIT).to_numpy(float)
    ls, lg = D2["dls"].to_numpy(float) / 10, D2["dlgo2"].to_numpy(float) / 10
    y2 = A.yv(D2, "loss30")
    b, V = est("rev.log_sw", D2, y2, [ls * p2, lg * p2, dx2 * (1 - p2)], i=0, boot=True)
    est("rev.log_go", D2, y2, [ls * p2, lg * p2, dx2 * (1 - p2)], i=1, boot=True)
    put("rev.log_sum", b[0] + b[1], np.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1]))
    # large rises by what drove them, against the flat group (other bands as in the headline)
    bc = band_cols(dx, post)
    big = bc[0]
    spend = big * (num >= den).astype(float)               # spending part at least as large as the sales part
    sales = big * (num < den).astype(float)
    put("rev.n_big_spend", int(spend.sum()), k=0), put("rev.n_big_sales", int(sales.sum()), k=0)
    est("rev.big_spend", D, y, [spend, sales] + bc[1:], i=0, boot=True)
    est("rev.big_sales", D, y, [spend, sales] + bc[1:], i=1)
    # large rises where output grew; and with output-growth fifths (by year) as controls
    grew = (D["dlgo2"].to_numpy(float) > 0).astype(float)
    put("rev.n_big_grew", int((big * grew).sum()), k=0)
    est("rev.big_grew", D, y, [big * grew, big * (1 - grew)] + bc[1:], i=0, boot=True)
    est("rev.big_fell", D, y, [big * grew, big * (1 - grew)] + bc[1:], i=1)
    q = D.groupby("t")["dlgo2"].transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False))
    Q = pd.get_dummies(q.astype(int), drop_first=True).to_numpy(float)
    est("rev.big_gofifths", D, y, bc, i=0, boot=True, extra=[Q[:, j] for j in range(Q.shape[1])])
    lgp = D["dlgo2"].to_numpy(float) / 10
    est("rev.big_golin", D, y, bc, i=0, extra=[lgp * post, lgp ** 2 * post / 10, lgp * (1 - post)])
    # spending-only large rise: spending up 0.3+ pts of (end-year) sales, whatever sales did
    bn = ((num >= BIG).astype(float)) * post
    put("rev.n_numonly", int(bn.sum()), k=0)
    est("rev.big_numonly", D, y, [bn, dx * (1 - post)], i=0, boot=True)
    # software and R&D rises in one regression (same windows)
    Dj, dj, pj = base(H, "sw", ["dx_rdgo"])
    dr = Dj["dx_rdgo"].to_numpy(float)
    cj = rise_cols(dj, pj) + rise_cols(dr, pj)
    est("rev.joint_sw", Dj, A.yv(Dj, "loss30"), cj, i=0, boot=True)
    est("rev.joint_rd", Dj, A.yv(Dj, "loss30"), cj, i=3, boot=True)
    put("rev.corr_sw_rd", float(np.corrcoef(dj[pj == 1], dr[pj == 1])[0, 1]), k=2)
    print("  rev parts", flush=True)
    # (2) window length and placement
    lv = S["sw"]
    for k in (1, 2, 3, 4, 5, 6):
        H2 = H.copy()
        H2["xk"] = at(H2, lv, 0) - at(H2, lv, -k)
        D, _, post = base(H2, "sw", ["xk"])
        x = D["xk"].to_numpy(float)
        yk = A.yv(D, "loss30")
        est(f"rev.win{k}", D, yk, [np.maximum(x, 0) * post, np.minimum(x, 0) * post, x * (1 - post)], boot=k in (1, 3))
        c = BIG * k / 2                                       # same pace per year as 0.3 over two years
        flat = np.abs(x) <= 0.03 * k / 2
        bigk = (x >= c).astype(float) * post
        oth = [A.inband(x, c * lo / BIG, c * hi / BIG).astype(float) * post for lo, hi in [(0.03, 0.1), (0.1, BIG)]] + \
              [((x < -0.03 * k / 2) & (x >= -0.1 * k / 2)).astype(float) * post, (x < -0.1 * k / 2).astype(float) * post]
        est(f"rev.winbig{k}", D, yk, [bigk] + oth + [x * (1 - post)])
        put(f"rev.winbig{k}.n", int(bigk.sum()), k=0)
        put(f"rev.winbig{k}.cut", c, k=2)
        del H2
    for nm, (a_, z_) in {"m3m1": (-3, -1), "m4m2": (-4, -2), "m1p1": (-1, 1), "p0p2": (0, 2), "m1m0": (-1, 0),
                         "m2m1": (-2, -1)}.items():
        H2 = H.copy()
        H2["xk"] = at(H2, lv, z_) - at(H2, lv, a_)
        D, _, post = base(H2, "sw", ["xk"])
        x = D["xk"].to_numpy(float)
        est(f"rev.place.{nm}", D, A.yv(D, "loss30"), [np.maximum(x, 0) * post, np.minimum(x, 0) * post, x * (1 - post)])
        del H2
    print("  rev windows", flush=True)
    # (3) persistence tests (slope and large-rise versions)
    D, dx, post = base(H, "sw", ["g4", "g6"])
    l2 = D["loss30"].to_numpy(float)
    g = {h: D[c].to_numpy(float) * 100 for h, c in [(2, "g"), (4, "g4"), (6, "g6")]}
    o = (post == 1) & (l2 == 1)
    for spec, cols in [("rise", rise_cols(dx, post)), ("band", band_cols(dx, post))]:
        for h in (4, 6):
            num_, den_ = g[h] * l2, g[2] * l2
            ordl = float(g[h][o].mean() / g[2][o].mean())
            for nm, r in [("zero", 0.0), ("one", 1.0), ("ord", ordl)]:
                p, _, _ = A.wild(D, num_ - r * den_, cols[0], cols[1:], f"rev.pt.{spec}.{h}.{nm}")
                put(f"rev.pt.{spec}.{h}.{nm}", p, k=3)
            print("  rev persist", spec, h, flush=True)
    # still 30+ below at 6 years (the probability), slope and large-rise
    D6 = D[D["loss30_6"].notna()].reset_index(drop=True) if "loss30_6" in D else None
    if D6 is not None:
        d6, p6 = D6["dx_sw"].to_numpy(float), (D6["t"] >= SPLIT).to_numpy(float)
        est("rev.l6.rise", D6, D6["loss30_6"].to_numpy(float) * 100, rise_cols(d6, p6), boot=True)
        est("rev.l6.band", D6, D6["loss30_6"].to_numpy(float) * 100, band_cols(d6, p6), boot=True)
        est("rev.l2same.band", D6, A.yv(D6, "loss30"), band_cols(d6, p6))
    flush("rev")


# ------------------------------------------------------------------ reader question: work span, exits, tenure
def work_block(H, Gx):
    """What happens to men's attachment to work after a large rise. From the worker panel: interview status at the end of
    the window (row t+2; also t+4, t+6), annual hours of zero, and leaving the survey. Status codes (PSID): 1 working,
    2 temporarily laid off, 3 unemployed, 4 retired, 5 disabled, 6 keeping house, 7 student, 8 other. Involuntary-ish
    = laid off or unemployed (2, 3); voluntary-ish = retired, keeping house or student (4, 6, 7); disabled (5) apart.
    Also years in the origin industry before t-2 (industry tenure; the PSID extracts carry no employer tenure) as a split."""
    pan = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "emp_status_interview", "annual_hours", "bea_code"],
                      low_memory=False)
    pan = pan.drop_duplicates(["person_id", "year"]).set_index(["person_id", "year"])
    D, dx, post = base(Gx, "sw")
    pid = D["person_id"].to_numpy()
    bc = band_cols(dx, post)
    put("wk.n", int(post.sum()), k=0)
    for h in (2, 4, 6):
        key = pd.MultiIndex.from_arrays([pid, D["t"].to_numpy() + h])
        st = pan["emp_status_interview"].reindex(key).to_numpy()
        hr = pan["annual_hours"].reindex(key).to_numpy()
        seen = ~np.isnan(st) | ~np.isnan(hr)
        outs = {"left": (~seen).astype(float) if h > 2 else np.full(len(D), np.nan),
                "notwork": np.where(np.isnan(st), np.nan, (~np.isin(st, [1, 2])).astype(float)),
                "invol": np.where(np.isnan(st), np.nan, np.isin(st, [2, 3]).astype(float)),
                "vol": np.where(np.isnan(st), np.nan, np.isin(st, [4, 6, 7]).astype(float)),
                "retired": np.where(np.isnan(st), np.nan, (st == 4).astype(float)),
                "disabled": np.where(np.isnan(st), np.nan, (st == 5).astype(float)),
                "zerohrs": np.where(np.isnan(hr), np.nan, (hr <= 0).astype(float))}
        for nm, y in outs.items():
            if h > 2 and nm in ("disabled",):
                continue
            ok = ~np.isnan(y)
            if not ok.any():
                continue
            Dk = D[ok].reset_index(drop=True)
            yk = y[ok] * 100
            dk, pk = dx[ok], post[ok]
            boot = h == 2 and nm in ("notwork", "invol", "vol", "zerohrs")
            est(f"wk.{nm}.{h}.rise", Dk, yk, rise_cols(dk, pk), boot=boot)
            est(f"wk.{nm}.{h}.band", Dk, yk, band_cols(dk, pk))
            if h in (2, 6) and nm in ("notwork", "invol", "vol", "retired"):
                old = (Dk["age_0"].to_numpy(float) >= 50) if "age_0" in Dk else None
                if old is not None and old.sum() > 500:
                    Do = Dk[old].reset_index(drop=True)
                    est(f"wk.{nm}.{h}.rise50", Do, yk[old], rise_cols(dk[old], pk[old]))
        print("  work", h, flush=True)
    # industry tenure before t-2: years the man was continuously in his t-2 industry (rows back while same bea_code)
    ind = pan["bea_code"]
    D2, dx2, post2 = base(H, "sw")
    ten = np.zeros(len(D2))
    cur = D2["t"].to_numpy() - 2
    code = ind.reindex(pd.MultiIndex.from_arrays([D2["person_id"].to_numpy(), cur])).to_numpy()
    alive = pd.notna(code)
    for back in range(1, 31):
        yr = cur - back
        c = ind.reindex(pd.MultiIndex.from_arrays([D2["person_id"].to_numpy(), yr])).to_numpy()
        missing = pd.isna(c)
        same = (~missing) & (c == code)
        ten = np.where(alive & same, back, ten)
        alive = alive & (same | (missing & (yr >= 1997) & (yr % 2 == 1)))  # odd-year gaps after 1997 are not breaks
        if not alive.any():
            break
    put("wk.ten.median", float(np.median(ten[post2 == 1])), k=0)
    long_ = (ten >= 6).astype(float)
    put("wk.ten.share_long", float(long_[post2 == 1].mean() * 100), k=0)
    y = A.yv(D2, "loss30")
    cb = band_cols(dx2, post2)
    b, V = est("wk.ten.big_long", D2, y, [cb[0] * long_, cb[0] * (1 - long_)] + cb[1:] + [long_], i=0)
    est("wk.ten.big_short", D2, y, [cb[0] * long_, cb[0] * (1 - long_)] + cb[1:] + [long_], i=1)
    put("wk.ten.big_diff", b[0] - b[1], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
    cr = rise_cols(dx2, post2)
    b, V = est("wk.ten.rise_long", D2, y, [cr[0] * long_, cr[0] * (1 - long_)] + cr[1:] + [long_], i=0)
    est("wk.ten.rise_short", D2, y, [cr[0] * long_, cr[0] * (1 - long_)] + cr[1:] + [long_], i=1)
    put("wk.ten.rise_diff", b[0] - b[1], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
    # extract 8 (J368180): reasons a job ended, employer tenure, own union coverage (heads)
    jf = os.path.join(os.path.dirname(tr.PANEL), "psid_jobreasons_family_year.parquet")
    if os.path.exists(jf):
        jr = pd.read_parquet(jf).set_index(["survey_year", "fid"])
        pw = pd.read_csv(tr.PANEL, usecols=["person_id", "year", "fid", "survey_year", "role"], low_memory=False)
        pw = pw.drop_duplicates(["person_id", "year"]).set_index(["person_id", "year"])

        def fam(D_, k, col):
            key = pd.MultiIndex.from_arrays([D_["person_id"].to_numpy(), D_["t"].to_numpy() + k])
            r = pw.reindex(key)
            head = (r["role"].astype(str).str.lower().str.startswith("head") | (r["role"].astype(str) == "1")).to_numpy()
            v = jr[col].reindex(pd.MultiIndex.from_arrays([r["survey_year"].to_numpy(), r["fid"].to_numpy()])).to_numpy()
            return np.where(head, v, np.nan)
        D, dx, post = base(Gx, "sw")
        for col in ("displaced", "quit", "job_ended"):
            v = np.vstack([fam(D, k, col) for k in (0, 1, 2)])     # interviews after earnings years t, t+1, t+2
            seen = ~np.isnan(v).all(axis=0)
            y = np.where(seen, np.nanmax(np.where(np.isnan(v), -1, v), axis=0), np.nan) * 100
            ok = ~np.isnan(y)
            Dk, yk, dk, pk = D[ok].reset_index(drop=True), y[ok], dx[ok], post[ok]
            est(f"jr.{col}.rise", Dk, yk, rise_cols(dk, pk), boot=True)
            est(f"jr.{col}.band", Dk, yk, band_cols(dk, pk))
        # does tenure with the employer fall after a rise? tenure reported at the interview after earnings year t+h
        for h in (2, 6):
            te = fam(D, h, "tenure_years")
            for nm, y in [("years", te), ("new", np.where(np.isnan(te), np.nan, (te < 3).astype(float) * 100))]:
                ok = ~np.isnan(y)
                if ok.sum() < 500:
                    continue
                Dk, yk, dk, pk = D[ok].reset_index(drop=True), y[ok], dx[ok], post[ok]
                est(f"jr.tenend.{nm}.{h}.rise", Dk, yk, rise_cols(dk, pk), boot=h == 2)
                est(f"jr.tenend.{nm}.{h}.band", Dk, yk, band_cols(dk, pk))
            if h == 2:
                put("jr.tenend.median", float(np.nanmedian(te[post == 1])), k=1)
        # large losses with and without a displacement (H windows)
        D2, dx2, post2 = base(H, "sw")
        v = np.vstack([fam(D2, k, "displaced") for k in (0, 1, 2)])
        seen = ~np.isnan(v).all(axis=0)
        dsp = np.where(seen, np.nanmax(np.where(np.isnan(v), -1, v), axis=0), np.nan)
        ok = ~np.isnan(dsp)
        D3, l = D2[ok].reset_index(drop=True), D2["loss30"].to_numpy(float)[ok]
        d3, p3, ds = dx2[ok], post2[ok], dsp[ok]
        put("jr.n_head_windows", int(p3.sum()), k=0)
        put("jr.share_loss_disp", float(ds[(p3 == 1) & (l == 1)].mean() * 100), k=0)
        for nm, y in [("loss_disp", l * ds * 100), ("loss_nodisp", l * (1 - ds) * 100), ("loss_all", l * 100)]:
            est(f"jr.{nm}.rise", D3, y, rise_cols(d3, p3), boot=nm != "loss_all")
            est(f"jr.{nm}.band", D3, y, band_cols(d3, p3))
        # employer tenure and own union coverage at t-2 (interview after earnings year t-2)
        ten = fam(D2.assign(t=D2["t"] - 2), 0, "tenure_years")
        uc = fam(D2.assign(t=D2["t"] - 2), 0, "union_cov")
        tt = ten[post2 == 1]
        put("jr.ten_median", float(np.nanmedian(tt)), k=1), put("jr.ten_known", float(np.mean(~np.isnan(tt)) * 100), k=0)
        y2 = A.yv(D2, "loss30")
        cb = band_cols(dx2, post2)
        okt = ~np.isnan(ten)
        lg = (ten >= 5).astype(float)
        Dt, yt = D2[okt].reset_index(drop=True), y2[okt]
        cbt = [c[okt] for c in cb]
        lgt = lg[okt]
        put("jr.ten_share_long", float(lgt.mean() * 100), k=0)
        b, V = est("jr.ten.big_long", Dt, yt, [cbt[0] * lgt, cbt[0] * (1 - lgt)] + cbt[1:] + [lgt], i=0)
        est("jr.ten.big_short", Dt, yt, [cbt[0] * lgt, cbt[0] * (1 - lgt)] + cbt[1:] + [lgt], i=1)
        put("jr.ten.big_diff", b[0] - b[1], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
        oku = ~np.isnan(uc)
        Du, yu = D2[oku].reset_index(drop=True), y2[oku]
        cbu, u = [c[oku] for c in cb], uc[oku]
        put("jr.union_share", float(np.mean(u[post2[oku] == 1]) * 100), k=0)
        b, V = est("jr.union.big_cov", Du, yu, [cbu[0] * u, cbu[0] * (1 - u)] + cbu[1:] + [u], i=0)
        est("jr.union.big_not", Du, yu, [cbu[0] * u, cbu[0] * (1 - u)] + cbu[1:] + [u], i=1)
        put("jr.union.big_diff", b[0] - b[1], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
        est("jr.union.ctl_band", Du, yu, cbu + [u], i=0, boot=True)
    flush("work")


# ------------------------------------------------------------------ open gaps: state unemployment; entrants against incumbents
def gaps_block(H):
    """(a) State unemployment (BLS LAUS annual averages, state of residence at t-2): as a control in the main estimate,
    and the job-market split redone on the state rate (level, and relative to the national rate that year).
    (b) Incumbents: the main estimate for men in the same industry at t-2 and t, and by industry tenure.
    (c) Entrants: men whose industry at t differs from t-2, with the industry they joined as the industry (exposure,
    dummies and clusters all on the joined industry), against entrants to other industries."""
    su = pd.read_csv(os.path.join(tr.OUT, "state_unemp.csv")).set_index(["state_fips", "year"])["ur"]
    nu = pd.read_csv(os.path.join(tr.OUT, "unrate_annual.csv")).set_index("year")["unrate"]
    D, dx, post = base(H, "sw")
    pm = post == 1
    st = D["state_ctl"].to_numpy(float)
    st = np.where(st > 0, st, np.nan)
    Us = pd.Series(list(zip(st, D["t"])), index=D.index).map(su).to_numpy(float)
    Us_m2 = pd.Series(list(zip(st, D["t"] - 2)), index=D.index).map(su).to_numpy(float)
    Un = D["t"].map(nu).to_numpy(float)
    has = np.isfinite(Us)
    put("gp.su_cover", float(has[pm].mean() * 100), k=0)
    put("gp.su_corr_nat", float(np.corrcoef(Us[has & pm], Un[has & pm])[0, 1]), k=2)
    rel = Us - Un
    put("gp.su_rel_sd", float(np.nanstd(rel[pm])), k=2)
    # (a1) state rate at t and t-2 and its change as controls
    ok = has & np.isfinite(Us_m2)
    Dk, dk, pk = D[ok].reset_index(drop=True), dx[ok], post[ok]
    ctl = [Us[ok], Us[ok] - Us_m2[ok]]
    for oc in ["loss30", "g_ann"]:
        y = A.yv(Dk, oc)
        est(f"gp.sctl.{oc}.band", Dk, y, band_cols(dk, pk), boot=oc == "loss30", extra=ctl)
        est(f"gp.sctl.{oc}.rise", Dk, y, rise_cols(dk, pk), boot=oc == "loss30", extra=ctl)
        est(f"gp.sbase.{oc}.band", Dk, y, band_cols(dk, pk))
        est(f"gp.sbase.{oc}.rise", Dk, y, rise_cols(dk, pk))
    # (a2) the split on state slack: level above the median of window start years from 1990, and above the national rate
    Dk2, dk2, pk2 = D[has].reset_index(drop=True), dx[has], post[has]
    Uk, rk = Us[has], rel[has]
    med = float(np.median(Uk[pk2 == 1]))
    put("gp.su_median", med, k=1)
    for nm, sl in [("lvl", (Uk >= med).astype(float)), ("rel", (rk >= 0).astype(float))]:
        put(f"gp.{nm}.share_slack", float(sl[pk2 == 1].mean() * 100), k=0)
        rise, fall, pre = rise_cols(dk2, pk2)
        big = ((dk2 >= BIG) & (pk2 == 1)).astype(float)
        for oc in ["loss30", "gain30", "g_ann"]:
            y = A.yv(Dk2, oc)
            b, V, n = reg(Dk2, y, [rise * (1 - sl), rise * sl, fall, pre, sl * pk2])
            put(f"gp.{nm}.{oc}.tight", b[0], np.sqrt(V[0, 0]), n=int(((pk2 == 1) & (sl == 0)).sum()))
            put(f"gp.{nm}.{oc}.slack", b[1], np.sqrt(V[1, 1]), n=int(((pk2 == 1) & (sl == 1)).sum()))
            put(f"gp.{nm}.{oc}.diff", b[1] - b[0], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
            b, V, n = reg(Dk2, y, [big * (1 - sl), big * sl, pre, sl * pk2])
            put(f"gp.{nm}.{oc}.big_tight", b[0], np.sqrt(V[0, 0]))
            put(f"gp.{nm}.{oc}.big_slack", b[1], np.sqrt(V[1, 1]))
            put(f"gp.{nm}.{oc}.big_diff", b[1] - b[0], np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
    print("  gaps: state done", flush=True)
    # (b) incumbents: same industry at t-2 and t
    o, i0 = D["bea_code_m2"].astype(str), D["bea_code_0"]
    inc = (i0.notna() & (i0.astype(str) == o)).to_numpy()
    ent = (i0.notna() & (i0.astype(str) != o)).to_numpy()
    put("gp.share_inc", float(inc[pm].mean() * 100), k=0)
    put("gp.share_ent", float(ent[pm].mean() * 100), k=0)
    Di, di, pi_ = D[inc].reset_index(drop=True), dx[inc], post[inc]
    for oc in ["loss30", "gain30", "g_ann"]:
        y = A.yv(Di, oc)
        est(f"gp.inc.{oc}.band", Di, y, band_cols(di, pi_), boot=oc == "loss30")
        est(f"gp.inc.{oc}.rise", Di, y, rise_cols(di, pi_))
    # (c) entrants: the joined industry is the industry
    S, _ = ic.series()
    E = D[ent].copy()
    E["bea_code_m2"] = E["bea_code_0"]
    E = ic.attach(E, S)
    E["dx_sw"] = E["sw_L0"]
    De, de, pe = base(E, "sw")
    put("gp.ent.n", int(pe.sum()), k=0)
    put("gp.ent.n_big", int(((de >= BIG) & (pe == 1)).sum()), k=0)
    for oc in ["loss30", "gain30", "g_ann"]:
        y = A.yv(De, oc)
        est(f"gp.ent.{oc}.band", De, y, band_cols(de, pe), boot=oc == "loss30")
        est(f"gp.ent.{oc}.rise", De, y, rise_cols(de, pe), boot=oc == "loss30")
    # entrants with the industry they left as the industry (the main design on the same men), for comparison
    Do, do_, po = D[ent].reset_index(drop=True), dx[ent], post[ent]
    for oc in ["loss30"]:
        y = A.yv(Do, oc)
        est(f"gp.entorig.{oc}.band", Do, y, band_cols(do_, po))
    flush("gaps")


def main():
    only = os.environ.get("ONLY", "")
    run = lambda k: not only or k in only.split(",")
    W, Gx, H = A.prepare_all(1)
    os.makedirs(A.DL, exist_ok=True)
    for nm, fn in [("cut", lambda: cut_block(H)), ("recov", lambda: recov_block(H)), ("sizeq", lambda: sizeq_block(H)), ("cycle", lambda: cycle_block(H)),
                   ("sample", lambda: sample_block(H)), ("swtype", lambda: swtype_block(H, Gx)),
                   ("holdout", lambda: holdout_block(H)), ("returns", lambda: returns_block(H)),
                   ("occ", lambda: occ_block(H)), ("hh", lambda: hh_block(H)), ("bargain", lambda: bargain_block(H, Gx)),
                   ("selfemp", lambda: se_block(H)), ("ctl", lambda: controls_block(H)), ("rev", lambda: rev_block(H)), ("work", lambda: work_block(H, Gx)), ("gaps", lambda: gaps_block(H))]:
        if run(nm):
            fn()
    if run("dollars"):
        dollars_block()
    stamp("ai_review.py")


if __name__ == "__main__":
    main()
