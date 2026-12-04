"""Build the change-framed report "When technology intensity rises" (rising industry technology intensity, earnings
risk and the AI question) from tech_risk/output/ai_*.csv and a few existing tables. Separate from build_report.py:
the main report and its template are not touched.

Charts are static inline SVG written here (colours from CSS variables, so light and dark themes both work; hover
text from <title>). Numbers quoted in the text come from the tables through {v:key} tokens, so text and tables
cannot drift apart. Sections, figures and tables are numbered with build_report.number().

Usage: python3 -I tech_risk/scripts/build_ai_report.py   -> tech_risk/ai_change_report.html
"""
import html as H
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_report import number  # noqa: E402

TR = os.path.dirname(HERE)
OUT = os.path.join(TR, "output")
PAGE = os.path.join(TR, "ai_change_report.html")
TEMPLATE = os.path.join(HERE, "ai_report_template.html")
rd = lambda f: pd.read_csv(os.path.join(OUT, f))

OUTLAB = {"loss30": "Large loss (30+ log points)", "loss20": "Loss of 20+ log points", "drop_half": "Earnings halve, incl. exits",
          "exit": "Exit (earnings below the floor)", "switched": "Changes industry", "gain30": "Large gain (30+ log points)",
          "sq": "Volatility (squared change)", "g_ann": "Average growth (% a year)"}
UNIT = {"sq": "", "g_ann": " % a year"}


def f(x, k=1, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "&ndash;"
    if round(x, k) == 0:
        x = 0.0
    s = f"{x:+.{k}f}" if sign and x != 0 else f"{x:.{k}f}"
    return s.replace("-", "&minus;")


def coef_cell(b, se, k=2):
    t = b / se if se else 0
    cls = ' class="sig"' if abs(t) >= 2 else ""
    return f'<td{cls}>{f(b, k, True)} <span class="small">({f(se, k)})</span></td>'


# ------------------------------------------------------------------ SVG helpers
def svg_open(w, h, label):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{H.escape(label)}" '
            f'preserveAspectRatio="xMinYMin meet" style="width:100%;height:auto;max-width:{w}px">')


def ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** np.floor(np.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    a = np.ceil(lo / step) * step
    return [round(v, 6) for v in np.arange(a, hi + step * 0.001, step)]


def dotwhisker(rows, label, xlab, w=640, series=None, ref=0.0, lw=230):
    """rows: dicts label, est, se, series (optional), group (optional header). Horizontal dot + 95% interval."""
    rowh, top, bot = 30, 14, 46
    items = []
    for r in rows:
        if r.get("header"):
            items.append(("h", r))
        else:
            items.append(("r", r))
    h = top + bot + rowh * len(items)
    lo = min([r["est"] - 1.96 * r["se"] for k, r in items if k == "r"] + [ref])
    hi = max([r["est"] + 1.96 * r["se"] for k, r in items if k == "r"] + [ref])
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad
    x0, x1 = lw, w - 16
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    s = [svg_open(w, h, label)]
    for t in ticks(lo, hi):
        s.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 6}" y2="{h - bot + 4}"/>')
        s.append(f'<text x="{X(t):.1f}" y="{h - bot + 20}" text-anchor="middle">{f(t, 1 if abs(t) < 10 and t != int(t) else 0)}</text>')
    s.append(f'<line class="axis" x1="{X(ref):.1f}" x2="{X(ref):.1f}" y1="{top - 6}" y2="{h - bot + 4}"/>')
    s.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{h - 8}" text-anchor="middle">{xlab}</text>')
    for i, (k, r) in enumerate(items):
        y = top + rowh * i + rowh / 2
        if k == "h":
            s.append(f'<text class="lab" x="0" y="{y + 5:.1f}" style="font-weight:800">{H.escape(r["label"])}</text>')
            continue
        cls = r.get("series", "s1")
        a, b = r["est"] - 1.96 * r["se"], r["est"] + 1.96 * r["se"]
        tip = f'{r["label"]}: {r["est"]:+.2f} (95% interval {a:+.2f} to {b:+.2f})'
        s.append(f'<g><title>{H.escape(tip)}</title>'
                 f'<rect x="0" y="{y - rowh / 2:.1f}" width="{w}" height="{rowh}" fill="transparent"/>'
                 f'<text x="{lw - 12}" y="{y + 4:.1f}" text-anchor="end" class="{"lab" if r.get("bold") else ""}">{H.escape(r["label"])}</text>'
                 f'<line class="wh {cls}" x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<circle class="dot {cls}" cx="{X(r["est"]):.1f}" cy="{y:.1f}" r="5.5"/>'
                 f'<text x="{X(b) + 6:.1f}" y="{y + 4:.1f}" class="val">{f(r["est"], 1, True)}</text></g>')
    s.append("</svg>")
    return "".join(s)


def linechart(series, label, ylab, w=640, h=300, shade=None, ann=()):
    """series: list of (name, cls, [(x, y)...]). Direct labels at the line ends."""
    left, right, top, bot = 46, 118, 14, 34
    xs = [x for _, _, p in series for x, _ in p]
    ys = [y for _, _, p in series for _, y in p]
    xlo, xhi, ylo, yhi = min(xs), max(xs), 0, max(ys) * 1.08
    X = lambda v: left + (v - xlo) / (xhi - xlo) * (w - left - right)
    Y = lambda v: top + (1 - (v - ylo) / (yhi - ylo)) * (h - top - bot)
    s = [svg_open(w, h, label)]
    if shade:
        s.append(f'<rect class="shade" x="{X(shade[0]):.1f}" y="{top}" width="{X(shade[1]) - X(shade[0]):.1f}" height="{h - top - bot}"/>'
                 f'<text x="{X(shade[0]) - 4:.1f}" y="{h - bot - 6}" text-anchor="end" style="font-size:12px">{shade[2]}</text>')
    for t in ticks(ylo, yhi):
        s.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
                 f'<text x="{left - 6}" y="{Y(t) + 4:.1f}" text-anchor="end">{f(t, 1 if t != int(t) else 0)}</text>')
    for t in ticks(xlo, xhi, 7):
        s.append(f'<text x="{X(t):.1f}" y="{h - bot + 18}" text-anchor="middle">{int(t)}</text>')
    s.append(f'<line class="axis" x1="{left}" x2="{w - right}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    s.append(f'<text x="{left}" y="{top - 2}" style="font-size:12px">{ylab}</text>')
    for name, cls, p in series:
        p = [(x, y) for x, y in p if y is not None and np.isfinite(y)]
        d = " ".join(f'{"M" if i == 0 else "L"}{X(x):.1f},{Y(y):.1f}' for i, (x, y) in enumerate(p))
        s.append(f'<path class="ln {cls}" d="{d}"/>')
        x, y = p[-1]
        s.append(f'<circle class="dot {cls}" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4"/>'
                 f'<text class="lab" x="{X(x) + 8:.1f}" y="{Y(y) + 4:.1f}">{name}</text>')
        for x, y in p:
            s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="7" fill="transparent"><title>{name}, {x}: {y:.2f}</title></circle>')
    for x, y, txt in ann:
        s.append(f'<text x="{X(x):.1f}" y="{Y(y):.1f}" style="font-size:12px" text-anchor="middle">{txt}</text>')
    s.append("</svg>")
    return "".join(s)


def barchart(points, label, ylab, w=640, h=260, cls="s1", shade=None):
    left, right, top, bot = 46, 16, 18, 34
    xs = [x for x, _ in points]
    xlo, xhi = min(xs) - 0.5, max(xs) + 0.5
    yhi = max(y for _, y in points) * 1.1
    X = lambda v: left + (v - xlo) / (xhi - xlo) * (w - left - right)
    Y = lambda v: top + (1 - v / yhi) * (h - top - bot)
    bw = (w - left - right) / (xhi - xlo) - 2
    s = [svg_open(w, h, label)]
    if shade:
        s.append(f'<rect class="shade" x="{X(shade[0] - 0.5):.1f}" y="{top}" width="{X(shade[1] + 0.5) - X(shade[0] - 0.5):.1f}" height="{h - top - bot}"/>'
                 f'<text x="{X(shade[0] - 0.5) - 4:.1f}" y="{top + 10}" text-anchor="end" style="font-size:12px">{shade[2]}</text>')
    for t in ticks(0, yhi):
        s.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
                 f'<text x="{left - 6}" y="{Y(t) + 4:.1f}" text-anchor="end">{f(t, 0)}</text>')
    for t in ticks(xlo, xhi, 7):
        if t == int(t):
            s.append(f'<text x="{X(t):.1f}" y="{h - bot + 18}" text-anchor="middle">{int(t)}</text>')
    for x, y in points:
        hh = max(Y(0) - Y(y), 0.5)
        s.append(f'<rect class="bar {cls}" x="{X(x) - bw / 2:.1f}" y="{Y(y):.1f}" width="{bw:.1f}" height="{hh:.1f}" rx="1.5">'
                 f'<title>{x}: {y:.0f}%</title></rect>')
    s.append(f'<line class="axis" x1="{left}" x2="{w - right}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    s.append(f'<text x="{left}" y="{top - 6}" style="font-size:12px">{ylab}</text>')
    s.append("</svg>")
    return "".join(s)


def hbars(rows, label, xlab, w=640, lw=280):
    """rows: (label, value, cls). Horizontal bars from zero, positive and negative."""
    rowh, top, bot = 24, 8, 40
    h = top + bot + rowh * len(rows)
    lo, hi = min(0, min(v for _, v, _ in rows)) * 1.5, max(0, max(v for _, v, _ in rows)) * 1.2
    X = lambda v: lw + (v - lo) / (hi - lo) * (w - lw - 50)
    s = [svg_open(w, h, label)]
    for t in ticks(lo, hi):
        s.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{h - bot}"/>'
                 f'<text x="{X(t):.1f}" y="{h - bot + 16}" text-anchor="middle">{f(t, 1)}</text>')
    for i, (lab, v, cls) in enumerate(rows):
        y = top + rowh * i
        a, b = sorted([X(0), X(v)])
        s.append(f'<g><title>{H.escape(lab)}: {v:+.2f}</title><text x="{lw - 8}" y="{y + 16}" text-anchor="end">{H.escape(lab)}</text>'
                 f'<rect class="bar {cls}" x="{a:.1f}" y="{y + 4}" width="{max(b - a, 1):.1f}" height="{rowh - 8}" rx="1.5"/>'
                 f'<text class="val" x="{(b if v >= 0 else a) + (6 if v >= 0 else -6):.1f}" y="{y + 16}" text-anchor="{"start" if v >= 0 else "end"}">{f(v, 2, True)}</text></g>')
    s.append(f'<line class="axis" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{top}" y2="{h - bot}"/>')
    s.append(f'<text x="{(lw + w) / 2:.0f}" y="{h - 6}" text-anchor="middle">{xlab}</text>')
    s.append("</svg>")
    return "".join(s)


# ------------------------------------------------------------------ build
def main():
    M, dose, per, who = rd("ai_main.csv"), rd("ai_dose.csv"), rd("ai_persist.csv"), rd("ai_who.csv")
    hrs, tim, rob, scen = rd("ai_hours.csv"), rd("ai_timing.csv"), rd("ai_robust.csv"), rd("ai_scenario.csv")
    trend, chg, rec = rd("ai_bea_trend.csv"), rd("ai_bea_changes.csv"), rd("ai_bea_recent.csv")
    loo, ev, ict, smp = rd("review_loo.csv"), rd("ic_event.csv"), rd("ic_terciles.csv"), rd("sample.csv").iloc[0]
    gaps = rd("review_gaps.csv")
    V, B = {}, {}

    def mget(m, oc, model, term):
        x = M[(M["measure"] == m) & (M["outcome"] == oc) & (M["model"] == model) & (M["term"] == term)].iloc[0]
        return x["coef"], x["se"], x["mean_y_post"]

    # headline values
    for m in ["sw", "rdgo"]:
        for oc in [o for o in OUTLAB if o != "loss20"]:
            b, se, my = mget(m, oc, "linear", "from 1990")
            V[f"{m}_{oc}_lin"], V[f"{m}_{oc}_lin_se"], V[f"{m}_{oc}_lin_t"] = f(b, 2, True), f(se, 2), f(b / se, 1, True)
            V[f"{m}_{oc}_mean"] = f(my, 1)
            b, se, _ = mget(m, oc, "rise/fall", "rise from 1990")
            V[f"{m}_{oc}_rise"], V[f"{m}_{oc}_rise_se"], V[f"{m}_{oc}_rise_t"] = f(b, 2, True), f(se, 2), f(b / se, 1, True)
            b, se, _ = mget(m, oc, "rise/fall", "fall from 1990")
            V[f"{m}_{oc}_fall"], V[f"{m}_{oc}_fall_se"] = f(b, 2, True), f(se, 2)
            b, se, _ = mget(m, oc, "rise/fall", "rise minus fall")
            V[f"{m}_{oc}_rmf"], V[f"{m}_{oc}_rmf_se"] = f(b, 2, True), f(se, 2)
            b, se, _ = mget(m, oc, "linear", "before 1990")
            V[f"{m}_{oc}_pre"], V[f"{m}_{oc}_pre_se"] = f(b, 2, True), f(se, 2)
            b, se, _ = mget(m, oc, "linear + sales growth", "from 1990")
            V[f"{m}_{oc}_sales"], V[f"{m}_{oc}_sales_se"] = f(b, 2, True), f(se, 2)
            b, se, _ = mget(m, oc, "rise/fall + sales growth", "rise from 1990")
            V[f"{m}_{oc}_rsales"], V[f"{m}_{oc}_rsales_se"] = f(b, 2, True), f(se, 2)
        sd = M[(M["measure"] == m) & (M["model"] == "scale")]["coef"].iloc[0]
        V[f"{m}_sd"] = f(sd, 2)
        b = mget(m, "loss30", "linear", "from 1990")[0]
        V[f"{m}_loss30_per_sd"] = f(b * sd, 1)
    for r in rob.itertuples():
        if isinstance(r.sample, str):
            V[f"w_{r.measure}_{r.outcome}"], V[f"w_{r.measure}_{r.outcome}_se"] = f(r.coef, 2, True), f(r.se_twoway, 2)
        else:
            V[f"p_{r.measure}_{r.outcome}"] = f(r.p_wild, 3)
            V[f"top3_{r.measure}_{r.outcome}"], V[f"top3_{r.measure}_{r.outcome}_se"] = f(r.coef_wo_top3, 2, True), f(r.se_wo_top3, 2)
            V[f"effn_{r.measure}"] = f(r.eff_n, 0)
            V[f"top3share_{r.measure}"] = f(r.top3_share * 100, 0)
    L = loo.set_index(["analysis", "variant"])
    sw_l = "Software/sales change from 1990, per point"
    V["loo_lo"], V["loo_hi"] = f(L.loc[(sw_l, "leave-one-out range"), "coef"], 1), f(L.loc[(sw_l, "leave-one-out range"), "se_twoway"], 1)
    V["p_sw_old"] = f(L.loc[(sw_l, "all industries"), "p_wild"], 3)
    for yr in (1985, 1995, 2000):
        r = L.loc[("Software/sales change, split year", f"from {yr}")]
        V[f"split{yr}"], V[f"split{yr}_se"] = f(r["coef"], 2, True), f(r["se_twoway"], 2)
    r = L.loc[("Four-year rise in R&D/sales, per point", "all industries")]
    V["rd_rise_all"], V["rd_rise_all_p"] = f(r["coef"], 2, True), f(r["p_wild"], 2)
    V["rd_rise_all_top3"] = f(L.loc[("Four-year rise in R&D/sales, per point", "without the top three"), "coef"], 2, True)
    # dose
    for r in dose.itertuples():
        k = f"dose_{r.measure}_{r.outcome}_{r.band.replace(' ', '').replace('.', '').replace('+', 'p').replace('-', '_')}"
        V[k], V[k + "_se"], V[k + "_n"], V[k + "_chg"] = f(r.coef, 2, True), f(r.se, 2), f"{r.n_band:,}", f(r.mean_change, 2)
        if r.band == "ref":
            V[f"dose_{r.measure}_{r.outcome}_refmean"] = f(r.mean_y_ref, 1)
    dd = dose[(dose.measure == "sw") & (dose.outcome == "loss30")]
    V["men05_hist"] = f(dd[dd.band == "rise 0.5+"].n_band.iloc[0] / dd.n_band.sum() * 100, 0)
    V["sw_mean_peaks"] = f(chg[(chg.measure == "sw") & chg.end_year.isin([1999, 2000, 2001, 2018, 2019, 2020])].mean_change.mean(), 2)
    # persistence
    for r in per.itertuples():
        for c in ["rise", "fall", "linear"]:
            V[f"per_{r.measure}_{r.outcome}_{c}"] = f(getattr(r, c), 2, True)
            V[f"per_{r.measure}_{r.outcome}_{c}_se"] = f(getattr(r, c + "_se"), 2)
            V[f"per_{r.measure}_{r.outcome}_{c}_t"] = f(getattr(r, c) / getattr(r, c + "_se"), 1, True)
        V[f"per_{r.measure}_{r.outcome}_mean"] = f(r.mean_y_post, 1)
    for r in hrs.itertuples():
        V[f"h_{r.measure}_{r.outcome}"], V[f"h_{r.measure}_{r.outcome}_se"] = f(r.rise, 2, True), f(r.rise_se, 2)
        V[f"h_{r.measure}_{r.outcome}_t"] = f(r.rise / r.rise_se, 1, True)
        V[f"h_{r.measure}_{r.outcome}_fall"], V[f"h_{r.measure}_{r.outcome}_fall_se"] = f(r.fall, 2, True), f(r.fall_se, 2)
        V[f"h_{r.measure}_{r.outcome}_mean"] = f(r.mean_y_post, 1)
    for r in tim.itertuples():
        k = {"t-4 to t-2": "L2", "t-2 to t": "L0", "t to t+2 (window)": "D", "t+2 to t+4 (after)": "F"}[r.change]
        V[f"tim_{r.measure}_{r.outcome}_{k}"], V[f"tim_{r.measure}_{r.outcome}_{k}_se"] = f(r.coef, 2, True), f(r.se, 2)
        V[f"tim_{r.measure}_{r.outcome}_{k}_t"] = f(r.coef / r.se, 1, True)
    for r in who.itertuples():
        g = str(r.group).replace(" ", "_").replace("-", "_")
        V[f"who_{r.measure}_{r.outcome}_{g}"], V[f"who_{r.measure}_{r.outcome}_{g}_se"] = f(r.coef, 2, True), f(r.se, 2)
        V[f"who_{r.measure}_{r.outcome}_{g}_t"] = f(r.coef / r.se, 1, True)
        V[f"who_{r.measure}_{r.outcome}_{g}_mean"] = f(r.mean_y, 1)
    for r in scen.itertuples():
        k = f"sc_{r.measure}_{r.outcome}_{r.period.replace('-', '_')}"
        V[k], V[k + "_se"], V[k + "_rise"] = f(r.implied, 2), f(r.implied_se, 2), f(r.mean_rise, 2)
        V[k + "_big"] = f(0.5 * r.slope, 1)
        V[k + "_m05"], V[k + "_m1"] = f(r.share_men_rise05 * 100, 0), f(r.share_men_rise1 * 100, 1)
    # BEA trend values
    T = trend.set_index("year")
    for y in (1980, 1990, 2000, 2010, 2019, 2021, 2022, 2025):
        V[f"sw_go_{y}"], V[f"rd_go_{y}"] = f(T.loc[y, "sw_go"], 2), f(T.loc[y, "rd_go"], 2)
    C = chg[chg["measure"] == "sw"].set_index("end_year")
    V["sw_share05_2025"] = f(C.loc[2025, "share_rise05"] * 100, 0)
    V["sw_share05_9022"] = f(C.loc[1990:2022, "share_rise05"].mean() * 100, 0)
    V["sw_share05_9901"] = f(C.loc[1999:2001, "share_rise05"].mean() * 100, 0)
    V["sw_share05_1820"] = f(C.loc[2018:2020, "share_rise05"].mean() * 100, 0)
    V["sw_mean_2025"], V["sw_mean_9022"] = f(C.loc[2025, "mean_change"], 2), f(C.loc[1990:2022, "mean_change"].mean(), 2)
    V["n_rows"], V["n_persons"] = f"{int(smp['rows']):,}", f"{int(smp['persons']):,}"
    V["n_windows"] = f"{int(M[(M.measure == 'sw') & (M.outcome == 'loss30') & (M.model == 'linear')]['n_obs'].iloc[0]):,}"
    V["n_post"] = f"{int(M[(M.measure == 'sw') & (M.model == 'scale')]['n_obs'].iloc[0]):,}"
    g = gaps[(gaps["measure"] == "rdgo") & (gaps["period"] == "all")].set_index("outcome")
    V["lvl_gap"], V["lvl_lo"], V["lvl_hi"] = f(g.loc["loss30", "gap"], 1), f(g.loc["loss30", "lo"], 1), f(g.loc["loss30", "hi"], 1)
    e = ev[(ev["outcome"] == "loss30")].set_index(["measure", "bin"])
    for m in ["rdgo", "sw"]:
        for bn, k in [("-3..-1", "dur"), ("0..2", "after"), ("3..5", "a35"), ("k>=13", "a13")]:
            V[f"ev_{m}_{k}"], V[f"ev_{m}_{k}_se"] = f(e.loc[(m, bn), "coef"], 1, True), f(e.loc[(m, bn), "se"], 1)

    # ---- event study around the 20 largest four-year surges (from intensity_changes.py)
    BINS = [("k<=-11", "11+ years before"), ("-10..-7", "7-10 years before"), (None, "4-6 years before (baseline)"),
            ("-3..-1", "During the surge (1-3 before end)"), ("0..2", "0-2 years after"), ("3..5", "3-5 years after"),
            ("6..8", "6-8 years after"), ("9..12", "9-12 years after"), ("k>=13", "13+ years after")]
    er = []
    for m, oc, hd in [("rdgo", "loss30", "R&D/sales surges: large-loss share, points"), ("rdgo", "g_ann", "R&D/sales surges: growth, % a year"),
                      ("sw", "loss30", "Software/sales surges: large-loss share, points")]:
        e2 = ev[(ev.measure == m) & (ev.outcome == oc)].set_index("bin")
        er.append(dict(header=True, label=hd))
        for bn, lab in BINS:
            if bn is None:
                er.append(dict(label=lab, est=0.0, se=0.0, series="s1" if m == "sw" else "s2"))
            else:
                er.append(dict(label=f"{lab} (n={int(e2.loc[bn, 'n_bin']):,})", est=e2.loc[bn, "coef"], se=e2.loc[bn, "se"], series="s1" if m == "sw" else "s2"))
    B["fig_event"] = dotwhisker(er, "Outcomes around the 20 largest four-year surges, relative to 4-6 years before",
                                "difference from the baseline years", lw=290)

    # ---- figures
    def drow(m, oc, band, lab):
        x = dose[(dose.measure == m) & (dose.outcome == oc) & (dose.band == band)].iloc[0]
        return dict(label=f"{lab} (n={x.n_band:,})", est=x.coef, se=x.se, series="s1" if m == "sw" else "s2",
                    bold=band == "rise 0.5+")
    bands = [("fall 0.2+", "Fell 0.2+ pts"), ("fall 0.05-0.2", "Fell 0.05-0.2"), ("ref", "Flat, -0.05 to 0.05 (base)"),
             ("rise 0.05-0.2", "Rose 0.05-0.2"), ("rise 0.2-0.5", "Rose 0.2-0.5"), ("rise 0.5+", "Rose 0.5+ pts")]
    B["fig_dose"] = dotwhisker([drow("sw", "loss30", b, l) for b, l in bands],
                               "Extra share of men with a large loss by size of the software/sales change, from 1990",
                               "points more men with a large loss than in the flat group")
    B["fig_dose_g"] = dotwhisker([drow("sw", "g_ann", b, l) for b, l in bands],
                                 "Difference in average growth by size of the software/sales change, from 1990",
                                 "difference in relative earnings growth, % a year")
    B["fig_trend"] = linechart([("Software", "s1", list(zip(trend.year, trend.sw_go))), ("R&D", "s2", list(zip(trend.year, trend.rd_go)))],
                               "Software and R&D investment as a percentage of gross output, private industries, 1963-2025",
                               "% of gross output (sales)", shade=(2022, 2025, "after the PSID data"))
    cs = chg[(chg.measure == "sw") & (chg.end_year >= 1967)]
    B["fig_share"] = barchart(list(zip(cs.end_year, cs.share_rise05 * 100)),
                              "Share of private output in industries whose software/sales rose 0.5 points or more over four years",
                              "% of private gross output", shade=(2023, 2025, "after the PSID data"))
    prow = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&D/sales")]:
        prow.append(dict(header=True, label=nm))
        for oc, lab in [("pre_loss30", "Before: t-4 to t-2 (placebo)"), ("loss30", "Two years: t to t+2"),
                        ("loss30_4", "Four years: t to t+4"), ("loss30_6", "Six years: t to t+6")]:
            x = per[(per.measure == m) & (per.outcome == oc)].iloc[0]
            prow.append(dict(label=lab, est=x.rise, se=x.rise_se, series="s1" if m == "sw" else "s2"))
    B["fig_persist"] = dotwhisker(prow, "Effect of a one-point rise on the share with a 30+ log point loss, by horizon",
                                  "points more men with a large loss, per 1-point rise")
    wrow = []
    for dim, nm, gs in [("earn_grp", "Earnings third before the window", [("bottom", "Bottom third"), ("middle", "Middle third"), ("top", "Top third")]),
                        ("college", "Education", [("no college", "No college degree"), ("college", "College degree")]),
                        ("age_grp", "Age at the start", [("25-39", "25-39"), ("40-58", "40-58")]),
                        ("switch", "Industry at the end of the window", [("stayer", "Same industry"), ("switcher", "Changed industry")]),
                        ("level", "Industry's R&D/sales third", [("low", "Low (little or no R&D)"), ("mid", "Middle"), ("high", "High")])]:
        wrow.append(dict(header=True, label=nm))
        for gv, lab in gs:
            x = who[(who.measure == "sw") & (who.outcome == "loss30") & (who.dim == dim) & (who.group == gv)].iloc[0]
            wrow.append(dict(label=lab, est=x.coef, se=x.se, series="s1"))
    B["fig_who"] = dotwhisker(wrow, "Effect of a one-point rise in software/sales on large losses, by group, from 1990",
                              "points more men with a large loss, per 1-point rise", lw=250)
    hrow = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&D/sales")]:
        hrow.append(dict(header=True, label=nm))
        for oc, lab in [("eloss", "Annual earnings fall 30+"), ("hloss", "Annual hours fall 30+"), ("wloss", "Hourly earnings fall 30+")]:
            x = hrs[(hrs.measure == m) & (hrs.outcome == oc)].iloc[0]
            hrow.append(dict(label=lab, est=x.rise, se=x.rise_se, series="s1" if m == "sw" else "s2"))
    B["fig_hours"] = dotwhisker(hrow, "Effect of a one-point rise on 30+ log point falls in earnings, hours and hourly earnings",
                                "percentage points more men, per 1-point rise")
    R = rec[rec.men_share > 0].sort_values("men_share", ascending=False).head(16)
    NAMES = {"5230": "Securities and investments", "5140": "Information and data processing", "3340": "Computer and electronic products",
             "5415": "Computer systems design", "5130": "Broadcasting and telecommunications", "5412X": "Professional and technical services",
             "6100X": "Educational services except colleges", "336OX": "Other transportation equipment except aerospace",
             "5243": "Insurance agencies and brokers", "336M": "Motor vehicles and parts", "5110": "Publishing incl. software"}
    titles0 = pd.read_csv(os.path.join(os.path.dirname(TR), "psid", "tech", "bea_tech_intensity.csv"),
                          usecols=["bea_code", "bea_title"]).drop_duplicates("bea_code").set_index("bea_code")["bea_title"]
    code_of = {v: k for k, v in titles0.items()}
    short = lambda t: NAMES.get(code_of.get(t, t), NAMES.get(t, re.sub(r"\s*\(.*?\)", "", str(t))))
    B["fig_recent"] = hbars([(short(r.bea_title), r.sw_c_2021_25, "s1") for r in R.itertuples()],
                            "Change in software/sales 2021-2025 in the 16 industries employing most sample men",
                            "change 2021 to 2025, points of sales")

    # ---- tables
    def main_table(m):
        rows = []
        for oc in ["g_ann", "sq", "loss30", "gain30", "drop_half", "exit", "switched"]:
            c = lambda model, term: mget(m, oc, model, term)
            b1, s1, my = c("linear", "from 1990")
            b2, s2, _ = c("rise/fall", "rise from 1990")
            b3, s3, _ = c("rise/fall", "fall from 1990")
            b4, s4, _ = c("linear + sales growth", "from 1990")
            b5, s5, _ = c("linear", "before 1990")
            rr = rob[(rob.measure == m) & (rob.outcome == oc) & rob["sample"].isna()]
            p = f(rr.p_wild.iloc[0], 3) if len(rr) else "&ndash;"
            k = 3 if oc == "sq" else 2
            rows.append(f'<tr><td>{OUTLAB[oc]}</td><td>{f(my, 3 if oc == "sq" else 1)}</td>{coef_cell(b1, s1, k)}<td>{p}</td>'
                        f'{coef_cell(b2, s2, k)}{coef_cell(b3, s3, k)}{coef_cell(b4, s4, k)}{coef_cell(b5, s5, k)}</tr>')
        return ('<table><thead><tr><th>Outcome (two-year window)</th><th>Average from 1990</th><th>Per 1-point change, from 1990</th>'
                '<th>Wild bootstrap p</th><th>Rise</th><th>Fall</th><th>Sales growth held fixed</th><th>Before 1990</th></tr></thead><tbody>'
                + "".join(rows) + "</tbody></table>")
    B["tab_main_sw"], B["tab_main_rd"] = main_table("sw"), main_table("rdgo")

    def who_table(m):
        rows = []
        for dim, gs in [("earn_grp", ["bottom", "middle", "top"]), ("college", ["no college", "college"]), ("age_grp", ["25-39", "40-58"]),
                        ("switch", ["stayer", "switcher"]), ("level", ["low", "mid", "high"])]:
            for gv in gs:
                cells = []
                for oc in ["loss30", "drop_half", "exit", "gain30", "g_ann"]:
                    x = who[(who.measure == m) & (who.outcome == oc) & (who.dim == dim) & (who.group == gv)]
                    cells.append(coef_cell(x.coef.iloc[0], x.se.iloc[0]) if len(x) else "<td>&ndash;</td>")
                x = who[(who.measure == m) & (who.outcome == "loss30") & (who.dim == dim) & (who.group == gv)].iloc[0]
                lab = {"bottom": "Bottom earnings third", "middle": "Middle earnings third", "top": "Top earnings third",
                       "no college": "No college degree", "college": "College degree", "25-39": "Aged 25-39", "40-58": "Aged 40-58",
                       "stayer": "Same industry at the end", "switcher": "Changed industry", "low": "Industry R&D third: low",
                       "mid": "Industry R&D third: middle", "high": "Industry R&D third: high"}[gv]
                rows.append(f"<tr><td>{lab}</td><td>{x.n_group_post:,}</td><td>{f(x.mean_y, 1)}</td>{''.join(cells)}</tr>")
        return ('<table><thead><tr><th>Group</th><th>Windows from 1990</th><th>Large-loss share, %</th><th>Large loss</th><th>Halving incl. exits</th>'
                '<th>Exit</th><th>Large gain</th><th>Growth, % a year</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")
    B["tab_who_sw"], B["tab_who_rd"] = who_table("sw"), who_table("rdgo")

    rows = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&D/sales")]:
        for oc in ["loss30", "drop_half", "g_ann", "gain30"]:
            cells = [coef_cell(*tim[(tim.measure == m) & (tim.outcome == oc) & (tim.change == ch)][["coef", "se"]].iloc[0])
                     for ch in ["t-4 to t-2", "t-2 to t", "t to t+2 (window)", "t+2 to t+4 (after)"]]
            rows.append(f"<tr><td>{nm}: {OUTLAB[oc].lower()}</td>{''.join(cells)}</tr>")
    B["tab_timing"] = ('<table><thead><tr><th>Measure and outcome</th><th>Change t-4 to t-2</th><th>t-2 to t (just before)</th>'
                       '<th>t to t+2 (during)</th><th>t+2 to t+4 (after: placebo)</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")

    rows = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&D/sales")]:
        for oc in ["g_ann", "sq", "loss30", "gain30", "drop_half", "exit"]:
            x = rob[(rob.measure == m) & (rob.outcome == oc) & rob["sample"].isna()].iloc[0]
            w = rob[(rob.measure == m) & (rob.outcome == oc) & (rob["sample"] == "women")]
            k = 3 if oc == "sq" else 2
            rows.append(f'<tr><td>{nm}: {OUTLAB[oc].lower()}</td>{coef_cell(x.coef, x.se_twoway, k)}<td>{f(x.p_wild, 3)}</td>'
                        f'{coef_cell(x.coef_wo_top3, x.se_wo_top3, k)}'
                        + (coef_cell(w.coef.iloc[0], w.se_twoway.iloc[0], k) if len(w) else "<td>&ndash;</td>") + "</tr>")
    titles = pd.read_csv(os.path.join(os.path.dirname(TR), "psid", "tech", "bea_tech_intensity.csv"),
                         usecols=["bea_code", "bea_title"]).drop_duplicates("bea_code").set_index("bea_code")["bea_title"]
    for m in ["sw", "rdgo"]:
        x = rob[(rob.measure == m) & rob["sample"].isna()].iloc[0]
        V[f"top3names_{m}"] = ", ".join(NAMES.get(c, titles.get(c, c)).lower() for c in x.top3.split(";"))
    B["tab_robust"] = ('<table><thead><tr><th>Measure and outcome (from 1990, per 1-point change)</th><th>Men, all industries</th>'
                       '<th>Wild bootstrap p</th><th>Without the 3 most influential industries</th><th>Women</th></tr></thead><tbody>'
                       + "".join(rows) + "</tbody></table>")

    R2 = rec[rec.men_share > 0].copy()
    top = R2.sort_values("sw_c_2021_25", ascending=False).head(10)
    rows = [f"<tr><td>{H.escape(short(r.bea_title))}</td><td>{f(r.men_share * 100, 1) if r.men_share >= 0.0005 else '&lt;0.1'}</td><td>{f(r.sw_2021, 2)}</td><td>{f(r.sw_2025, 2)}</td>"
            f"<td>{f(r.sw_c_2021_25, 2, True)}</td><td>{f(r.sw_c_2021_25_pct, 0)}</td><td>{f(r.sw_c_2017_21, 2, True)}</td></tr>" for r in top.itertuples()]
    B["tab_recent"] = ('<table><thead><tr><th>Industry (10 largest software/sales rises, 2021-2025)</th><th>Share of sample men, %</th>'
                       '<th>Software/sales 2021, %</th><th>2025, %</th><th>Change 2021-25, pts</th><th>Percentile among 1990-2022 changes</th>'
                       '<th>Change 2017-21, pts</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")
    rows = []
    for r in scen.itertuples():
        rows.append(f"<tr><td>{'Software/sales' if r.measure == 'sw' else 'R&amp;D/sales'}</td><td>{'Large loss' if r.outcome == 'loss30' else 'Halving incl. exits'}</td><td>{r.period}</td>"
                    f"<td>{f(r.mean_rise, 2)}</td><td>{f(r.share_men_rise05 * 100, 0)}</td>{coef_cell(r.slope, r.slope_se)}<td>{f(r.base_rate, 1)}</td>"
                    f"<td>{f(r.implied, 2, True)} <span class='small'>({f(r.implied_se, 2)})</span></td></tr>")
    B["tab_scen"] = ('<table><thead><tr><th>Measure</th><th>Outcome</th><th>Four years</th><th>Average rise (men-weighted, falls = 0), pts</th>'
                     '<th>Men in industries rising 0.5+ pts, %</th><th>Slope per 1-point rise, 1990-2022</th><th>Base rate, %</th>'
                     '<th>Implied extra share, pts</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")
    rows = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&D/sales")]:
        for basis, bl in [("raw", "ranked across industries"), ("within industry", "ranked within each industry's own history")]:
            for bn in ["falling", "flat", "rising"]:
                x = ict[(ict.measure == m) & (ict.basis == basis) & (ict.period == "all") & (ict.bin == bn)].iloc[0]
                rows.append(f"<tr><td>{nm}, {bl}: {bn}</td><td>{x.n_obs:,}</td><td>{f(x.chg, 2, True)}</td><td>{f(x.loss30 * 100, 1)} "
                            f"<span class='small'>({f(x.loss30_se * 100, 1)})</span></td><td>{f(x.drop_half * 100, 1)}</td></tr>")
    B["tab_terc"] = ('<table><thead><tr><th>Third of the four-year change (all years)</th><th>Windows</th><th>Average change, pts</th>'
                     '<th>Large losses, %</th><th>Halving incl. exits, %</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")

    # ---- stage 4 (quantiles), stage 5 (permanent / transitory), robustness variants, level background
    rif, pt, alt = rd("ai_rif.csv"), rd("ai_pt.csv"), rd("ai_alt.csv")
    for r in rif.itertuples():
        k = f"rif_{r.measure}_{r.stat.replace('-', '_')}"
        V[k], V[k + "_se"], V[k + "_t"] = f(r.coef, 1, True), f(r.se, 1), f(r.coef / r.se, 1, True)
        if np.isfinite(r.quantile_value):
            V[k + "_q"] = f(r.quantile_value, 0)
    ptk = {"transitory": "tr", "transitory, rise": "tr_rise", "permanent (annual)": "pm", "permanent (annual), rise": "pm_rise"}
    for r in pt.itertuples():
        k = f"pt_{r.measure}_{'two' if r.era.startswith('two') else 'one'}_{ptk[r.component]}"
        V[k], V[k + "_se"], V[k + "_t"] = f(r.coef, 4, True), f(r.se, 4), f(r.coef / r.se, 1, True)
        if isinstance(r.mean_all, float) and np.isfinite(r.mean_all):
            V[k + "_mean"], V[k + "_meanpost"] = f(r.mean_all, 3), f(r.mean_post, 3)
            V[k + "_pre"], V[k + "_pre_se"] = f(r.coef_pre, 4, True), f(r.se_pre, 4)
    vk = {"four-year change t-2 to t+2": "base", "lagged change t-6 to t-2": "lag", "plus earnings history": "hist",
          "plus person fixed effects": "pfe"}
    for r in alt.itertuples():
        k = f"alt_{r.measure}_{r.outcome}_{vk[r.variant]}"
        V[k], V[k + "_se"], V[k + "_t"] = f(r.coef, 3 if r.outcome == "sq" else 2, True), f(r.se, 3 if r.outcome == "sq" else 2), f(r.coef / r.se, 1, True)
    gm, sm = rd("growth_moments.csv"), rd("shocks_moments.csv")
    gm = gm[(gm.sex == "men") & (gm.measure == "rdgo") & (gm.period == "all")].set_index("bin")
    sm = sm[(sm.sex == "men") & (sm.measure == "rdgo") & (sm.period == "all")].set_index("bin")
    pc = rd("ext_percentiles.csv")
    pc = pc[(pc.measure == "rdgo") & (pc.period == "all")].set_index("bin")
    for bn in ["low", "mid", "high"]:
        V[f"lv_{bn}_loss"], V[f"lv_{bn}_gain"] = f(gm.loc[bn, "loss30"] * 100, 1), f(pc.loc[bn, "gain30"], 1)
        V[f"lv_{bn}_tr"], V[f"lv_{bn}_pm"] = f(sm.loc[bn, "s2_trans"], 3), f(sm.loc[bn, "s2_perm"], 3)
        V[f"lv_{bn}_sd"] = f(gm.loc[bn, "sd"], 2)
    for oc in ["gain30", "drop_half", "s2_trans", "s2_perm"]:
        k = 3 if oc.startswith("s2") else 1
        V[f"lvl_{oc}"], V[f"lvl_{oc}_lo"], V[f"lvl_{oc}_hi"] = f(g.loc[oc, "gap"], k), f(g.loc[oc, "lo"], k), f(g.loc[oc, "hi"], k)
    rows = []
    labs = {"low": "Low (little R&amp;D)", "mid": "Middle", "high": "High", "gov": "Government"}
    for bn in ["low", "mid", "high", "gov"]:
        x, y = gm.loc[bn], sm.loc[bn]
        gn = f(pc.loc[bn, "gain30"], 1) if bn in pc.index else "&ndash;"
        rows.append(f"<tr><td>{labs[bn]}</td><td>{f(x.mean_resid * 50, 2, True)}</td><td>{f(x.sd, 2)}</td>"
                    f"<td>{f(x.loss30 * 100, 1)}</td><td>{gn}</td><td>{f(x.drop_half * 100, 1)}</td><td>{f(y.s2_trans, 3)}</td><td>{f(y.s2_perm, 3)}</td></tr>")
    B["tab_level"] = ('<table><thead><tr><th>R&amp;D third</th>'
                      '<th>Growth, %/yr</th><th>SD</th><th>Loss, %</th><th>Gain, %</th><th>Halving, %</th>'
                      '<th>Trans. var.</th><th>Perm. var.</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")
    rr = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&D/sales")]:
        rr.append(dict(header=True, label=nm))
        for st, lab in [("p5", "5th percentile"), ("p10", "10th"), ("p25", "25th"), ("p50", "Median"), ("p75", "75th"), ("p90", "90th"), ("p95", "95th")]:
            x = rif[(rif.measure == m) & (rif.stat == st)].iloc[0]
            rr.append(dict(label=f"{lab} ({x.quantile_value:+.0f})", est=x.coef, se=x.se, series="s1" if m == "sw" else "s2"))
    B["fig_rif"] = dotwhisker(rr, "Effect of a 1-point rise on percentiles of the two-year earnings change, from 1990",
                              "log points per 1-point change (negative = that percentile is lower)")
    rows = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&amp;D/sales")]:
        for era, el in [("two", "Two-year steps, 1990-2022"), ("one", "One-year steps, 1968-1996")]:
            for c, cl in [("tr", "Transitory variance"), ("pm", "Permanent variance (annual)")]:
                k = f"pt_{m}_{era}_{c}"
                x = pt[(pt.measure == m) & (pt.era.str.startswith(era)) & (pt.component == ("transitory" if c == "tr" else "permanent (annual)"))].iloc[0]
                xr = pt[(pt.measure == m) & (pt.era.str.startswith(era)) & (pt.component == ("transitory, rise" if c == "tr" else "permanent (annual), rise"))].iloc[0]
                base_ = x.mean_post if era == "two" else x.mean_all
                rows.append(f"<tr><td>{nm}: {el}</td><td>{cl}</td><td>{f(base_, 3)}</td>{coef_cell(x.coef, x.se, 4)}{coef_cell(xr.coef, xr.se, 4)}</tr>")
    B["tab_pt"] = ('<table><thead><tr><th>Measure and steps</th><th>Component</th><th>Average level</th><th>Per 1-point change</th>'
                   '<th>Per 1-point rise (falls separate)</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")
    rows = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&amp;D/sales")]:
        for oc in ["g_ann", "sq", "loss30", "gain30"]:
            cells = []
            for v in ["base", "lag", "hist", "pfe"]:
                x = alt[(alt.measure == m) & (alt.outcome == oc) & (alt.variant.map(vk) == v)]
                cells.append(coef_cell(x.coef.iloc[0], x.se.iloc[0], 3 if oc == "sq" else 2) if len(x) else "<td>&ndash;</td>")
            rows.append(f"<tr><td>{nm}: {OUTLAB[oc].lower()}</td>{''.join(cells)}</tr>")
    for m, nm in [("rd", "R&amp;D share of capital"), ("ict", "ICT share of capital")]:
        for oc in ["g_ann", "sq", "loss30", "gain30"]:
            x = alt[(alt.measure == m) & (alt.outcome == oc)].iloc[0]
            rows.append(f"<tr><td>{nm}: {OUTLAB[oc].lower()}</td>{coef_cell(x.coef, x.se, 3 if oc == 'sq' else 2)}<td>&ndash;</td><td>&ndash;</td><td>&ndash;</td></tr>")
    B["tab_alt"] = ('<table><thead><tr><th>Measure and outcome (from 1990, per 1-point change)</th><th>Baseline: change t-2 to t+2</th>'
                    '<th>Lagged: change t-6 to t-2</th><th>Plus earnings history</th><th>Plus person fixed effects</th></tr></thead><tbody>'
                    + "".join(rows) + "</tbody></table>")

    html = open(TEMPLATE).read()
    html = re.sub(r"\{block:(\w+)\}", lambda m: B[m.group(1)], html)
    missing = sorted(set(re.findall(r"\{v:(\w+)\}", html)) - set(V))
    if missing:
        raise SystemExit(f"unknown value keys: {missing}")
    html = re.sub(r"\{v:(\w+)\}", lambda m: V[m.group(1)], html)
    html = number(html)
    with open(PAGE, "w") as fh:
        fh.write(html)
    print(f"wrote {PAGE} ({len(html) / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
