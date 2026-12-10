"""Build the report "When technology intensity rises" (rising industry technology intensity, earnings risk and the
AI question) from tech_risk/output/ai_est_*.csv (one long table of estimates, see ai_changes.py) and a few list tables. Separate from build_report.py:
the main report and its template are not touched.

Charts are static inline SVG written here (colours from CSS variables, so light and dark themes both work; hover
text from <title>). Numbers quoted in the text come from the tables through {v:key} tokens, so text and tables
cannot drift apart. Sections, figures and tables are numbered with build_report.number().

Usage: python3 -I tech_risk/scripts/build_ai_report.py   -> tech_risk/ai_change_report.html
"""
import glob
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
    x0, x1 = lw, w - 58
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    s = [svg_open(w, h, label)]
    for t in ticks(lo, hi):
        s.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 6}" y2="{h - bot + 4}"/>')
        s.append(f'<text x="{X(t):.1f}" y="{h - bot + 20}" text-anchor="middle">{f(t, 1 if abs(t) < 10 and t != int(t) else 0)}</text>')
    s.append(f'<line class="axis" x1="{X(ref):.1f}" x2="{X(ref):.1f}" y1="{top - 6}" y2="{h - bot + 4}"/>')
    s.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{h - 8}" text-anchor="middle">{xlab}</text>')
    for i, (k, r) in enumerate(items):
        y = top + rowh * i + rowh / 2
        if k == "r" and r.get("se") == 0 and r.get("est") == 0:
            s.append(f'<rect class="shade" x="0" y="{y - rowh / 2 + 2:.1f}" width="{w}" height="{rowh - 4}"/>')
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
                 f'<text x="{w - 2}" y="{y + 4:.1f}" text-anchor="end" class="val">{f(r["est"], 1, True)}</text></g>')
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


def barchart(points, label, ylab, w=640, h=260, cls="s1", shade=None, hline=None):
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
    if hline:
        s.append(f'<line class="axis" stroke-dasharray="4 3" x1="{left}" x2="{w - right}" y1="{Y(hline[0]):.1f}" y2="{Y(hline[0]):.1f}"/>'
                 f'<text class="lab" x="{left + 4}" y="{Y(hline[0]) - 5:.1f}" style="font-size:12px">{hline[1]}: {hline[0]:.0f}%</text>')
    s.append(f'<line class="axis" x1="{left}" x2="{w - right}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    s.append(f'<text x="{left}" y="{top - 6}" style="font-size:12px">{ylab}</text>')
    s.append("</svg>")
    return "".join(s)


def wrap(text, n):
    """Split a label into lines of at most about n characters at word boundaries."""
    lines, cur = [], ""
    for w_ in str(text).split(" "):
        if cur and len(cur) + 1 + len(w_) > n:
            lines.append(cur)
            cur = w_
        else:
            cur = f"{cur} {w_}".strip()
    return lines + [cur]


def hbars(rows, label, xlab, w=640, lw=280):
    """rows: (label, value, cls). Horizontal bars from zero, positive and negative. Long labels wrap onto extra lines
    (the full label is also in each row's tooltip)."""
    rowh, top, bot, lh = 24, 8, 40, 13
    wr = [wrap(lab, int((lw - 12) / 6.4)) for lab, _, _ in rows]
    hs = [rowh + lh * (len(x) - 1) for x in wr]
    h = top + bot + sum(hs)
    lo, hi = min(0, min(v for _, v, _ in rows)) * 1.5, max(0, max(v for _, v, _ in rows)) * 1.2
    X = lambda v: lw + (v - lo) / (hi - lo) * (w - lw - 50)
    s = [svg_open(w, h, label)]
    for t in ticks(lo, hi):
        s.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{h - bot}"/>'
                 f'<text x="{X(t):.1f}" y="{h - bot + 16}" text-anchor="middle">{f(t, 1)}</text>')
    y = top
    for (lab, v, cls), lines, rh in zip(rows, wr, hs):
        a, b = sorted([X(0), X(v)])
        yb = y + (rh - rowh) / 2
        tl = "".join(f'<tspan x="{lw - 8}" dy="{0 if k == 0 else lh}">{H.escape(ln)}</tspan>' for k, ln in enumerate(lines))
        s.append(f'<g><title>{H.escape(lab)}: {v:+.2f}</title><text x="{lw - 8}" y="{y + 16}" text-anchor="end">{tl}</text>'
                 f'<rect class="bar {cls}" x="{a:.1f}" y="{yb + 4:.1f}" width="{max(b - a, 1):.1f}" height="{rowh - 8}" rx="1.5"/>'
                 f'<text class="val" x="{b + 6:.1f}" y="{yb + 16:.1f}" text-anchor="start">{f(v, 2, True)}</text></g>')
        y += rh
    s.append(f'<line class="axis" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{top}" y2="{h - bot}"/>')
    s.append(f'<text x="{(lw + w) / 2:.0f}" y="{h - 6}" text-anchor="middle">{xlab}</text>')
    s.append("</svg>")
    return "".join(s)


# ------------------------------------------------------------------ build
SHORT = {"5230": "Securities and investments", "5140": "Information and data processing", "3340": "Computer and electronic products",
         "5415": "Computer systems design", "5130": "Broadcasting and telecommunications", "5412X": "Professional and technical services",
         "5412": "Professional and technical services", "6100X": "Educational services", "6100": "Educational services",
         "336OX": "Other transportation equipment except aerospace", "336O": "Other transportation equipment",
         "5243": "Insurance agencies and brokers", "336M": "Motor vehicles and parts", "5110": "Publishing incl. software",
         "4210": "Wholesale: durable goods", "4220": "Wholesale: nondurable goods", "442R": "Other retail stores",
         "5221": "Banks and credit intermediation", "5223": "Banks and credit intermediation", "5229": "Banks and credit intermediation",
         "5610": "Administrative and support services", "8100": "Other services", "3250": "Chemical products"}


_TITLES = None


def short(code, title):
    """Display name. A mixed pseudo-industry (job code spanning several BEA industries, title 'Mix: 5223 50% / 5229 50%')
    takes its members' common name when they share one (the banking lines), else the members' names joined by ' / '."""
    global _TITLES
    t = str(title)
    if t.startswith("Mix:"):
        if _TITLES is None:
            T = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(HERE)), "psid", "tech", "bea_tech_intensity.csv"),
                            usecols=["bea_code", "bea_title"]).drop_duplicates("bea_code")
            _TITLES = dict(zip(T.bea_code.astype(str), T.bea_title))
        names = []
        for c in re.findall(r"([0-9A-Z]+) \d+%", t[4:]):
            n = short(c, _TITLES.get(c, c))
            if n not in names:
                names.append(n)
        return " / ".join(names)
    return SHORT.get(code, re.sub(r"\s*\(.*?\)", "", t))


def pf(p):
    return "&lt;0.001" if p < 0.001 else f"{p:.3f}"


def review_blocks(E, V, B, e, se, cc, pcell, table, td, row, hdr):
    """Tables, figures and values for the follow-ups of the 2026-12-09 review (ai_review.py, ai_cps.py, ai_jump.py)."""
    import datetime
    import json
    has = lambda k: k in E.index
    # ---- build and estimate dates (footer)
    run = json.load(open(os.path.join(OUT, "ai_run.json")))
    V["d_est_date"] = max(r["finished"] for r in run.values())
    V["d_est_first"] = min(r["finished"] for r in run.values())
    V["d_est_span"] = V["d_est_date"] if V["d_est_first"] == V["d_est_date"] else f"{V['d_est_first']} to {V['d_est_date']}"
    V["d_panel_date"] = sorted({r["panel_built"] for r in run.values()})[-1]
    V["d_built"] = datetime.date.today().isoformat()
    # ---- item 1: recovery in log points
    reg_ = lambda h: 100 - e(f"rc.rise.left.{h}") * 100
    V["d_rg4"], V["d_rg6"] = f(reg_(4), 0), f(reg_(6), 0)
    V["d_rg4_band"], V["d_rg6_band"] = f(100 - e("rc.band.left.4") * 100, 0), f(100 - e("rc.band.left.6") * 100, 0)
    V["d_rg4_ord"], V["d_rg6_ord"] = f(100 - e("rc.ord.left.4") * 100, 0), f(100 - e("rc.ord.left.6") * 100, 0)
    for h in (4, 6):
        lo, hi = e(f"rc.rise.left.{h}.lo"), e(f"rc.rise.left.{h}.hi")
        V[f"d_rg{h}_lo"], V[f"d_rg{h}_hi"] = f(100 - hi * 100, 0), f(100 - lo * 100, 0)
        V[f"d_rg{h}_open"] = "yes" if (hi >= 1.99 or lo <= -0.99) else "no"
        V[f"d_rg{h}_se"] = f(se(f"rc.rise.left.{h}") * 100, 0)
        _l, _s = e(f"rc.rise.left.{h}"), se(f"rc.rise.left.{h}")
        V[f"d_rg{h}_dlo"], V[f"d_rg{h}_dhi"] = f(100 - (_l + 1.96 * _s) * 100, 0), f(100 - (_l - 1.96 * _s) * 100, 0)
    rows = []
    for h in (2, 4, 6):
        rows.append([td(f"{h} years"), cc(f"rc.rise.mean.{h}", 1), cc(f"rc.rise.p10.{h}", 1), cc(f"rc.rise.p25.{h}", 1),
                     cc(f"rc.rise.depth.{h}", 0), cc(f"rc.band.depth.{h}", 0), td(f(e(f"rc.ord.depth.{h}"), 0))])
    B["tab_recov"] = table(["Change from year t to", "Mean, per 1-pt rise", "10th percentile, per 1-pt rise",
                            "25th percentile, per 1-pt rise", "Extra losers: average change (slope)",
                            "Extra losers: average change (large rise vs flat)", "Ordinary large losers: average change"], rows)
    B["fig_recpath"] = dotwhisker(
        [hdr("Men pushed into a large loss by a software rise (slope)")]
        + [dict(label=f"Change to {h} years", est=e(f"rc.rise.depth.{h}"), se=se(f"rc.rise.depth.{h}"), series="s1") for h in (2, 4, 6)]
        + [hdr("Ordinary large losers (no SE: a sample average)")]
        + [dict(label=f"Change to {h} years", est=e(f"rc.ord.depth.{h}"), se=0.0001, series="s2") for h in (2, 4, 6)],
        "Average change in relative log earnings of the extra losers and of ordinary large losers, 2, 4 and 6 years after the start",
        "log points relative to peers, from year t", lw=300)
    # ---- item 2: size, thresholds, dollars
    rows = []
    for c in (20, 30, 50, 70, 100):
        rows.append([td(f"{c}+ log points"), td(V[f"sz_rate{c}"]), cc(f"sz.rise.loss{c}"), cc(f"sz.band.loss{c}"), pcell(f"sz.band.loss{c}")])
    for lo, hi in [(30, 50), (50, 70), (70, 100), (100, None)]:
        lab = f"{lo}-{hi} log points" if hi else f"{lo}+ log points"
        rows.append([td(f"<i>Only</i> {lab}"), td(V[f"sz_ratebin{lo}"]), cc(f"sz.rise.bin{lo}"), cc(f"sz.band.bin{lo}"), td("&ndash;")])
    B["tab_size"] = table(["Two-year loss of", "Share of men from 1990, %", "Per 1-pt rise, pp", "After a large rise, pp", "Bootstrap p (large rise)"], rows)
    V["d_mdepth"] = f(-e("sz.rise.depth"), 0)
    V["d_mdepth_se"] = f(se("sz.rise.depth"), 0)
    V["d_mdepth_band"] = f(-e("sz.band.depth"), 0)
    V["d_odepth"] = f(-e("sz.ord.depth"), 0)
    V["d_share_3070"] = f((e("sz.band.bin30") + e("sz.band.bin50")) / e("sz.band.loss30") * 100, 0)
    usd = lambda x: f"${x / 1000:,.0f}k" if x < 1e6 else f"${x / 1e6:.2f}m"
    # arithmetic check (review 2026-12-09): every expected cost = probability x present value of the current run
    for k in ["band", "pt", "mm", "ord"]:
        for q in ["recovers", "lasts"]:
            pr = e("usd.p_mm") if k == "mm" else e("sw.loss30.band.rise30")
            assert abs(e(f"usd.{k}.{q}.exp") - pr / 100 * e(f"usd.{k}.{q}.pv")) <= 0.01 * e(f"usd.{k}.{q}.exp") + 1, f"stale dollars {k}.{q}"
    assert abs(e("usd.p") - e("sw.loss30.band.rise30")) < 1e-6, "dollars block older than the dose block"
    for k in ["band.recovers", "band.lasts", "pt.recovers", "pt.lasts", "mm.recovers", "mm.lasts", "ord.recovers", "ord.lasts"]:
        for q in ["pv", "six", "exp"]:
            V[f"d_usd_{k.replace('.', '_')}_{q}"] = usd(e(f"usd.{k}.{q}")) if q != "exp" else f"${e(f'usd.{k}.{q}'):,.0f}"
        V[f"d_usd_{k.replace('.', '_')}_pct"] = f(e(f"usd.{k}.pct"), 0)
    V["d_earn_big"] = f"${e('sz.earn_med_big') / 1000:,.0f}k"
    V["d_age_big"] = f(e("sz.age_med_big"), 0)
    rows = []
    for k, lab in [("band.recovers", "Large-rise path (main); nothing lost after six years"),
                   ("band.lasts", "Large-rise path (main); the six-year loss lasts to 65"),
                   ("pt.recovers", "Slope path; nothing lost after six years"),
                   ("pt.lasts", "Slope path; the six-year loss lasts to 65"),
                   ("mm.recovers", "Moment-matched shock; nothing lost after six years"),
                   ("mm.lasts", "Moment-matched shock; the six-year loss lasts to 65"),
                   ("ord.recovers", "Path of ordinary large losses; nothing lost after six years"),
                   ("ord.lasts", "Path of ordinary large losses; the six-year loss lasts to 65")]:
        kk = k.replace(".", "_")
        rows.append([td(lab), td(V[f"d_usd_{kk}_six"]), td(V[f"d_usd_{kk}_pv"]), td(V[f"d_usd_{kk}_pct"]), td(V[f"d_usd_{kk}_exp"])])
    B["tab_usd"] = table(["Loss path of one extra loser", "Earnings lost in the first six years", "Present value to 65 (3% a year)",
                          "Share of the present value of his earnings to 65, %", "Expected cost per man in a large-rise industry"], rows)
    # ---- item 8: job market
    rows = []
    for oc, lab in [("loss30", "Large loss, pp"), ("gain30", "Large gain, pp"), ("g_ann", "Growth, % a year")]:
        rows.append([td(lab), cc(f"cy.{oc}.tight"), cc(f"cy.{oc}.slack"), cc(f"cy.{oc}.diff"), cc(f"cy.{oc}.big_tight"),
                     cc(f"cy.{oc}.big_slack"), cc(f"cy.{oc}.inter")])
    B["tab_cycle"] = table(["Outcome", "Per 1-pt rise: tight market", "Slack market", "Slack minus tight", "Large rise: tight",
                            "Large rise: slack", "Change in the slope per 1 pt of unemployment"], rows)
    rows = []
    for key, lab in [("bg.t.g_ann", "Growth, all men (% a year; main measure: unemployment at t)"),
                     ("bg.m2.g_ann", "Growth, all men; unemployment at t-2 (start of the rise)"),
                     ("bg.win.g_ann", "Growth, all men; unemployment averaged over t to t+2"),
                     ("bg.part.stay", "Part of growth from men who stay in their origin industry"),
                     ("bg.part.move", "Part of growth from men who move to another industry"),
                     ("bg.prob.stay", "Stay in the origin industry, pp"),
                     ("bg.exit", "Exit: earnings below the floor at t+2, pp"),
                     ("bg.stayers.g_ann", "Men who stay: growth, % a year"),
                     ("bg.stayers.hours", "Men who stay: hours, % a year"),
                     ("bg.stayers.wage", "Men who stay: hourly pay, % a year"),
                     ("bg.stayers.wageloss", "Men who stay: hourly pay down 30+ log points, pp"),
                     ("bg.union.g_ann.hi", "Growth, origin industry with high union coverage"),
                     ("bg.union.g_ann.lo", "Growth, origin industry with low union coverage")]:
        rows.append([td(lab), cc(f"{key}.tight"), cc(f"{key}.slack"), cc(f"{key}.diff")])
    B["tab_bargain"] = table(["Per 1-pt rise", "Tight market", "Slack market", "Slack minus tight"], rows)
    rows = []
    def rrow(lab, key):
        n = E.loc[key, "n"] if key in E.index else np.nan
        return [td(lab), cc(key), cc(key + ".big"), td(f"{int(n):,}" if np.isfinite(n) else "&ndash;")]
    for key, lab in [("rc.seq.s0", "PSID, main design rebuilt (two years, industry before the window, 1990-2022)"),
                     ("rc.seq.s1", "+ windows starting 1990-2012"),
                     ("rc.seq.s2", "+ without the self-employed"),
                     ("rc.seq.s3", "+ industry coded after year t (no earnings needed at t-2)"),
                     ("rc.seq.s4", "+ without interstate movers"),
                     ("rc.seq.s5a", "+ one-year changes, 1990-1995 (annual interviews)"),
                     ("rc.seq.s5b", "+ one-year changes, 1990-1995 and 2000-2012 (odd years from the two-years-back item)"),
                     ("rc.alone.s3", "Alone: industry coded after year t"),
                     ("rc.alone.s4", "Alone: without interstate movers"),
                     ("rc.alone.s5b", "Alone: one-year changes (1990-1995 and 2000-2021)"),
                     ("rc.cps.all", "Matched CPS, windows from 1990 only (the main test, +0.05, also uses 1987-89 windows to fit its dummies)"),
                     ("rc.cps.heads", "Matched CPS, heads and husbands only"),
                     ("rc.cps.h1", "Matched CPS, income years 1990-1995")]:
        rows.append(rrow(lab, key))
    rows.append([td("Matched CPS: chance of being matched to the next March, pp"), cc("rc.cps.match"), cc("rc.cps.match.big"),
                 td(f"{int(E.loc['rc.cps.match', 'n']):,}")])
    B["tab_recon"] = table(["Design", "Per 1-pt rise, pp", "After a large rise, pp", "Windows"], rows)
    rows = []
    for key, lab in [("sipp.main", "Main: industry in year t-1, change t to t+2"),
                     ("sipp.noimp", "Without imputed earnings"),
                     ("sipp.movers_kept_only_stayers", "Without men who moved state (SIPP follows movers; check)"),
                     ("sipp.orig_t", "Industry coded in year t"),
                     ("sipp.one_year", "One-year change t to t+1"),
                     ("sipp.h1", "Windows starting 1996-2005"),
                     ("sipp.h2", "Windows starting 2009-2022"),
                     ("sipp.women", "Women")]:
        k = key + ".loss30"
        rows.append([td(lab), cc(k), cc(k + ".big"), td(f"{int(E.loc[k, 'n']):,}"), td(f(E.loc[k, "mean_y"], 1))])
    rows.append([td("PSID, main design, the SIPP&rsquo;s start years only"), cc("rc.psid_sipp_years"), cc("rc.psid_sipp_years.big"),
                 td(f"{int(E.loc['rc.psid_sipp_years', 'n']):,}"), td(f(E.loc["rc.psid_sipp_years", "mean_y"], 1))])
    B["tab_sipp"] = table(["SIPP sample", "Per 1-pt rise, pp", "After a large rise, pp", "Windows", "Large-loss share, %"], rows)
    V["d_sipp_vs_psid"] = f(E.loc["sipp.main.loss30", "n"] / E.loc["sw.loss30.rise", "n"] * 100, 0)
    rows = []
    for g_, lab in [("all", "All men in each survey&rsquo;s sample"), ("age", "Men 35-60"), ("att", "Attached, stable industry coding"),
                    ("both", "Both")]:
        rows.append([td(lab)] + [cc(f"st.{sv}.{g_}") for sv in ("psid", "sipp", "cps")])
    B["tab_stable"] = table(["Men", "PSID", "SIPP", "Matched CPS"], rows)
    rows = []
    for oc, lab in [("left", "Left before t+2 (no full-year record)"), ("no_t1", "Vanished with no record in t+1"),
                    ("signal", "Loss sign in t+1, all men"), ("left_signal", "Left after a loss sign"),
                    ("loss30w", "Large loss, men still in the panel"),
                    ("loss_or_left", "Large loss, or left after a loss sign"),
                    ("worst", "Bound: large loss, left after a loss sign, or vanished")]:
        k = f"sipp.attr.{oc}"
        rows.append([td(lab), td(f(E.loc[k, "mean_y"], 1)), cc(k), cc(k + ".big")])
    B["tab_attr"] = table(["Outcome, % of eligible men", "Share, %", "Per 1-pt rise, pp", "After a large rise, pp"], rows)
    # ---- three surveys side by side: inverse-variance pooled estimate and a test of disagreement (Cochran's Q)
    import math

    def pool(keys):
        b = np.array([E.loc[k, "coef"] for k in keys]); s_ = np.array([E.loc[k, "se"] for k in keys])
        w = 1 / s_ ** 2
        bp = float((w * b).sum() / w.sum()); sp = float(np.sqrt(1 / w.sum()))
        Q = float((w * (b - bp) ** 2).sum()); dfq = len(keys) - 1
        pq = math.exp(-Q / 2) if dfq == 2 else math.erfc(math.sqrt(Q / 2))
        return bp, sp, pq
    rows = []
    dash = td("&ndash;")
    for lab, kp, kc, ks, tag in [
            ("Each survey&rsquo;s main test (two years; CPS one year by design)", "rc.seq.s0", "cps.main.loss30",
             "sipp.main.loss30", "main"),
            ("Men 35-60 attached to work, stable industry coding", "st.psid.both", "st.cps.both", "st.sipp.both", "both"),
            ("One-year changes", "rc.alone.s5b", "cps.main.loss30", "sipp.one_year.loss30", "one"),
            ("PSID in the SIPP&rsquo;s start years", "rc.psid_sipp_years", None, "sipp.main.loss30", "years")]:
        keys = [k for k in (kp, kc, ks) if k]
        bp, sp, pq = pool(keys)
        bo, so, _ = pool([k for k in (kc, ks) if k])
        V[f"d_three_{tag}_pool"], V[f"d_three_{tag}_pool_se"], V[f"d_three_{tag}_q"] = f(bp, 2, True), f(sp, 2), pf(pq)
        V[f"d_three_{tag}_others"], V[f"d_three_{tag}_others_se"] = f(bo, 2, True), f(so, 2)
        V[f"d_three_{tag}_lo"], V[f"d_three_{tag}_hi"] = f(bp - 1.96 * sp, 1, True), f(bp + 1.96 * sp, 1, True)
        rows.append([td(lab), cc(kp), cc(kc) if kc else dash, cc(ks), td(f"{f(bp, 2, True)} ({f(sp, 2)})"),
                     td(f"{f(bo, 2, True)} ({f(so, 2)})"), td(pf(pq))])
    B["tab_three"] = table(["Large loss per 1-pt rise, pp", "PSID", "Matched CPS", "SIPP", "All three pooled",
                            "CPS and SIPP pooled", "Do they disagree? (p)"], rows)
    # ---- LEHD QWI industry footprint
    rows = []
    for oc, lab in [("sep", "Separations, % of jobs at the start of the quarter"),
                    ("fjl", "Jobs lost at shrinking employers, % of jobs"),
                    ("hir", "New hires, % of jobs"),
                    ("earn", "Pay of stable workers, log points"),
                    ("hgap", "Pay of new hires relative to stable workers, log points")]:
        k = f"lehd.men.post.{oc}"
        mean = E.loc[k, "mean_y"]
        rows.append([td(lab), td(f(mean, 1) if oc in ("sep", "fjl", "hir") else "&ndash;"), cc(k), pcell(k),
                     cc(f"lehd.men.pre.{oc}"), cc(k + ".big"), cc(f"lehd.women.post.{oc}")])
    B["tab_lehd"] = table(["Men, quarterly rate (QWI)", "Average", "Per 1-pt rise: years t+1 and t+2",
                           "Industry bootstrap p", "Placebo: years t-3 and t-2", "After a large rise", "Women, per 1-pt rise"], rows)
    V["d_lehd_fjl_rel"] = f(E.loc["lehd.men.post.fjl.rel", "coef"], 0)
    V["d_lehd_fjl_2yr"] = f(E.loc["lehd.men.post.fjl", "coef"] * 8, 1)
    V["d_lehd_sep_rel"] = f(E.loc["lehd.men.post.sep.rel", "coef"], 0)
    for k in ["inds", "t0", "t1", "states"]:
        V[f"d_lehd_{k}"] = f"{int(E.loc[f'lehd.{k}', 'coef'])}"
    V["d_lehd_cells"] = f"{int(E.loc['lehd.cells', 'coef']):,}"
    for k, kk in [("psid", "sw.loss30.rise"), ("cps", "cps.main.loss30"), ("sipp", "sipp.main.loss30")]:
        V[f"d_n_{k}"] = f"{int(E.loc[kk, 'n']):,}"
    V["d_cy_left6_tight"], V["d_cy_left6_slack"] = f(100 - e("cy.left6.tight") * 100, 0), f(100 - e("cy.left6.slack") * 100, 0)
    V["d_cy_left6_tight_se"], V["d_cy_left6_slack_se"] = f(se("cy.left6.tight") * 100, 0), f(se("cy.left6.slack") * 100, 0)
    # ---- item 10: sample
    rows = []
    for s_, lab in [("in", "In the sample (earnings known at t+2)"), ("exit", "Exit: earnings below the floor at t+2"),
                    ("missing_t2", "Missing at t+2 (left the survey, no interview, or earnings unknown)"),
                    ("no_t2", "No earnings above the floor at t-2 (broken history before)"),
                    ("no_origin", "No private origin industry at t-2 (government, private household, unknown)")]:
        rows.append([td(lab), td(V[f"smp_drop_{s_}"]), td(V[f"smp_drop_{s_}_bottom"]), td(V[f"smp_drop_{s_}_college"]),
                     td(V[f"smp_drop_{s_}_age"]), td(f"${e(f'smp.drop.{s_}.earn_med') / 1000:,.0f}k")])
    B["tab_drop"] = table(["Men with earnings at t (from 1990, aged 27-58)", "Share, %", "In the bottom earnings third at t, %",
                           "College degree, %", "Average age", "Median earnings at t"], rows)
    # ---- item 6: software by type
    rows = []
    for oc in ["loss30", "gain30", "g_ann", "drop_half"]:
        rows.append([td(OUTLAB[oc]), cc(f"swt.pur.{oc}"), pcell(f"swt.pur.{oc}"), cc(f"swt.own.{oc}"), pcell(f"swt.own.{oc}"),
                     cc(f"swt.joint.pur.{oc}"), cc(f"swt.joint.own.{oc}")])
    B["tab_swtype"] = table(["Outcome", "Purchased software (prepackaged + custom)", "Bootstrap p", "Own-account software",
                             "Bootstrap p", "Both together: purchased", "Both together: own-account"], rows)
    V["d_swt_pur_sd"] = f(e("swt.pur.loss30") * e("swt.sd.pur"), 1)
    V["d_swt_own_sd"] = f(e("swt.own.loss30") * e("swt.sd.own"), 1)
    # ---- item 7: holdout and CPS
    TL = dict([("L2", "t-4 to t-2"), ("L0", "t-2 to t"), ("D", "t to t+2"), ("c4", "t-2 to t+2"), ("pre4", "t-4 to t"),
               ("pre6", "t-6 to t"), ("lag4", "t-6 to t-2")])
    rows = [[td(f"Rise over {lab}" + (" <b>(picked)</b>" if list(TL).index(k) == int(e("ho.pick")) else "")),
             cc(f"ho.{k}.h1"), cc(f"ho.{k}.h2")] for k, lab in TL.items()]
    B["tab_holdout"] = table(["Timing of the software/sales rise", "Windows starting 1990-2005 (used to pick)", "Windows starting 2006-2022 (holdout)"], rows)
    V["d_ho_pick"] = list(TL.values())[int(e("ho.pick"))]
    # ---- reviewer notes: spending vs gross output, the window, permanent vs temporary
    if "rev.num_up" in E.index:
        n = lambda k: f"{int(e(k)):,}"
        rows = [[td("Spending part rises (software spending up, sales held at end level)"), cc("rev.num_up"), pcell("rev.num_up")],
                [td("Sales part rises (sales down, spending held at start level)"), cc("rev.den_up"), pcell("rev.den_up")],
                [td("Spending part falls"), cc("rev.num_dn"), td("&ndash;")],
                [td("Sales part falls (sales up)"), cc("rev.den_dn"), td("&ndash;")],
                [td("Log change in software spending, per 10 log points"), cc("rev.log_sw"), pcell("rev.log_sw")],
                [td("Log change in gross output, per 10 log points"), cc("rev.log_go"), pcell("rev.log_go")],
                [td(f"Large rise driven by spending ({n('rev.n_big_spend')} windows)"), cc("rev.big_spend"), pcell("rev.big_spend")],
                [td(f"Large rise driven by falling sales ({n('rev.n_big_sales')} windows)"), cc("rev.big_sales"), td("&ndash;")],
                [td(f"Large rise, output grew ({n('rev.n_big_grew')} windows)"), cc("rev.big_grew"), pcell("rev.big_grew")],
                [td("Large rise, output fell"), cc("rev.big_fell"), td("&ndash;")],
                [td("Large rise, output-growth fifths by year held fixed"), cc("rev.big_gofifths"), pcell("rev.big_gofifths")],
                [td("Large rise, output growth and its square held fixed"), cc("rev.big_golin"), td("&ndash;")],
                [td(f"Spending alone up 0.3+ pts of sales, against all other windows ({n('rev.n_numonly')} windows)"), cc("rev.big_numonly"), pcell("rev.big_numonly")],
                [td("Software rise, with R&amp;D/sales rise in the same regression"), cc("rev.joint_sw"), pcell("rev.joint_sw")],
                [td("R&amp;D/sales rise, with software rise in the same regression"), cc("rev.joint_rd"), pcell("rev.joint_rd")]]
        B["tab_revparts"] = table(["Measure (men, windows from 1990)", "Extra men with a large loss, pp (SE)", "Bootstrap p"], rows)
        rows = []
        for k in range(1, 7):
            lab = f"{k} year{'s' if k > 1 else ''} to t" + (" <b>(main)</b>" if k == 2 else "")
            rows.append([td(lab), cc(f"rev.win{k}"), pcell(f"rev.win{k}") if k != 2 else pcell("sw.loss30.rise"),
                         td(f(e(f"rev.winbig{k}.cut"), 2)), cc(f"rev.winbig{k}"), td(n(f"rev.winbig{k}.n"))])
        B["tab_revwin"] = table(["Rise measured over", "Per 1-pt rise", "Bootstrap p", "Large rise = at least (pts)",
                                 "After a large rise (vs flat)", "Large-rise windows"], rows)
        rows = [[td(lab), cc(f"rev.place.{k}")] for k, lab in
                [("m4m2", "t-4 to t-2 (ends two years before the window)"), ("m3m1", "t-3 to t-1"), ("m2m1", "t-2 to t-1 (one year)"),
                 ("m1m0", "t-1 to t (one year, just before)"), ("m1p1", "t-1 to t+1 (straddles the start)"), ("p0p2", "t to t+2 (during the window)")]]
        B["tab_revplace"] = table(["Rise measured over (window = t to t+2)", "Per 1-pt rise"], rows)
        rows = []
        for h in (4, 6):
            for spec, lab in [("rise", "per 1-pt rise"), ("band", "after a large rise")]:
                left = e(f"rc.{spec}.left.{h}") * 100
                left = 0.0 if abs(left) < 0.5 else left
                rows.append([td(f"{h} years, {lab}"), td(f"{left:.0f}% ({se(f'rc.{spec}.left.{h}') * 100:.0f})"),
                             td(pf(e(f"rev.pt.{spec}.{h}.zero"))), td(pf(e(f"rev.pt.{spec}.{h}.one"))),
                             td(f"{pf(e(f'rev.pt.{spec}.{h}.ord'))} ({e(f'rc.ord.left.{h}') * 100:.0f}%)")])
        B["tab_revpt"] = table(["Horizon and measure", "Share of the extra loss still there, log points (SE)",
                                "p: all temporary (0%)", "p: all permanent (100%)", "p: same as ordinary losses (their share)"], rows)
        if "wk.notwork.2.rise" in E.index:
            rows = []
            for nm, lab in [("notwork", "Not working at interview"), ("invol", "Laid off or unemployed (involuntary)"),
                            ("vol", "Retired, keeping house or in school (voluntary)"), ("retired", "Retired"),
                            ("zerohrs", "No hours worked in the year")]:
                rows.append([td(lab), td(f(E.loc[f"wk.{nm}.2.rise", "mean_y"], 1)), cc(f"wk.{nm}.2.rise"), pcell(f"wk.{nm}.2.rise"),
                             cc(f"wk.{nm}.2.band"), cc(f"wk.{nm}.6.rise") if f"wk.{nm}.6.rise" in E.index else td("&ndash;"),
                             cc(f"wk.{nm}.2.rise50") if f"wk.{nm}.2.rise50" in E.index else td("&ndash;")])
            rows.append([td("Left the survey by t+4 / t+6"), td(f(E.loc["wk.left.6.rise", "mean_y"], 1) + " (t+6)"), cc("wk.left.4.rise"),
                         td("&ndash;"), cc("wk.left.4.band"), cc("wk.left.6.rise"), td("&ndash;")])
            if "jr.displaced.rise" in E.index:
                rows2 = [[td("Job ended: laid off, fired, or employer closed or moved (involuntary)"), td(f(E.loc["jr.displaced.rise", "mean_y"], 1)), cc("jr.displaced.rise"), pcell("jr.displaced.rise"), cc("jr.displaced.band")],
                         [td("Job ended: quit, resigned or retired (voluntary)"), td(f(E.loc["jr.quit.rise", "mean_y"], 1)), cc("jr.quit.rise"), pcell("jr.quit.rise"), cc("jr.quit.band")],
                         [td("Any job ended"), td(f(E.loc["jr.job_ended.rise", "mean_y"], 1)), cc("jr.job_ended.rise"), pcell("jr.job_ended.rise"), cc("jr.job_ended.band")],
                         [td("<b>Large loss together with an involuntary job end</b>"), td(f(E.loc["jr.loss_disp.rise", "mean_y"], 1)), cc("jr.loss_disp.rise"), pcell("jr.loss_disp.rise"), cc("jr.loss_disp.band")],
                         [td("<b>Large loss without one</b>"), td(f(E.loc["jr.loss_nodisp.rise", "mean_y"], 1)), cc("jr.loss_nodisp.rise"), pcell("jr.loss_nodisp.rise"), cc("jr.loss_nodisp.band")],
                         [td("Large loss, all (same male heads)"), td(f(E.loc["jr.loss_all.rise", "mean_y"], 1)), cc("jr.loss_all.rise"), td("&ndash;"), cc("jr.loss_all.band")]]
                if "jr.tenend.years.2.rise" in E.index:
                    rows2 += [[td("Years with current employer, end of window (average, years)"), td(f(E.loc["jr.tenend.years.2.rise", "mean_y"], 1)), cc("jr.tenend.years.2.rise"), pcell("jr.tenend.years.2.rise"), cc("jr.tenend.years.2.band")],
                              [td("Started with current employer in the last three years"), td(f(E.loc["jr.tenend.new.2.rise", "mean_y"], 1)), cc("jr.tenend.new.2.rise"), pcell("jr.tenend.new.2.rise"), cc("jr.tenend.new.2.band")],
                              [td("Years with current employer, four years later (average, years)"), td(f(E.loc["jr.tenend.years.6.rise", "mean_y"], 1)), cc("jr.tenend.years.6.rise"), td("&ndash;"), cc("jr.tenend.years.6.band")]]
                B["tab_jobend"] = table(["Male heads, during the window", "Share from 1990, %", "Per 1-pt rise", "Bootstrap p", "After a large rise (vs flat)"], rows2)
            if "gp.ent.loss30.band" in E.index:
                rows_g = []
                for lab, kb, kr, kg, kgr in [
                        ("Men in the same industry at t-2 and t (incumbents through the rise)", "gp.inc.loss30.band", "gp.inc.loss30.rise", "gp.inc.gain30.band", "gp.inc.g_ann.band"),
                        ("Incumbents by years in the industry: six or more", "wk.ten.big_long", "wk.ten.rise_long", None, None),
                        ("Incumbents by years in the industry: fewer than six", "wk.ten.big_short", "wk.ten.rise_short", None, None),
                        ("Male heads by years with the employer: five or more", "jr.ten.big_long", None, None, None),
                        ("Male heads by years with the employer: fewer than five", "jr.ten.big_short", None, None, None),
                        ("<b>Entrants: men who joined the industry during the rise</b> (industry at t)", "gp.ent.loss30.band", "gp.ent.loss30.rise", "gp.ent.gain30.band", "gp.ent.g_ann.band"),
                        ("The same entrants, by the industry they left (main design)", "gp.entorig.loss30.band", None, None, None)]:
                    rows_g.append([td(lab), cc(kb), pcell(kb), cc(kr) if kr else td("&ndash;"), cc(kg) if kg else td("&ndash;"), cc(kgr) if kgr else td("&ndash;")])
                B["tab_entr"] = table(["Men", "Large loss after a large rise, pp", "Bootstrap p", "Large loss per 1-pt rise", "Large gain after a large rise", "Growth after a large rise, % a year"], rows_g)
                rows_g = []
                for lab, pre in [("National rate (main split)", "cy"), ("State rate, level", "gp.lvl"), ("State rate relative to the national rate", "gp.rel")]:
                    rows_g.append([td(lab), cc(f"{pre}.loss30.slack"), cc(f"{pre}.loss30.tight"), cc(f"{pre}.loss30.diff"),
                                 cc(f"{pre}.g_ann.slack"), cc(f"{pre}.g_ann.tight"), cc(f"{pre}.g_ann.diff")])
                B["tab_state"] = table(["Slack measured by", "Large loss: slack", "Large loss: tight", "Difference", "Growth: slack", "Growth: tight", "Difference"], rows_g)
            B["tab_work"] = table(["Status (men working at t-2 and t)", "Share from 1990, % (t+2)", "Per 1-pt rise, t+2", "Bootstrap p",
                                   "After a large rise, t+2", "Per 1-pt rise, t+6", "Per 1-pt rise, t+2, men 50+"], rows)
        for k in ("rise", "band"):
            for h in (4, 6):
                for t_ in ("zero", "one", "ord"):
                    V[f"d_pt_{k}_{h}_{t_}"] = pf(e(f"rev.pt.{k}.{h}.{t_}"))
            V[f"d_left6_{k}"] = f(e(f"rc.{k}.left.6") * 100, 0)
            V[f"d_left6_{k}_se"] = f(se(f"rc.{k}.left.6") * 100, 0)
        V["d_revspend_share"] = f(e("rev.n_big_spend") / (e("rev.n_big_spend") + e("rev.n_big_sales")) * 100, 0)
    rows = []
    for k, lab in [("cps.main.loss30", "Large loss (30+ log points)"), ("cps.main.gain30", "Large gain (30+ log points)"),
                   ("cps.main.g_ann", "Average change, log points")]:
        rows.append([td(lab), td(f(E.loc[k, "mean_y"], 1)), cc(k), pcell(k), cc(k + ".band")])
    rows.append([td("Large loss, income years 1990-2001"), td("&ndash;"), cc("cps.main.loss30.h1"), td("&ndash;"), td("&ndash;")])
    rows.append([td("Large loss, income years 2002-2013"), td("&ndash;"), cc("cps.main.loss30.h2"), td("&ndash;"), td("&ndash;")])
    rows.append([td("Large loss, imputed earnings kept"), td(f(E.loc["cps.withimp.loss30", "mean_y"], 1)), cc("cps.withimp.loss30"), td("&ndash;"), td("&ndash;")])
    rows.append([td("Large loss, self-employed included"), td(f(E.loc["cps.withself.loss30", "mean_y"], 1)), cc("cps.withself.loss30"), td("&ndash;"), td("&ndash;")])
    B["tab_cps"] = table(["Matched March CPS, men 25-60, one-year change", "Average from 1990", "Per 1-pt rise", "Bootstrap p",
                          "After a large rise (vs flat)"], rows)
    # ---- item 5: occupations
    rows = []
    for m, nm in [("aioe", "AI exposure (Felten, Raj and Seamans)"), ("gpt", "Exposure to large language models (Eloundou and coauthors)")]:
        for th, tl in [("low", "least exposed third"), ("mid", "middle third"), ("high", "most exposed third")]:
            rows.append([td(f"{nm}: {tl}"), td(V[f"occ_{m}_{th}_n"]), td(V[f"occ_{m}_{th}_mean"]), cc(f"occ.{m}.{th}"), cc(f"occ.{m}.big.{th}")])
        rows.append([td(f"<b>{nm}: most minus least exposed</b>"), td("&ndash;"), td("&ndash;"), cc(f"occ.{m}.hml"), td("&ndash;")])
    B["tab_occ"] = table(["Origin occupation", "Windows from 1990", "Large-loss share, %", "Extra large losses per 1-pt rise", "After a large rise"], rows)
    # ---- item 3: household income and the jump
    rows = []
    for k, lab in [("loss", "Large loss (30+ log points)"), ("loss70", "Loss of 70+ log points"), ("mean", "Average change, log points"),
                   ("p10", "10th percentile of the change")]:
        own = {"loss": "loss_own", "mean": "mean_own"}.get(k)
        rows.append([td(lab), cc(f"hh.rise.{k}"), pcell(f"hh.rise.{k}"), cc(f"hh.rise.{own}") if own else td("&ndash;"),
                     cc(f"hh.band.{k}"), cc(f"hh.band.{own}") if own else td("&ndash;")])
    B["tab_hh"] = table(["Two-year change", "Household income: per 1-pt rise", "Bootstrap p", "His own earnings, same men: per 1-pt rise",
                         "Household income: after a large rise", "His own earnings: after a large rise"], rows)
    rows = []
    for h in (2, 4, 6):
        rows.append([td(f"{h} years"), cc(f"hh.band.path.{h}", 0), cc(f"hh.rise.path.{h}", 0), td(f(e(f"hh.ord.path.{h}"), 0))])
    B["tab_hhpath"] = table(["Household income change from year t to", "Extra own-earnings losers (large rise vs flat)",
                             "Extra losers (slope)", "Ordinary large own-earnings losers"], rows)
    V["d_bl_lower"] = f((1 - e("sw.cut.30") / e("sw.loss30.band.rise30")) * 100, 0)
    V["d_jump_p_year"] = f(e("jump.p_big") / 2, 2)               # annual hazard in a year with a large rise
    V["d_jump_avg_p_year"] = f(e("jump.p_big") / 2 * 0.07, 3)    # 'avg': annual hazard x 7% of worker-years
    V["d_jump_high_p_year"] = f(e("jump.p_big") / 2 * 0.25, 2)   # 'high': annual hazard x a quarter of windows
    for k_, sh_ in (("avg", 0.07), ("high", 0.25)):                 # chance of at least one jump, ages 25-63
        V[f"d_jump_life_{k_}"] = f((1 - (1 - e("jump.p_big") / 100 / 2 * sh_) ** 39) * 100, 1)
    V["d_hh_cushion"] = f((1 - e("hh.rise.loss") / e("hh.rise.loss_own")) * 100, 0)
    _w = {g: e(f"sw.who.loss30.earn3.{g}") for g in ("bottom", "middle", "top")}   # thirds are equal-sized
    V["d_who_share_bottom"] = f(_w["bottom"] / sum(_w.values()) * 100, 0)
    V["d_who_share_top"] = f(_w["top"] / sum(_w.values()) * 100, 0)
    V["d_jump_low_avg_p_year"] = f(e("jump.low.p") / 2 * 0.07, 3)
    SC = [("once40", "One large rise at 40; recovers after six years"), ("once40_lasting", "One large rise at 40; the six-year loss lasts"),
          ("once40_ordinary", "One large rise at 40; recovers like ordinary losses"),
          ("avg", f"Average exposure 1990-2022: {V['d_jump_avg_p_year']}% a year (7% of windows); lasting"),
          ("avg_ordinary", f"Average exposure: {V['d_jump_avg_p_year']}% a year; ordinary-loss path"),
          ("high", f"High-exposure career: {V['d_jump_high_p_year']}% a year (a quarter of windows); lasting"),
          ("high_ordinary", f"High-exposure career: {V['d_jump_high_p_year']}% a year; ordinary-loss path"),
          ("once40_low", "<i>Low case:</i> one large rise at 40; probability scaled by the pooled surveys; lasting"),
          ("avg_low", f"<i>Low case:</i> average exposure ({V['d_jump_low_avg_p_year']}% a year); probability scaled by the pooled surveys; lasting")]
    rows = []
    for k, lab in SC:
        rows.append([td(lab), td(f(e(f"jump.g5.{k}.incloss"), 2)), td(f(e(f"jump.g5.{k}.cost"), 2)), td(f(e(f"jump.g10.{k}.cost"), 2)),
                     td(f(e(f"jump.g5.{k}.share45") - e("jump.g5.none.share45"), 1, True)),
                     td(f(e(f"jump.g10.{k}.share45") - e("jump.g10.none.share45"), 1, True)),
                     td(f(e(f"jump.g10.{k}.share30") - e("jump.g10.none.share30"), 1, True))])
    V["d_jump_maxshare"] = f(max(abs(e(f"jump.g{g}.{k}.share{a}") - e(f"jump.g{g}.none.share{a}"))
                                 for k, _ in SC for g in (5, 10) for a in (30, 45, 60)), 0)
    B["tab_jump"] = table(["Scenario (household income jump)", "Expected income lost, % of PV of working-life income",
                           "Welfare cost, % of consumption (risk aversion 5)", "Welfare cost (risk aversion 10)",
                           "Stock share at 45, change in pp (5)", "Stock share at 45, change (10)", "Stock share at 30, change (10)"], rows)
    for g in (5, 10):
        for a in (30, 45, 60):
            V[f"d_j{g}_base{a}"] = f(e(f"jump.g{g}.none.share{a}"), 0)
    # ---- item 4: stock returns
    rows = []
    for nm, lab in [("during", "While software/sales rises (years t-1, t)"), ("next2", "The next two years (t+1, t+2)"),
                    ("next4", "The next four years (t+1 to t+4)")]:
        rows.append([td(lab), cc(f"ret.ind.{nm}.rise"), cc(f"ret.ind.{nm}.big")])
    B["tab_ret_ind"] = table(["Industry stock return relative to the market, log points over", "Per 1-pt rise", "After a large rise"], rows)
    rows = [[td("Market return over the window above / below its median"), cc("ret.w.mkt_up"), cc("ret.w.mkt_down"), cc("ret.w.mkt_diff"), cc("ret.w.mkt_inter")],
            [td("Own industry&rsquo;s return relative to the market above / below its median"), cc("ret.w.ind_up"), cc("ret.w.ind_down"), cc("ret.w.ind_diff"), cc("ret.w.ind_inter")]]
    B["tab_ret_w"] = table(["Extra large losses per 1-pt rise when", "Returns high", "Returns low", "High minus low", "Change per 10 log points of return"], rows)


def main():
    E = pd.concat([pd.read_csv(fn) for fn in sorted(glob.glob(os.path.join(OUT, "ai_est_*.csv")))])
    assert E["key"].is_unique, E[E["key"].duplicated()]["key"].tolist()
    E = E.set_index("key")
    V, B = {}, {}
    fin = lambda x: isinstance(x, (int, float, np.floating)) and np.isfinite(x)
    for key, r in E.iterrows():
        b, k = key.replace(".", "_"), int(r["k"])
        has_se = fin(r["se"])
        V[b], V[b + "_s"], V[b + "_abs"] = f(r["coef"], k, has_se), f(r["coef"], k, True), f(abs(r["coef"]), k)
        V[b + "_1"], V[b + "_abs1"] = f(r["coef"], 1, has_se), f(abs(r["coef"]), 1)
        if has_se:
            V[b + "_se"], V[b + "_t"] = f(r["se"], k), f(r["coef"] / r["se"], 1, True)
            V[b + "_se1"] = f(r["se"], 1)
        if fin(r["p_wild"]):
            V[b + "_p"] = pf(r["p_wild"])
        if fin(r["n"]) and key + ".n" not in E.index:
            V[b + "_n"] = f"{int(r['n']):,}"
        if not has_se and k == 0 and abs(r["coef"]) >= 1000 and not key.endswith("year"):
            V[b] = f"{int(round(r['coef'])):,}"
        if fin(r["mean_y"]):
            V[b + "_mean"] = f(r["mean_y"], 3 if k >= 3 else (2 if ".cut." in key else 1))
    e = lambda key: E.loc[key, "coef"]
    se = lambda key: E.loc[key, "se"]

    def cc(key, k=None):
        r = E.loc[key]
        return coef_cell(r["coef"], r["se"], int(r["k"]) if k is None else k)

    def pcell(key):
        p = E.loc[key, "p_wild"] if key in E.index else np.nan
        return f"<td>{pf(p)}</td>" if fin(p) else "<td>&ndash;</td>"

    # ---- derived values
    V["d_typ"] = f(e("sw.loss30.rise") * e("sw.mean_rise"), 1)
    V["d_band_men"] = f(e("sw.loss30.band.rise30.n") / e("sw.n_post") * 100, 0)
    V["d_last6_share"] = f(e("sw.same.last6") / e("sw.same.l2") * 100, 0)
    V["d_last4_share"] = f(e("sw.same.last4") / e("sw.same.l2") * 100, 0)
    V["d_rec6_share"] = f(e("sw.same.rec6") / e("sw.same.l2") * 100, 0)
    V["d_pctpt"] = f(e("sw.share_1pt"), 1)
    V["d_sd_units"] = f(1 / e("sw.sd"), 1)
    boot = E[E["p_wild"].notna()]
    V["d_tests"], V["d_tests_sig"] = str(len(boot)), str(int((boot["p_wild"] < 0.05).sum()))
    V["d_tests_chance"] = f(len(boot) * 0.05, 1)
    # exploratory comparisons without a bootstrap test: the job-market and bargaining splits (Sections 'job market' and
    # its bargaining part) and the occupation thirds. Count each between-group difference once (cy.* repeat bg.t.*).
    ex = E[E.index.str.match(r"^(bg\.|occ\.|gp\.lvl\.|gp\.rel\.).*\.(diff|dd|inter|hml|big_diff)$") | E.index.isin(["cy.loss30.big_diff", "cy.gain30.big_diff",
                                                                                     "cy.g_ann.big_diff", "cy.loss30.inter",
                                                                                     "cy.gain30.inter", "cy.g_ann.inter"])]
    ex = ex[ex["se"].notna()]
    tt = (ex["coef"] / ex["se"]).abs()
    V["d_expl_n"], V["d_expl_sig"] = str(len(ex)), str(int((tt >= 1.96).sum()))
    V["d_expl_chance"] = f(len(ex) * 0.05, 1)
    V["d_all_tests"] = str(len(boot) + len(ex))
    mult = e("jump.low.mult")
    V["d_lc_band_c"] = f(e("sw.loss30.band.rise30") * mult / 100 * 1000, 0)
    V["d_band_c"] = f(e("sw.loss30.band.rise30") * mult, 1)
    V["d_mult_pct"] = f(mult * 100, 0)
    V["d_mult_inv"] = f(1 / mult, 0)
    V["d_mult_hi_pct"] = f(e("jump.low.mult_hi") * 100, 0)
    V["d_tests_sw_loss"] = str(int((boot[boot.index.str.contains("loss30|same|rif|chk.four")]["p_wild"] < 0.05).sum()))
    V["d_lc_band"] = f(e("sw.loss30.band.rise30") / 100 * 1000, 0)                  # extra losers per 1,000 men
    V["d_lc_last"] = f(e("sw.same.last6") / e("sw.same.l2") * e("sw.loss30.band.rise30") / 100 * 1000, 0)
    V["d_women_minus_men"] = f(e("sw.women_minus_men.loss30"), 2, True)       # pooled model, controls interacted with sex
    V["d_women_minus_men_se"] = f(se("sw.women_minus_men.loss30"), 2)
    for nm in ["ratio6", "ratio4"]:
        V[f"d_{nm}_lo"], V[f"d_{nm}_hi"] = f(e(f"sw.{nm}.lo"), 0), f(e(f"sw.{nm}.hi"), 0)
    # recovery framing: share of the extra losses recovered = 100 - share that lasts
    V["d_rec4_share"] = f(e("sw.same.rec4") / e("sw.same.l2") * 100, 0)
    V["d_ord_rec6"] = f(100 - e("sw.same.lastshare"), 0)                   # ordinary large losses
    # four-year analogue from the same sample: mean_y is the post-1990 mean of each outcome (last6/l2 reproduces lastshare)
    V["d_ord_rec4"] = f(100 - E.loc["sw.same.last4", "mean_y"] / E.loc["sw.same.l2", "mean_y"] * 100, 0)
    for h in ["6", "4"]:
        rlo, rhi = 100 - e(f"sw.ratio{h}.hi"), 100 - e(f"sw.ratio{h}.lo")
        V[f"d_rec{h}_lo"], V[f"d_rec{h}_hi"] = f(rlo, 0), f(rhi, 0)            # exact interval (tables)
        lo_t = f"{f(max(rlo, 0), 0)}%"
        hi_t = "full recovery" if rhi >= 99.5 else f"{f(rhi, 0)}%"
        V[f"d_rec{h}_ci"] = f"{lo_t} to {hi_t}" if rhi < 99.5 else f"{lo_t} up to {hi_t}"   # prose
    lev = rd("ai_leverage.csv")
    for m in ["sw", "rdgo"]:
        t3 = lev[(lev.measure == m) & (lev["rank"] == 0)]["bea_code"].iloc[0].split(";")
        tt = lev[(lev.measure == m) & (lev["rank"] > 0)].set_index("bea_code")["bea_title"]
        V[f"top3names_{m}"] = ", ".join(short(c, tt.get(c, c)).lower() for c in t3)
    trend, chg, rec = rd("ai_bea_trend.csv"), rd("ai_bea_changes.csv"), rd("ai_bea_recent.csv")
    T = trend.set_index("year")
    for y in (1980, 1990, 2000, 2010, 2021, 2022, 2023, 2025):
        V[f"sw_go_{y}"], V[f"rd_go_{y}"] = f(T.loc[y, "sw_go"], 2), f(T.loc[y, "rd_go"], 2)
    C = chg[chg["measure"] == "sw"].set_index("end_year")
    V["big_9022"] = f(C.loc[1990:2022, "share_big"].mean() * 100, 0)
    V["big_2025"], V["big_2023"] = f(C.loc[2025, "share_big"] * 100, 0), f(C.loc[2023, "share_big"] * 100, 0)
    V["big_2000"], V["big_2020"] = f(C.loc[2000, "share_big"] * 100, 0), f(C.loc[2020, "share_big"] * 100, 0)
    V["big_9701"], V["big_1520"] = f(C.loc[1997:2001, "share_big"].mean() * 100, 0), f(C.loc[2015:2020, "share_big"].mean() * 100, 0)
    V["big_8892"] = f(C.loc[1988:1992, "share_big"].mean() * 100, 0)
    V["chg_2025"], V["chg_2020"], V["chg_2000"] = f(C.loc[2025, "mean_change"], 2), f(C.loc[2020, "mean_change"], 2), f(C.loc[2000, "mean_change"], 2)
    smp = rd("sample.csv").iloc[0]
    V["n_persons"] = f"{int(smp['persons']):,}"
    V["BIG"] = "0.3"

    # ---- figures
    B["fig_trend"] = linechart([("Software", "s1", list(zip(trend.year, trend.sw_go))), ("R&D", "s2", list(zip(trend.year, trend.rd_go)))],
                               "Software and R&D investment as a percentage of gross output, private industries, 1963-2025",
                               "% of gross output (sales)", shade=(2022, 2025, "after the PSID data"))
    cs = chg[(chg.measure == "sw") & (chg.end_year >= 1967)]
    B["fig_share"] = barchart(list(zip(cs.end_year, cs.share_big * 100)),
                              "Share of private output in industries whose software/sales rose 0.3 points or more over two years",
                              "% of private gross output", shade=(2023, 2025, "after the PSID data"),
                              hline=(C.loc[1990:2022, "share_big"].mean() * 100, "1990-2022 average"))

    def row(key, lab, series="s1", bold=False):
        return dict(label=lab, est=e(key), se=se(key), series=series, bold=bold)
    hdr = lambda t: dict(header=True, label=t)
    bl = [("fall10", "Fell 0.1+ pts"), ("fall03", "Fell 0.03-0.1"), ("ref", "Flat, within 0.03 (base)"), ("rise03", "Rose 0.03-0.1"),
          ("rise10", "Rose 0.1-0.3"), ("rise30", "Rose 0.3+ pts")]

    def dose_rows(oc):
        rows = []
        for b_, lab in bl:
            n, c = int(e(f"sw.{oc}.band.{b_}.n")), e(f"sw.{oc}.band.{b_}.chg")
            lab2 = f"{lab}: average {c:+.2f}, n={n:,}"
            rows.append(dict(label=lab2, est=0.0, se=0.0, series="s1") if b_ == "ref" else row(f"sw.{oc}.band.{b_}", lab2, bold=b_ == "rise30"))
        return rows
    B["fig_dose"] = dotwhisker([hdr("Large losses (30+ log points)")] + dose_rows("loss30") + [hdr("Large gains (30+ log points)")] + dose_rows("gain30"),
                               "Extra share of men with a large loss or gain by size of the two-year software/sales change, from 1990",
                               "percentage points of men, compared with the flat group", lw=300)
    B["fig_hours"] = dotwhisker([row("sw.hrs.eloss", "Annual earnings fall 30+"), row("sw.hrs.hloss", "Annual hours fall 30+"),
                                 row("sw.hrs.wloss", "Hourly earnings fall 30+")],
                                "Effect of a one-point software/sales rise on 30+ log point falls in earnings, hours and hourly earnings",
                                "percentage points of men, per 1-point rise")
    rr = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&D/sales")]:
        rr.append(hdr(nm))
        for st, lab in [("p5", "5th percentile"), ("p10", "10th"), ("p25", "25th"), ("p50", "Median"), ("p75", "75th"), ("p90", "90th"), ("p95", "95th")]:
            rr.append(row(f"{m}.rif.{st}", f"{lab} ({e(f'{m}.rif.{st}.q'):+.0f})", "s1" if m == "sw" else "s2"))
    B["fig_rif"] = dotwhisker(rr, "Effect of a 1-point rise on percentiles of the two-year earnings change, from 1990",
                              "log points per 1-point rise (negative = that percentile is lower)")
    B["fig_persist"] = dotwhisker(
        [hdr("All men in the window"), row("sw.per.pre_loss30", "Before the rise: loss over t-4 to t-2 (placebo)"),
         row("sw.per.loss30", "Loss over two years, t to t+2"),
         hdr("The same men followed to t+6"), row("sw.same.l2", "Large loss at two years"),
         row("sw.same.last4", "... and still 30+ down at four years"), row("sw.same.rec4", "... recovered by four years"),
         row("sw.same.last6", "... and still 30+ down at six years", bold=True), row("sw.same.rec6", "... recovered by six years"),
         row("sw.same.new6", "No loss at two years, large loss by six")],
        "Extra large losses per one-point software/sales rise: before the rise, and lasting or recovered afterwards",
        "percentage points of men, per 1-point rise", lw=330)
    wr = []
    for oc, nm in [("loss30", "Large losses"), ("gain30", "Large gains")]:
        wr.append(hdr(f"{nm}, by earnings third before the window"))
        for g_, lab in [("bottom", "Bottom third"), ("middle", "Middle third"), ("top", "Top third")]:
            wr.append(row(f"sw.who.{oc}.earn3.{g_}", lab))
    for dim, nm, gs in [("college", "Large losses, by education", [("no_college", "No college degree"), ("college", "College degree")]),
                        ("age_grp", "Large losses, by age at the start", [("25_39", "25-39"), ("40_58", "40-58")]),
                        ("level", "Large losses, by the industry's R&D/sales third", [("low", "Low (little or no R&D)"), ("mid", "Middle"), ("high", "High")])]:
        wr.append(hdr(nm))
        for g_, lab in gs:
            wr.append(row(f"sw.who.loss30.{dim}.{g_}", lab))
    B["fig_who"] = dotwhisker(wr, "Effect of a one-point rise in software/sales by group of men, from 1990",
                              "percentage points of men, per 1-point rise", lw=250)
    ir = []
    for nm, lab in [("during", "While software/sales rises (t-2 to t)"), ("next2", "The next two years (t to t+2)"), ("next4", "The next four years (t to t+4)")]:
        ir.append(hdr(lab))
        for c, cl in [("l_hrs", "Hours worked"), ("l_q", "Real output"), ("l_prod", "Output per hour"), ("l_pay", "Pay per hour")]:
            ir.append(row(f"ind.w.{c}.{nm}.rise", cl))
    B["fig_industry"] = dotwhisker(ir, f"Industry growth per one-point rise in the industry's software/sales, 1990-{int(e('ind.last_year'))}",
                                   "% a year, per 1-point rise in software/sales", lw=250)
    ev = rd("ic_event.csv")
    BINS = [("k<=-11", "11+ years before"), ("-10..-7", "7-10 years before"), (None, "4-6 years before (baseline)"),
            ("-3..-1", "During the surge"), ("0..2", "0-2 years after"), ("3..5", "3-5 years after"),
            ("6..8", "6-8 years after"), ("9..12", "9-12 years after"), ("k>=13", "13+ years after")]
    er = []
    for m, hd in [("rdgo", "R&D/sales surges"), ("sw", "Software/sales surges")]:
        e2 = ev[(ev.measure == m) & (ev.outcome == "loss30")].set_index("bin")
        er.append(hdr(hd))
        for bn, lab in BINS:
            s_ = "s1" if m == "sw" else "s2"
            er.append(dict(label=lab, est=0.0, se=0.0, series=s_, bold=True) if bn is None else
                      dict(label=f"{lab} (n={int(e2.loc[bn, 'n_bin']):,})", est=e2.loc[bn, "coef"], se=e2.loc[bn, "se"], series=s_))
        for bn, k in [("-3..-1", "dur"), ("0..2", "after"), ("3..5", "a35"), ("k>=13", "a13")]:
            V[f"ev_{m}_{k}"], V[f"ev_{m}_{k}_se"] = f(e2.loc[bn, "coef"], 1, True), f(e2.loc[bn, "se"], 1)
    B["fig_event"] = dotwhisker(er, "Large-loss share around the 20 largest four-year surges, relative to 4-6 years before",
                                "percentage points of men, difference from the baseline years", lw=250)
    R = rec.copy()
    R["name"] = [short(c, t) for c, t in zip(R.bea_code, R.bea_title)]
    Rm = R.groupby("name").agg(men_share=("men_share", "sum"), c=("sw_c_2023_25", "mean"), c0=("sw_c_2021_23", "mean"),
                               a=("sw_2023", "mean"), z=("sw_2025", "mean"), pct=("sw_c_2023_25_pct", "mean")).reset_index()
    top = Rm.sort_values("men_share", ascending=False).head(16)
    B["fig_recent"] = hbars([(f"{r.name} ({r.men_share * 100:.0f}% of men)", r.c, "s1") for r in top.itertuples()],
                            "Change in software/sales 2023-2025 in the 16 industries employing most sample men",
                            "change 2023 to 2025, points of sales", lw=330)
    V["top16_share"] = f(top.men_share.sum() * 100, 0)
    V["top16_maxrise"] = f(top.c.max(), 2)

    # ---- tables
    def table(head, rows, cls=""):
        return (f'<table{cls}><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(r) + "</tr>" for r in rows) + "</tbody></table>")
    td = lambda s: f"<td>{s}</td>"

    def main_table(m):
        rows = []
        for oc in ["g_ann", "sq", "loss30", "gain30", "drop_half", "exit", "switched"]:
            k = 3 if oc == "sq" else 2
            rows.append([td(OUTLAB[oc]), td(f(E.loc[f"{m}.{oc}.rise", "mean_y"], 3 if oc == "sq" else 1)), cc(f"{m}.{oc}.rise", k),
                         pcell(f"{m}.{oc}.rise"), cc(f"{m}.{oc}.fall", k), cc(f"{m}.{oc}.rmf", k), cc(f"{m}.{oc}.any", k),
                         cc(f"{m}.{oc}.rise_sales", k), cc(f"{m}.{oc}.pre", k)])
        return table(["Outcome (two-year window)", "Average from 1990", "Per 1-point rise", "Bootstrap p (rise)", "Per 1-point fall",
                      "Rise minus fall", "Any change (one slope)", "Rise, sales growth held fixed", "Before 1990 (any change)"], rows)
    B["tab_main_sw"], B["tab_main_rd"] = main_table("sw"), main_table("rdgo")

    rows = []
    L = lev[(lev.measure == "sw") & (lev["rank"] > 0)]
    for r in L.head(8).itertuples():
        rows.append([td(H.escape(short(r.bea_code, r.bea_title))), td(f(r.share * 100, 0)), td(f"{int(r.n_post):,}"),
                     td(f(r.sd_dx, 2)), td(f(r.band_share * 100, 0))])
    B["tab_lev"] = table(["Industry", "Share of the variation behind the estimate, %", "Windows from 1990",
                          "Typical two-year change (SD), pts of sales", "Share of the large-rise windows, %"], rows)
    comp = rd("ai_bandcomp.csv")
    cb = comp[(comp.measure == "sw") & (comp.kind == "industry")].copy()
    cb["name"] = [short(c, t) for c, t in zip(cb.bea_code, cb.label)]
    cb = cb.groupby("name", sort=False)["share"].sum().sort_values(ascending=False)
    V["band_top_list"] = ", ".join(f"{n.lower()} ({s * 100:.0f}%)" for n, s in cb.head(6).items())
    cy = comp[(comp.measure == "sw") & (comp.kind == "year")].assign(y=lambda d: d.label.astype(int)).set_index("y")["share"]
    V["band_9800"] = f(cy.loc[1998:2000].sum() * 100, 0)
    V["band_1620"] = f(cy.loc[2016:2020].sum() * 100, 0)

    rows = [[td(f"{c / 100:.2f}+ points"), td(V[f"sw_cut_{c}_n"]), td(V[f"sw_cut_{c}_mean"]), cc(f"cut.flat.{c}"), cc(f"sw.cut.{c}")]
            for c in (20, 25, 30, 40, 50)]
    B["tab_cut"] = table(["A large rise defined as", "Windows from 1990", "Average rise, pts of sales",
                          "Extra large losses against the flat group (baseline A)", "Against all other windows (baseline B)"], rows)

    rows = []
    for c, cl, unit in [("l_hrs", "Hours worked", "% a year"), ("l_q", "Real output", "% a year"), ("l_prod", "Output per hour", "% a year"),
                        ("l_pay", "Pay per hour (relative to all industries)", "% a year"),
                        ("labshare", "Labour share of value added", "points over the span"),
                        ("colshare", "College graduates' share of pay", "points over the span")]:
        rows.append([td(cl), td(unit)] + [cc(f"ind.w.{c}.{nm}.rise") for nm in ["during", "next2", "next4"]]
                    + [cc(f"ind.u.{c}.next2.rise"), cc(f"ind.w.{c}.next2.big"), cc(f"ind.w.{c}.next4.big")])
    B["tab_industry"] = table(["Industry outcome", "Unit", "While software/sales rises (t-2 to t)", "Next two years (t to t+2)",
                               "Next four years (t to t+4)", "Next two years, industries weighted equally",
                               "Next two years, after a rise of 0.3+ points", "Next four years, after a rise of 0.3+ points"], rows)

    rows = []
    for m, nm in [("rdgo", "R&amp;D/sales"), ("sw", "Software/sales")]:
        for th, tl in [("low", "low"), ("mid", "middle"), ("high", "high")]:
            g_ = lambda oc: V[f"lvl_{m}_{oc}_{th}"]
            rows.append([td(f"{nm}: {tl} third"), td(g_("g_ann")), td(g_("loss30")), td(g_("gain30")), td(g_("drop_half")), td(g_("tr")), td(g_("pm"))])
        rows.append([td(f"<b>{nm}: high minus low</b>")] + [cc(f"lvl.{m}.{oc}.gap") for oc in ["g_ann", "loss30", "gain30", "drop_half", "tr", "pm"]])
    B["tab_level"] = table(["Third of the industry's level", "Growth, % a year", "Large loss, %", "Large gain, %", "Halving incl. exits, %",
                            "Transitory variance", "Permanent variance (annual)"], rows)

    rows = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&amp;D/sales")]:
        for era, el in [("two", "two-year steps, 1990-2022"), ("one", "one-year steps, 1968-1996")]:
            for c, cl in [("tr", "Transitory variance"), ("pm", "Permanent variance (annual)")]:
                rows.append([td(f"{nm}, {el}"), td(cl), td(f(E.loc[f"{m}.pt.{era}.{c}", "mean_y"], 3)), cc(f"{m}.pt.{era}.{c}", 4)])
    B["tab_pt"] = table(["Measure and steps", "Component", "Average level", "Per 1-point rise"], rows)

    rows = []
    for m, nm in [("sw", "Software/sales"), ("rdgo", "R&amp;D/sales")]:
        for oc in ["loss30", "gain30", "g_ann", "drop_half"]:
            rows.append([td(f"{nm}: {OUTLAB[oc].lower()}")] + [cc(f"{m}.tim.{oc}.{k}") for k in ["L2", "L0", "D", "F"]])
    B["tab_timing"] = table(["Measure and outcome", "Rise t-4 to t-2 (earlier)", "Rise t-2 to t (the exposure)",
                             "Rise t to t+2 (during the window)", "Rise t+2 to t+4 (after: placebo)"], rows)

    def who_table():
        rows = []
        labs = {"bottom": "Bottom earnings third", "middle": "Middle earnings third", "top": "Top earnings third",
                "no_college": "No college degree", "college": "College degree", "25_39": "Aged 25-39", "40_58": "Aged 40-58",
                "stayer": "Same industry at the end", "switcher": "Changed industry (part of the outcome)",
                "low": "Industry R&amp;D third: low", "mid": "Industry R&amp;D third: middle", "high": "Industry R&amp;D third: high"}
        for dim, gs, extra in [("earn3", ["bottom", "middle", "top"], ""), ("earn_grp", ["bottom", "middle", "top"], " (one year of earnings)"),
                               ("college", ["no_college", "college"], ""), ("age_grp", ["25_39", "40_58"], ""),
                               ("switch", ["stayer", "switcher"], ""), ("level", ["low", "mid", "high"], "")]:
            for gv in gs:
                k0 = f"sw.who.loss30.{dim}.{gv}"
                cells = [cc(f"sw.who.{oc}.{dim}.{gv}") if f"sw.who.{oc}.{dim}.{gv}" in E.index else "<td>&ndash;</td>"
                         for oc in ["loss30", "gain30", "g_ann", "drop_half", "exit"]]
                rows.append([td(labs[gv] + extra), td(V[k0.replace(".", "_") + "_n"]), td(V[k0.replace(".", "_") + "_mean"])] + cells)
        return table(["Group", "Windows from 1990", "Large-loss share, %", "Large loss", "Large gain", "Growth, % a year",
                      "Halving incl. exits", "Exit"], rows)
    B["tab_who"] = who_table()

    CH = [("sw.loss30.rise", "Main estimate", "Rise over t-2 to t; industry, year, age and education dummies, plus occupation, state and industry union coverage at t-2"),
          ("sw.loss30.rise.notop3", "Without the three most influential industries", V["top3names_sw"].capitalize()),
          ("chk.sectoryear", "Sector-by-year dummies added", "Ten sectors; absorbs a bust that hits all of finance or all of information"),
          ("chk.nodot", "Without windows starting 1998-2002", "The dot-com boom and bust"),
          ("chk.nocrisis", "Without windows starting 2006 and 2008", "The financial crisis"),
          ("chk.noboth", "Without both periods", ""),
          ("chk.nofin", "Without finance and insurance", ""),
          ("chk.nofininfo", "Without finance and information", ""),
          ("chk.noeduadmin", "Without education and administrative support", "The largest contributors to the large-rise windows"),
          ("chk.h1", "Windows starting 1990-2005 only", "First half of the period"),
          ("chk.h2", "Windows starting 2006-2022 only", "Second half of the period"),
          ("chk.split1985", "Slope from 1985", "Other start years for the software era"),
          ("chk.split1995", "Slope from 1995", ""), ("chk.split2000", "Slope from 2000", ""),
          ("sw.loss30.rise_sales", "Industry sales growth held fixed", "Log gross output growth over the same two years"),
          ("chk.num", "Part of the change due to software spending", "Per point; sales held at their end level"),
          ("chk.den", "Part of the change due to sales moving", "Per point; spending held at its start level"),
          ("chk.pfe.loss30", "Fixed effect for each man", "Compares the same man across windows"),
          ("chk.hist", "His earnings history held fixed", "Relative earnings at t-2, its square, growth t-2 to t"),
          ("chk.weighted", "PSID sample weights", "Windows with a positive weight"),
          ("chk.four", "Four-year change, t-2 to t+2", "The measure used in the first version of this analysis; overlaps the window"),
          ("chk.pre4", "Four-year change before the window, t-4 to t", "A longer rise that still ends before the window"),
          ("chk.pre6", "Six-year change before the window, t-6 to t", ""),
          ("chk.lag4", "Four-year change, t-6 to t-2", "A long lag"),
          ("ctl.base.rise", "Without the worker controls", "No occupation, union coverage or state dummies (age, education, industry and year only)"),
          ("ctl.occ.rise", "Occupation only", "Occupation code at t-2 (within coding vintage), no union coverage or state"),
          ("ctl.union.rise", "Union coverage only", "Share of the origin industry covered by a union contract at t-2"),
          ("ctl.state.rise", "State only", "State of residence at t-2"),
          ("gp.sctl.loss30.rise", "State unemployment held fixed", "State rate at t and its change over t-2 to t (BLS); windows from 1978, where the same sample without it gives {:s}")]
    CH = [(k, lab, note.format(f(e("gp.sbase.loss30.rise"), 2, True)) if "{:s}" in note else note) for k, lab, note in CH]
    CNT = {"sw.loss30.rise": "cnt.post", "chk.h1": "cnt.h1", "chk.h2": "cnt.h2", "chk.split1985": "cnt.split1985",
           "chk.split1995": "cnt.split1995", "chk.split2000": "cnt.split2000", "chk.nodot": "cnt.nodot",
           "chk.nocrisis": "cnt.nocrisis", "chk.noboth": "cnt.noboth", "chk.sectoryear": "cnt.post",
           "sw.loss30.rise_sales": "cnt.post", "chk.num": None, "chk.den": None, "ctl.occ.rise": "cnt.post",
           "ctl.union.rise": "cnt.post", "ctl.state.rise": "cnt.post", "ctl.base.rise": "cnt.post", "gp.sctl.loss30.rise": None}
    nslope = lambda k: (f"{int(e(CNT[k])):,}" if CNT.get(k) else "&ndash;")
    rows = [[td(lab), cc(k), pcell(k), td(V[k.replace(".", "_") + "_n"] if k.replace(".", "_") + "_n" in V else "&ndash;"),
             td(nslope(k)), td(note)] for k, lab, note in CH]
    B["tab_checks"] = table(["Check", "Extra large losses per 1-point rise", "Bootstrap p", "Windows in the regression",
                             "Windows the slope is estimated on", "What it does"], rows, ' class="ev2"')
    V["chk_lo"] = f(min(e(k) for k, _, _ in CH[1:15]), 1)
    V["chk_hi"] = f(max(e(k) for k, _, _ in CH[1:15]), 1)

    rows = []
    for k, lab in [("sw.women.loss30", "Women: all"), ("sw.women.fulltime", "Women working 1,500+ hours at the start"),
                   ("sw.women.clerical", "Women in office and administrative support jobs"), ("sw.women.nonclerical", "Women in other jobs"),
                   ("sw.loss30.rise", "Men: all"), ("sw.men.clerical", "Men in office and administrative support jobs"),
                   ("sw.men.nonclerical", "Men in other jobs")]:
        rows.append([td(lab), td(V[k.replace(".", "_") + "_n"]), cc(k)])
    B["tab_women"] = table(["Group", "Windows", "Extra large losses per 1-point rise"], rows)

    rows = []
    for m, nm in [("rdgo", "R&amp;D/sales"), ("rd", "R&amp;D share of capital"), ("ict", "ICT share of capital")]:
        rows.append([td(nm)] + [cc(f"{m}.{oc}.rise", 3 if oc == "sq" else 2) for oc in ["g_ann", "sq", "loss30", "gain30"]])
    B["tab_alt"] = table(["Measure (two-year rise before the window)", "Growth, % a year", "Volatility (squared change)", "Large loss", "Large gain"], rows)

    topr = Rm.sort_values("c", ascending=False).head(10)
    rows = [[td(H.escape(r.name)), td(f(r.men_share * 100, 1) if r.men_share >= 0.0005 else "&lt;0.1"), td(f(r.a, 2)), td(f(r.z, 2)),
             td(f(r.c, 2, True)), td(f(r.pct, 0)), td(f(r.c0, 2, True))] for r in topr.itertuples()]
    B["tab_recent"] = table(["Industry (10 largest rises, 2023-2025)", "Share of sample men, %", "Software/sales 2023, %", "2025, %",
                             "Change 2023-25, pts", "Percentile among 1990-2022 two-year changes", "Change 2021-23, pts"], rows)
    # ---- BTOS: AI use by sector against software/sales (btos_check.py)
    bt, bc = rd("ai_btos.csv"), rd("ai_btos_corr.csv")
    for r in bc[bc.ai != "meta"].itertuples():
        k = f"btos_r_{r.ai}_{r.sw}_{'all' if r.sample == 'all' else 'noinf'}"
        V[k], V[k + "_rank"] = f(r.pearson, 2), f(r.spearman, 2)
    V["btos_n"] = str(len(bt))
    for col in ["ai_old_2023", "ai_old_2025", "ai_new"]:
        V[f"btos_{col}_inf"] = f(bt.set_index("sector").loc[51, col], 0)
        V[f"btos_{col}_med"] = f(bt[col].median(), 0)
    bt = bt.sort_values("ai_new", ascending=False)
    rows = [[td(H.escape(r.name)), td(f(r.ai_old_2023, 1)), td(f(r.ai_old_2025, 1)), td(f(r.ai_new, 1)), td(f(r.sw_2025, 2)),
             td(f(r.sw_chg_23_25, 2, True)), td(f(r.sw_chg_21_25, 2, True))] for r in bt.itertuples()]
    B["tab_btos"] = table(["Sector", "AI use, old, 2023, %", "Old, 2025, %", "New, 2025-26, %", "Software/ sales 2025, %", "Change 2023-25", "Change 2021-25"], rows)
    rr = []
    for ai, lab in [("ai_old_2025", "AI use, old wording, 2025"), ("ai_old_change", "Rise in AI use, 2023 to 2025 (old wording)"), ("ai_new", "AI use, new wording")]:
        rr.append([td(lab)] + [td(f"{V[f'btos_r_{ai}_{sw}_all']} <span class='small'>({V[f'btos_r_{ai}_{sw}_noinf']})</span>")
                                for sw in ["sw_2025", "sw_chg_23_25", "sw_chg_21_25"]])
    B["tab_btos_r"] = table(["Correlation across sectors with", "Software/sales level, 2025", "Change 2023-25", "Change 2021-25"], rr)

    rows = []
    for per, lab in [("2019_21", "2019-2021"), ("2021_23", "2021-2023"), ("2023_25", "2023-2025")]:
        g_ = lambda k: V[f"sc_{per}_{k}"]
        cen = e(f"sc.{per}.band") * e("jump.low.mult")
        V[f"d_sc_{per}_low"] = f(cen, 2)
        rows.append([f'<td style="white-space:nowrap">{lab}</td>', td(g_("share_big")), td(f"{f(cen, 2)}"),
                     td(f"{g_('band_abs')} <span class='small'>({g_('band_se')})</span>"),
                     td(g_("mean_rise")), td(f"{g_('slope_abs')} <span class='small'>({g_('slope_se')})</span>")])
    B["tab_scen"] = table(["Two years", "Men in industries with a rise of 0.3+ points, %",
                           "Low case (pooled surveys): implied extra large losses, pp of all men",
                           "PSID, large-rise method, pp of all men",
                           "Average rise (falls = 0), pts", "PSID, straight-line method, pp of all men"], rows)

    review_blocks(E, V, B, e, se, cc, pcell, table, td, row, hdr)
    import build_ai_review2
    build_ai_review2.blocks(E, V, B, e, se, cc, pcell, table, td, f)
    html = open(TEMPLATE).read()
    html = re.sub(r"\{block:(\w+)\}", lambda m: B[m.group(1)], html)
    missing = sorted(set(re.findall(r"\{v:(\w+)\}", html)) - set(V))
    if missing:
        raise SystemExit(f"unknown value keys: {missing}")
    html = re.sub(r"\{v:(\w+)\}", lambda m: V[m.group(1)], html)
    html = number(html)
    validate(html, E)
    with open(PAGE, "w") as fh:
        fh.write(html)
    print(f"wrote {PAGE} ({len(html) / 1e3:.0f} KB)")


# Which estimate blocks read which (review 2026-12-09: catch stale downstream outputs). A block listed on the left must
# have been written after every block on the right; output/ai_blocks.json records when each block was written.
DEPS = {"dollars": ["recov", "sizeq", "dose", "mix"],
        "jump": ["hh", "dose", "recon_psid", "cps", "sipp", "mix"],
        "scenario": ["main", "dose"],
        "gauss": ["hh", "dose", "recov"],
        "cgmeq": ["hh", "dose"],
        "dist": ["cgmeq", "jump"]}


def validate(html, E):
    """Refuse to write a page with unresolved tokens or missing numbers, a derived block older than its inputs, or
    derived numbers that do not match their sources."""
    import json
    left = re.findall(r"\{(?:v|sec|tab|fig|block):\w+\}", html)
    if left:
        raise SystemExit(f"unresolved tokens: {sorted(set(left))[:10]}")
    body = re.sub(r"<script.*?</script>", "", html, flags=re.S)
    if re.search(r">[^<]*\bnan\b[^<]*<", body):
        raise SystemExit("a number rendered as nan")
    f = os.path.join(OUT, "ai_blocks.json")
    if os.path.exists(f):
        B = json.load(open(f))
        for blk, ups in DEPS.items():
            for u in ups:
                if blk in B and u in B and B[blk]["at"] < B[u]["at"]:
                    raise SystemExit(f"stale output: {blk} ({B[blk]['at']}) is older than its input {u} ({B[u]['at']}); rerun it")
    e = lambda k: float(E.loc[k, "coef"])
    close = lambda a, b, tol=0.011: abs(a - b) <= tol * max(1.0, abs(b))
    checks = [("jump.p_big", e("sw.loss30.band.rise30")), ("jump.p_alt", e("sw.cut.30")), ("jump.p_mm", e("mx.own.pi")),
              ("jump.hpath.0", -e("hh.band.path.2")), ("jump.hpath.1", -e("hh.band.path.4")), ("jump.hpath.2", -e("hh.band.path.6")),
              ("usd.p", e("sw.loss30.band.rise30"))]
    for k, v in checks:
        if not close(e(k), v):
            raise SystemExit(f"stale derived number {k}: {e(k)} vs source {v}")
    J = json.load(open(os.path.join(os.path.dirname(TR), "dataset", "tech_jump_scenario.json")))
    if not close(J["extra_jump_probability_per_large_rise"] * 100, e("sw.loss30.band.rise30"), 0.01):
        raise SystemExit("dataset/tech_jump_scenario.json is older than the estimates; rerun ai_jump.py")


if __name__ == "__main__":
    main()
