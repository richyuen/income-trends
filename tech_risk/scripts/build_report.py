"""Build the tech intensity and earnings risk report (one self-contained HTML page, charts drawn in the browser
from data embedded in the page) from the aggregate tables in tech_risk/output/.

Usage: python3 -I tech_risk/scripts/build_report.py   -> tech_risk/tech_risk_report.html
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.dirname(HERE)
OUT = os.path.join(TR, "output")
PAGE = os.path.join(TR, "tech_risk_report.html")
TEMPLATE = os.path.join(HERE, "report_template.html")


def rd(x, k=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), k)


def records(df, cols, k=4):
    return [{c: (rd(r[c], k) if isinstance(r[c], (float, np.floating)) else (int(r[c]) if isinstance(r[c], (np.integer,)) else r[c]))
             for c in cols} for _, r in df.iterrows()]


def number(html):
    """Number sections, figures and tables in page order, resolve {sec:id} / {fig:id} / {tab:id} references and
    build the table of contents (<!--TOC-->) from the part labels and section headings."""
    import re
    secs, figs, tabs, toc = {}, {}, {}, []

    out, pos = [], 0
    for m in re.finditer(r'<p class="part">(.*?)</p>|<section class="band" id="([\w-]+)" data-toc="([^"]*)"(.*?)<h2>', html, re.S):
        out.append(html[pos:m.start()])
        if m.group(1) is not None:
            toc.append(("p", None, None, m.group(1)))
            out.append(m.group(0))
        else:
            n = len(secs) + 1
            secs[m.group(2)] = n
            toc.append(("s", m.group(2), n, m.group(3)))
            out.append(f'<section class="band" id="{m.group(2)}"{m.group(4)}<h2><span class="num">{n}</span> ')
        pos = m.end()
    html = "".join(out) + html[pos:]

    def fig(m):
        figs[m.group(1)] = len(figs) + 1
        return f'<div class="ft" id="fig-{m.group(1)}"><span class="num">Figure {figs[m.group(1)]}.</span> '
    html = re.sub(r'<div class="ft" data-f="([\w-]+)">', fig, html)

    def tab(m):
        tabs[m.group(1)] = len(tabs) + 1
        return f'<div class="tt" id="tab-{m.group(1)}"><span class="num">Table {tabs[m.group(1)]}.</span> '
    html = re.sub(r'<div class="tt" data-t="([\w-]+)">', tab, html)
    items, open_ = [], False
    for kind, i, n, title in toc:
        if kind == "p":
            items.append(("</ol>" if open_ else "") + f'<p class="tocpart">{title}</p><ol>')
            open_ = True
        else:
            items.append(f'<li value="{n}"><a href="#{i}">{title}</a></li>')
    html = html.replace("<!--TOC-->", "".join(items) + ("</ol>" if open_ else ""))
    html = re.sub(r"\{sec:([\w-]+)\}", lambda m: f'<a href="#{m.group(1)}">Section {secs[m.group(1)]}</a>', html)
    html = re.sub(r"\{fig:([\w-]+)\}", lambda m: f'<a href="#fig-{m.group(1)}">Figure {figs[m.group(1)]}</a>', html)
    html = re.sub(r"\{tab:([\w-]+)\}", lambda m: f'<a href="#tab-{m.group(1)}">Table {tabs[m.group(1)]}</a>', html)
    return html


def direct(m, bn):
    """Household income variances by third estimated directly (level_hh.csv), their ratios to the private-third
    mean with bootstrap SEs, and the welfare costs under those ratios (welfare_household.csv)."""
    keys = ["hh_direct_perm", "hh_direct_trans", "hh_direct_perm_ratio", "hh_direct_perm_ratio_se",
            "hh_direct_trans_ratio", "hh_direct_trans_ratio_se", "ind_same_perm", "ind_same_trans",
            "hh_direct_cost_trans_g2", "hh_direct_cost_trans_g5", "hh_direct_pay_high_g2", "hh_direct_pay_high_g5"]
    out = dict.fromkeys(keys)
    p = os.path.join(OUT, "level_hh.csv")
    if not os.path.exists(p) or bn == "gov":
        return out
    L = pd.read_csv(p)
    L = L[(L["sample"] == "all") & (L["measure"] == m)].set_index("key")
    if not len(L):
        return out
    g = lambda k, c="coef": float(L.loc[k, c])
    out.update(hh_direct_perm=g(f"household.perm.{bn}"), hh_direct_trans=g(f"household.trans.{bn}"),
               hh_direct_perm_ratio=g(f"household.perm.{bn}.ratio_to_mean"),
               hh_direct_perm_ratio_se=g(f"household.perm.{bn}.ratio_to_mean", "se"),
               hh_direct_trans_ratio=g(f"household.trans.{bn}.ratio_to_mean"),
               hh_direct_trans_ratio_se=g(f"household.trans.{bn}.ratio_to_mean", "se"),
               ind_same_perm=g(f"individual.perm.{bn}"), ind_same_trans=g(f"individual.trans.{bn}"))
    wh = pd.read_csv(os.path.join(OUT, "welfare_household.csv"))
    w = wh[(wh["estimator"] == "household two-year moments") & (wh["measure"] == m) & (wh["bin"] == bn)]
    if len(w):
        for gm in (2, 5):
            r = w[w["gamma"] == gm].iloc[0]
            out[f"hh_direct_cost_trans_g{gm}"] = float(r["cost_trans_only"])
            out[f"hh_direct_pay_high_g{gm}"] = float(r["pay_for_high"])
    return out


# ------------------------------------------------------------------ tables and numbers from the 2026-12-10 review
ML = {"swgo": "Software/sales", "rdgo": "R&amp;D/sales"}


def _f(v, dg=1):
    """Fixed-point format without a negative zero."""
    out = f"{v:.{dg}f}"
    return out[1:] if out.startswith("-") and float(out) == 0 else out


def _c(coef, se, dg=1, p=None):
    t = coef / se if se and np.isfinite(se) and se > 0 else 0
    v = _f(coef, dg)
    v = f"<b>{v}</b>" if abs(t) >= 2 else v
    extra = f"<br><span class=\"small\">p {p:.3f}</span>" if p is not None and np.isfinite(p) else ""
    return f"{v}<br><span class=\"small\">({se:.{dg}f})</span>{extra}"


def review_parts():
    """HTML tables (placeholders <!--T:name-->) and prose numbers ({lv:name}) from the level_*.csv and welfare
    outputs. Every {lv:...} token in the template must resolve, or the build stops."""
    rd_ = lambda f: pd.read_csv(os.path.join(OUT, f))
    T, V = {}, {}
    # --- worker controls
    C = rd_("level_ctl.csv")
    SL = [("A_full", "A, all windows"), ("A", "A, common sample"), ("A1", "A1: + occupation"), ("A2", "A2: + state"),
          ("A3", "A3: + industry union coverage"), ("A4", "A4: + all three"), ("A_emp", "A, employees only"),
          ("A1_emp", "A1, employees only"), ("A5", "A5: A4, employees only"),
          ("A5_any", "A5, self-employed at t-2 or t dropped"), ("B", "B: A + 16 industry groups"),
          ("B4", "B4: A4 + 16 industry groups"), ("J4", "J4: A4, both ranks together")]
    h = "<thead><tr><th>Specification</th>" + "".join(f"<th>{ML[m]}, {o}</th>" for o in ("large loss", "large gain") for m in ML) + \
        "</tr></thead><tbody>"
    for sp, lab in SL:
        row = f"<tr><td>{lab}</td>"
        for oc in ("loss30", "gain30"):
            for m in ML:
                r = C[(C["spec"] == sp) & (C["outcome"] == oc) & (C["measure"] == m)].iloc[0]
                row += f"<td>{_c(r['coef'], r['se'], 1, r['p_wild'])}</td>"
        h += row + "</tr>"
    T["ctl"] = h + "</tbody>"
    h = "<thead><tr><th>Specification</th>" + "".join(f"<th>{ML[m]}, {o}</th>" for o in ("squared growth", "halve") for m in ML) + "</tr></thead><tbody>"
    for sp, lab in SL:
        row = f"<tr><td>{lab}</td>"
        for oc, dg in (("sq", 3), ("drop_half", 1)):
            for m in ML:
                r = C[(C["spec"] == sp) & (C["outcome"] == oc) & (C["measure"] == m)].iloc[0]
                row += f"<td>{_c(r['coef'], r['se'], dg)}</td>"
        h += row + "</tr>"
    T["ctl2"] = h + "</tbody>"
    for _, r in C.iterrows():
        k = f"ctl.{r['outcome']}.{r['measure']}.{r['spec']}"
        V[k] = _f(r["coef"], 1) if r["outcome"] != "sq" else _f(r["coef"], 3)
        V[k + ".t"] = _f(r["coef"] / r["se"], 1)
        if np.isfinite(r["p_wild"]):
            V[k + ".p"] = f"{r['p_wild']:.3f}"
    V["ctl.se_share"] = f"{C[C['spec'] == 'A']['se_share'].iloc[0]:.0f}"
    V["ctl.n_common"] = f"{int(C[C['spec'] == 'A']['n'].iloc[0]):,}"
    V["ctl.n_emp"] = f"{int(C[(C['spec'] == 'A5') & (C['outcome'] == 'loss30')]['n'].iloc[0]):,}"
    V["ctl.n_full"] = f"{int(C[(C['spec'] == 'A_full') & (C['outcome'] == 'loss30')]['n'].iloc[0]):,}"
    V["ctl.n_any"] = f"{int(C[(C['spec'] == 'A5_any') & (C['outcome'] == 'loss30')]['n'].iloc[0]):,}"
    # --- household variances
    Hh = rd_("level_hh.csv")
    hv = lambda smp, m, k, c="coef": float(Hh[(Hh["sample"] == smp) & (Hh["measure"] == m) & (Hh["key"] == k)][c].iloc[0])
    h = "<thead><tr><th>Third</th><th>Permanent, own earnings</th><th>Permanent, household</th><th>Transitory, own earnings</th>" \
        "<th>Transitory, household</th><th>Household / own, transitory</th><th>Household ratio to private mean, permanent</th>" \
        "<th>Household ratio to private mean, transitory</th></tr></thead><tbody>"
    for m in ML:
        h += f"<tr><td colspan=\"8\" style=\"font-weight:600;padding-top:12px\">{ML[m]}</td></tr>"
        for bn, lab in (("low", "Low"), ("mid", "Middle"), ("high", "High")):
            g = lambda k: hv("all", m, k)
            gs = lambda k: hv("all", m, k, "se")
            h += (f"<tr><td>{lab}</td><td>{g(f'individual.perm.{bn}'):.4f}<br><span class=\"small\">({gs(f'individual.perm.{bn}'):.4f})</span></td>"
                  f"<td>{g(f'household.perm.{bn}'):.4f}<br><span class=\"small\">({gs(f'household.perm.{bn}'):.4f})</span></td>"
                  f"<td>{g(f'individual.trans.{bn}'):.3f}<br><span class=\"small\">({gs(f'individual.trans.{bn}'):.3f})</span></td>"
                  f"<td>{g(f'household.trans.{bn}'):.3f}<br><span class=\"small\">({gs(f'household.trans.{bn}'):.3f})</span></td>"
                  f"<td>{g(f'hh_over_ind.trans.{bn}'):.2f}</td>"
                  f"<td>{g(f'household.perm.{bn}.ratio_to_mean'):.2f}<br><span class=\"small\">({gs(f'household.perm.{bn}.ratio_to_mean'):.2f})</span></td>"
                  f"<td>{g(f'household.trans.{bn}.ratio_to_mean'):.2f}<br><span class=\"small\">({gs(f'household.trans.{bn}.ratio_to_mean'):.2f})</span></td></tr>")
        for inc, lab in (("individual", "own earnings"), ("household", "household income")):
            for comp in ("perm", "trans"):
                k = f"{inc}.{comp}.high_over_low"
                V[f"hh.{m}.{inc}.{comp}.hl"] = f"{hv('all', m, k):.2f}"
                V[f"hh.{m}.{inc}.{comp}.hl_ci"] = f"{hv('all', m, k, 'lo'):.2f} to {hv('all', m, k, 'hi'):.2f}"
                V[f"hh.{m}.{inc}.{comp}.hl_emp"] = f"{hv('employees', m, k):.2f}"
                V[f"hh.{m}.{inc}.{comp}.hl_emp_ci"] = f"{hv('employees', m, k, 'lo'):.2f} to {hv('employees', m, k, 'hi'):.2f}"
        h += (f"<tr><td>High / low</td><td>{hv('all', m, 'individual.perm.high_over_low'):.2f}</td>"
              f"<td>{hv('all', m, 'household.perm.high_over_low'):.2f}</td><td>{hv('all', m, 'individual.trans.high_over_low'):.2f}</td>"
              f"<td>{hv('all', m, 'household.trans.high_over_low'):.2f}</td><td></td><td></td><td></td></tr>")
        for bn in ("low", "mid", "high"):
            V[f"hh.{m}.trans.{bn}"] = f"{hv('all', m, f'household.trans.{bn}'):.3f}"
            V[f"hh.{m}.perm.{bn}"] = f"{hv('all', m, f'household.perm.{bn}'):.4f}"
            V[f"hh.{m}.hhind.{bn}"] = f"{hv('all', m, f'hh_over_ind.trans.{bn}'):.2f}"
    V["hh.n"] = f"{int(Hh['n'].iloc[0]):,}"
    V["hh.persons"] = f"{int(Hh['n_persons'].iloc[0]):,}"
    T["hh"] = h + "</tbody>"
    # --- welfare: solver check and old vs new
    G = rd_("welfare_grid.csv")
    O = rd_("welfare_old_solver.csv")
    cells = [("individual", "rdgo", "low"), ("individual", "rdgo", "high"), ("household-scaled", "rdgo", "low"),
             ("household-scaled", "rdgo", "high"), ("household-scaled", "swgo", "low"), ("household-scaled", "swgo", "high")]
    lab = lambda c: f"{'Individual' if c[0] == 'individual' else 'Household'}, {ML[c[1]]} {c[2]}"
    h = "<thead><tr><th>Numerical setting</th>" + "".join(f"<th>{lab(c)}</th>" for c in cells) + "</tr></thead><tbody>"
    row = "<tr><td>Published before (raw-value solver)</td>"
    for c in cells:
        o = O[(O["level"] == c[0]) & (O["measure"] == c[1]) & (O["bin"] == c[2]) & (O["gamma"] == 5)]
        row += f"<td>{o['cost_total'].iloc[0] * 100:.1f}</td>"
    h += row + "</tr>"
    for gname in G["grid"].drop_duplicates():
        row = f"<tr><td>{gname}</td>"
        for c in cells:
            x = G[(G["grid"] == gname) & (G["level"] == c[0]) & (G["measure"] == c[1]) & (G["bin"] == c[2]) & (G["gamma"] == 5)]
            r = x.iloc[0]
            v = f"{r['cost_total'] * 100:.1f}"
            if gname.startswith("simulation"):
                v += f"<br><span class=\"small\">({r['cost_lo'] * 100:.1f} to {r['cost_hi'] * 100:.1f})</span>"
            row += f"<td>{v}</td>"
        h += row + "</tr>"
    T["wgrid"] = h + "</tbody>"
    g5 = G[(G["gamma"] == 5) & ~G["grid"].str.startswith("simulation")]
    spread = g5.groupby(["level", "measure", "bin"])["cost_total"].agg(lambda v: v.max() - v.min()).max() * 100
    V["wg.spread"] = f"{spread:.2f}"
    for c in cells:
        o = O[(O["level"] == c[0]) & (O["measure"] == c[1]) & (O["bin"] == c[2]) & (O["gamma"] == 5)]
        key = f"wg.{'ind' if c[0] == 'individual' else 'hh'}.{c[1]}.{c[2]}"
        V[key + ".old"] = f"{o['cost_total'].iloc[0] * 100:.1f}"
        x = G[(G["grid"] == "default") & (G["level"] == c[0]) & (G["measure"] == c[1]) & (G["bin"] == c[2]) & (G["gamma"] == 5)]
        V[key] = f"{x['cost_total'].iloc[0] * 100:.1f}"
    # --- shocks
    S = rd_("level_shk.csv")
    sv = lambda e, cl, smp, m, k, c="coef": float(S[(S["estimator"] == e) & (S["classify"] == cl) & (S["sample"] == smp)
                                                   & (S["measure"] == m) & (S["key"] == k)][c].iloc[0])
    od = rd_("odd_shocks2.csv")
    h = "<thead><tr><th>Estimator, grouping, sample</th><th>Permanent, low</th><th>Permanent, high</th><th>Permanent, high minus low [95%]</th>" \
        "<th>Transitory, low</th><th>Transitory, high</th><th>Transitory, high / low [95%]</th></tr></thead><tbody>"
    rows = [("two-year moments", "origin", "all", "Two-year moments, origin third (report default)"),
            ("two-year moments", "modal", "all", "Two-year moments, modal third (Carroll-Samwick grouping)"),
            ("two-year moments", "origin", "se_known", "Two-year moments, origin third, self-employment known"),
            ("two-year moments", "origin", "employees", "Two-year moments, origin third, employees only"),
            ("Carroll-Samwick", "modal", "all", "Carroll-Samwick, modal third, industry-cluster intervals")]
    for m in ML:
        h += f"<tr><td colspan=\"7\" style=\"font-weight:600;padding-top:12px\">{ML[m]}</td></tr>"
        for e, cl, smp, lab_ in rows:
            g = lambda k, c="coef": sv(e, cl, smp, m, k, c)
            h += (f"<tr><td>{lab_}</td><td>{g('perm.low'):.4f}</td><td>{g('perm.high'):.4f}</td>"
                  f"<td>{g('perm.high_minus_low'):+.4f}<br><span class=\"small\">[{g('perm.high_minus_low', 'lo'):+.4f}, {g('perm.high_minus_low', 'hi'):+.4f}]</span></td>"
                  f"<td>{g('trans.low'):.3f}</td><td>{g('trans.high'):.3f}</td>"
                  f"<td>{g('trans.high_over_low'):.2f}<br><span class=\"small\">[{g('trans.high_over_low', 'lo'):.2f}, {g('trans.high_over_low', 'hi'):.2f}]</span></td></tr>")
            tag = {"origin|all": "o", "modal|all": "mo", "origin|employees": "emp", "origin|se_known": "sek"}.get(f"{cl}|{smp}", "")
            if e == "Carroll-Samwick":
                tag = "cs"
            for k in ("perm.high_minus_low", "trans.high_over_low", "perm.low", "perm.high", "trans.low", "trans.high"):
                V[f"shk.{m}.{tag}.{k}"] = f"{g(k):.4f}" if k.startswith("perm") else f"{g(k):.3f}" if "over" not in k else f"{g(k):.2f}"
                V[f"shk.{m}.{tag}.{k}.ci"] = f"{g(k, 'lo'):+.4f} to {g(k, 'hi'):+.4f}" if k.startswith("perm") else f"{g(k, 'lo'):.2f} to {g(k, 'hi'):.2f}"
        for st, lab_ in (("2000-2022 even windows", "Even-year windows, 2000-2022 (main earnings question)"),
                         ("2000-2022 odd windows", "Odd-year windows, 2000-2022 (two-years-back question)")):
            q = od[(od["set"] == st) & (od["measure"] == m)].set_index("bin")
            h += (f"<tr><td>{lab_}</td><td>{q.loc['low', 's2_perm']:.4f}</td><td>{q.loc['high', 's2_perm']:.4f}</td>"
                  f"<td>{q.loc['high', 's2_perm'] - q.loc['low', 's2_perm']:+.4f}</td><td>{q.loc['low', 's2_trans']:.3f}</td>"
                  f"<td>{q.loc['high', 's2_trans']:.3f}</td><td>{q.loc['high', 's2_trans'] / q.loc['low', 's2_trans']:.2f}</td></tr>")
            V[f"odd.{m}.{st.split()[1]}.hl"] = f"{q.loc['high', 's2_trans'] / q.loc['low', 's2_trans']:.2f}"
            V[f"odd.{m}.{st.split()[1]}.low"] = f"{q.loc['low', 's2_trans']:.3f}"
            V[f"odd.{m}.{st.split()[1]}.high"] = f"{q.loc['high', 's2_trans']:.3f}"
    T["shk"] = h + "</tbody>"
    # --- tails
    L = rd_("level_tail.csv")
    tv = lambda m, k, c="coef": float(L[(L["measure"] == m) & (L["key"] == k)][c].iloc[0])
    h = "<thead><tr><th>Two-year change</th>" + "".join(f"<th>{ML[m]}: low</th><th>high</th><th>gap [95%]</th><th>high / low</th>" for m in ML) + "</tr></thead><tbody>"
    for side in ("loss", "gain"):
        for c in (30, 50, 70, 100):
            row = f"<tr><td>{'Loss' if side == 'loss' else 'Gain'} of {c}+ log points</td>"
            for m in ML:
                k = f"{side}{c}"
                row += (f"<td>{tv(m, k + '.low'):.1f}</td><td>{tv(m, k + '.high'):.1f}</td>"
                        f"<td>{tv(m, k + '.gap'):.1f}<br><span class=\"small\">[{tv(m, k + '.gap', 'lo'):.1f}, {tv(m, k + '.gap', 'hi'):.1f}]</span></td>"
                        f"<td>{tv(m, k + '.rel'):.2f}</td>")
                for x in ("low", "high", "gap", "rel"):
                    V[f"tail.{m}.{k}.{x}"] = f"{tv(m, f'{k}.{x}'):.2f}" if x == "rel" else f"{tv(m, f'{k}.{x}'):.1f}"
            h += row + "</tr>"
    T["tail"] = h + "</tbody>"
    # --- inference
    I = rd_("level_inf.csv")
    fp = lambda v: f"{v:.3f}" if np.isfinite(v) else "&ndash;"
    fci = lambda lo, hi: f"{lo:.1f} to {hi:.1f}" if np.isfinite(lo) and np.isfinite(hi) else (f"{lo:.1f} to beyond" if np.isfinite(lo) else "&ndash;")
    h = "<thead><tr><th>Outcome, measure</th><th>Coefficient</th><th>Two-way SE</th><th>Wild p, Rademacher</th><th>Wild p, Webb</th>" \
        "<th>Sector clusters: SE, wild p (Webb)</th><th>95% interval, wild test inversion</th></tr></thead><tbody>"
    for _, r in I.iterrows():
        h += (f"<tr><td>{'Large loss' if r['outcome'] == 'loss30' else 'Large gain'}, {ML[r['measure']]}</td><td>{r['coef']:.1f}</td>"
              f"<td>{r['se_twoway']:.2f}</td><td>{fp(r['p_rademacher'])}</td><td>{fp(r['p_webb'])}</td>"
              f"<td>{r['se_sector_twoway']:.2f}; {fp(r['p_sector'])} ({int(r['n_sectors'])} sectors)</td><td>{fci(r['ci_lo'], r['ci_hi'])}</td></tr>")
        k = f"inf.{r['outcome']}.{r['measure']}"
        V[k + ".pr"], V[k + ".pw"], V[k + ".ps"] = fp(r["p_rademacher"]), fp(r["p_webb"]), fp(r["p_sector"])
        V[k + ".ci"] = fci(r["ci_lo"], r["ci_hi"]).replace("&ndash;", "not bounded")
        V[k + ".nsec"] = str(int(r["n_sectors"]))
    T["inf"] = h + "</tbody>"
    # --- 1997 onward
    S9 = rd_("level_s97.csv")
    h = "<thead><tr><th>Specification, outcome</th>" + "".join(f"<th>{ML[m]}, all years</th><th>{ML[m]}, origin 1997+</th>" for m in ML) + "</tr></thead><tbody>"
    for oc, ol in (("loss30", "large loss"), ("gain30", "large gain"), ("drop_half", "halve")):
        for sp in ("A", "B", "A4"):
            row = f"<tr><td>{sp}, {ol}</td>"
            for m in ML:
                for per in ("all", "1997+"):
                    r = S9[(S9["kind"] == "reg") & (S9["outcome"] == oc) & (S9["spec"] == sp) & (S9["measure"] == m) & (S9["period"] == per)].iloc[0]
                    row += f"<td>{_c(r['coef'], r['se'], 1, r['p_wild'] if np.isfinite(r['p_wild']) else None)}</td>"
                    V[f"s97.{oc}.{m}.{sp}.{per}"] = f"{r['coef']:.1f}"
                    V[f"s97.{oc}.{m}.{sp}.{per}.t"] = f"{r['coef'] / r['se']:.1f}"
            h += row + "</tr>"
    T["s97"] = h + "</tbody>"
    for m in ML:
        q = S9[(S9["kind"] == "third") & (S9["measure"] == m)].set_index("key")
        for k in ("loss30.low", "loss30.high", "loss30.high_minus_low", "trans.low", "trans.high", "perm.high_minus_low"):
            V[f"s97.{m}.{k}"] = f"{q.loc[k, 'coef']:.1f}" if k.startswith("loss") else f"{q.loc[k, 'coef']:.3f}" if k.startswith("trans") else f"{q.loc[k, 'coef']:+.4f}"
        V[f"s97.{m}.loss30.ci"] = f"{q.loc['loss30.high_minus_low', 'lo']:.1f} to {q.loc['loss30.high_minus_low', 'hi']:.1f}"
    # --- welfare figures for the prose
    est_ = {"two-year moments": "2yr", "Carroll-Samwick": "cs", "household two-year moments": "hhd",
            "household two-year moments, permanent fixed": "hhdpf", "household two-year moments, employees": "hhde",
            "household two-year moments, employees, permanent fixed": "hhdepf"}
    for f, lvl in (("welfare.csv", "ind"), ("welfare_household.csv", "hh")):
        Wf = rd_(f)
        for _, r in Wf.iterrows():
            if r["measure"] not in ML:
                continue
            k = f"w.{lvl}.{est_[r['estimator']]}.{r['measure']}.{r['bin']}.g{int(r['gamma'])}"
            for fld in ("cost_total", "cost_trans_only", "pay_for_high", "cost_perm_only"):
                if fld in r and np.isfinite(r[fld]):
                    V[f"{k}.{fld}"] = f"{r[fld] * 100:.1f}"
            if lvl == "hh":
                V[f"{k}.ratio_perm"], V[f"{k}.ratio_trans"] = f"{r['ratio_perm']:.2f}", f"{r['ratio_trans']:.2f}"
        if lvl == "hh":
            V["w.hh.avg.g2"] = f"{Wf[Wf['gamma'] == 2]['cost_avg_household'].iloc[0] * 100:.1f}"
            V["w.hh.avg.g5"] = f"{Wf[Wf['gamma'] == 5]['cost_avg_household'].iloc[0] * 100:.1f}"
    for lvl, f in (("ind", "welfare.csv"), ("hh", "welfare_household.csv")):
        Wf = rd_(f)
        for g in (2, 5):
            x = Wf[(Wf["gamma"] == g) & (Wf["bin"] != "gov") & Wf["measure"].isin(list(ML)) & Wf["estimator"].isin(["two-year moments", "Carroll-Samwick"])]
            V[f"w.{lvl}.range.g{g}"] = f"{x['cost_total'].min() * 100:.0f}-{x['cost_total'].max() * 100:.0f}"
    for m in ML:
        for g in (2, 5):
            for est in ("2yr", "hhd", "hhde"):
                lo, hi = V[f"w.hh.{est}.{m}.low.g{g}.cost_trans_only"], V[f"w.hh.{est}.{m}.high.g{g}.cost_trans_only"]
                V[f"w.hh.{est}.{m}.transadv.g{g}"] = f"{float(lo) - float(hi):.1f}"
    # life-cycle consumption and portfolio model by third (level_lifecycle.py)
    if os.path.exists(os.path.join(OUT, "level_lifecycle_keys.csv")):
        for _, r in rd_("level_lifecycle_keys.csv").iterrows():
            V[r["key"]] = _f(r["value"], int(r["digits"]))
            if r["key"].startswith("lc.k.") and ".err" in r["key"]:
                V[r["key"]] = f"{r['value']:+.2f}" if "maxabs" not in r["key"] else f"{r['value']:.2f}"
        K_ = rd_("level_lifecycle_keys.csv")
        rel_ = K_[K_["key"].str.endswith(".rel")]["value"]
        sh_ = K_[K_["key"].str.endswith(".share_25_64") & ~K_["key"].str.startswith("lc.pooled")]["value"]
        V["lc.share.lo"], V["lc.share.hi"] = f"{sh_.min():.1f}", f"{sh_.max():.1f}"
        V["lc.jump.rel_lo"], V["lc.jump.rel_hi"] = f"{rel_.min():.2f}", f"{rel_.max():.2f}"
        for c in ("once40", "high"):
            x = K_[K_["key"].str.endswith(f".jump.{c}") & ~K_["key"].str.startswith("lc.pooled")]["value"]
            V[f"lc.jump.{c}.range"] = f"{x.min():.{3 if c == 'once40' else 2}f}-{x.max():.{3 if c == 'once40' else 2}f}"
        LC = rd_("level_lifecycle.csv")
        Nn = LC[LC["case"] == "none"].set_index(["set", "measure", "bin"])
        h = ("<thead><tr><th>Baseline</th><th>Variance ratio, permanent / transitory</th>"
             "<th>Cost of the third&rsquo;s risk relative to the pooled baseline (% of consumption)</th>"
             "<th>Mean stock share, ages 25-64 (%)</th><th>Stock share at 60 (%)</th>"
             "<th>Cost of one large-loss jump at 40 (%)</th><th>Cost of a high-exposure career (%)</th></tr></thead><tbody>")

        KV = K_.set_index("key")["value"]

        def lrow(lab, idx):
            # numbers from level_lifecycle_keys.csv (computed at full precision), ratios from level_lifecycle.csv
            r = Nn.loc[idx]
            pre = "lc.pooled" if idx[0] == "pooled" else f"lc.{idx[0]}.{idx[1]}.{idx[2]}"
            vp = 0.0 if idx[0] == "pooled" else KV[pre + ".vs_pool"]
            return (f"<tr><td>{lab}</td><td>{r['rp']:.2f} / {r['rt']:.2f}</td><td>{_f(vp, 2)}</td>"
                    f"<td>{KV[pre + '.share_25_64']:.1f}</td><td>{KV[pre + '.share60']:.1f}</td>"
                    f"<td>{KV[pre + '.jump.once40']:.3f}</td><td>{KV[pre + '.jump.high']:.2f}</td></tr>")
        h += lrow("Pooled household process (all thirds)", ("pooled", "all", "pooled"))
        for st, lab_ in (("hh", "Software/sales thirds, household ratios, all male heads"),
                         ("hh_pfix", "Software/sales thirds, household ratios, permanent held at the pooled value"),
                         ("emp", "Software/sales thirds, household ratios, employees only"),
                         ("emp_pfix", "Software/sales thirds, employees only, permanent held at the pooled value")):
            h += f"<tr><td colspan=\"7\" style=\"font-weight:600;padding-top:12px\">{lab_}</td></tr>"
            for bn, bl in (("low", "Low"), ("mid", "Middle"), ("high", "High")):
                h += lrow(bl, (st, "swgo", bn))
        h += "<tr><td colspan=\"7\" style=\"font-weight:600;padding-top:12px\">R&amp;D/sales thirds, household ratios, all male heads</td></tr>"
        for bn, bl in (("low", "Low"), ("mid", "Middle"), ("high", "High")):
            h += lrow(bl, ("hh", "rdgo", bn))
        T["lifecyc"] = h + "</tbody>"
        kc = os.path.join(OUT, "level_lifecycle_kcheck.csv")
        if os.path.exists(kc):
            KC = pd.read_csv(kc).set_index(["set", "measure", "bin", "case"])
            h = ("<thead><tr><th>Baseline</th><th>One rise at 40: CGM with pooled k</th><th>One rise at 40: jump</th>"
                 "<th>Relative error (%)</th><th>High-exposure career: CGM with pooled k</th><th>High-exposure career: jump</th>"
                 "<th>Relative error (%)</th></tr></thead><tbody>")

            def krow(lab, idx):
                a_, b_ = KC.loc[idx + ("once40",)], KC.loc[idx + ("high",)]
                return (f"<tr><td>{lab}</td><td>{a_['cgm_cost']:.3f}</td><td>{a_['jump_cost']:.3f}</td>"
                        f"<td>{a_['rel_error'] * 100:+.2f}</td><td>{b_['cgm_cost']:.3f}</td><td>{b_['jump_cost']:.3f}</td>"
                        f"<td>{b_['rel_error'] * 100:+.2f}</td></tr>")
            h += krow("Pooled household process", ("pooled", "all", "pooled"))
            for st, m, lab_ in (("hh", "swgo", "Software/sales, household ratios, all male heads"),
                                ("hh_pfix", "swgo", "Software/sales, permanent held at the pooled value"),
                                ("emp", "swgo", "Software/sales, employees only"),
                                ("emp_pfix", "swgo", "Software/sales, employees only, permanent held fixed"),
                                ("hh", "rdgo", "R&amp;D/sales, household ratios, all male heads")):
                h += f"<tr><td colspan=\"7\" style=\"font-weight:600;padding-top:12px\">{lab_}</td></tr>"
                for bn, bl in (("low", "Low"), ("mid", "Middle"), ("high", "High")):
                    h += krow(bl, (st, m, bn))
            T["kcheck"] = h + "</tbody>"
    # worked example for the CGM guide: group variances from dataset/tech_level_calibration.json
    cj = os.path.join(os.path.dirname(TR), "dataset", "tech_level_calibration.json")
    if os.path.exists(cj):
        C = json.load(open(cj))
        b0 = C["baseline_household_process"]
        V["cg.s2p"], V["cg.s2t"] = f"{b0['s2_perm']:.4f}", f"{b0['s2_trans']:.3f}"
        h = ("<thead><tr><th>Software/sales third</th><th>Ratio, permanent</th><th>Ratio, transitory</th>"
             "<th>Permanent variance, scaled</th><th>Transitory variance, scaled</th>"
             "<th>Transitory variance, permanent held fixed</th></tr></thead><tbody>")
        for key, lab_ in (("household_direct", "Household ratios, all male heads (recommended)"),
                          ("household_direct_employees", "Household ratios, employees only")):
            h += f"<tr><td colspan=\"6\" style=\"font-weight:600;padding-top:12px\">{lab_}</td></tr>"
            for bn, bl in (("low", "Low"), ("mid", "Middle"), ("high", "High")):
                q = C["measures"]["swgo"]["thirds"][bn][key]
                h += (f"<tr><td>{bl}</td><td>{q['perm_ratio']:.3f} <span class=\"small\">({q['perm_ratio_se']:.3f})</span></td>"
                      f"<td>{q['trans_ratio']:.3f} <span class=\"small\">({q['trans_ratio_se']:.3f})</span></td>"
                      f"<td>{q['perm_ratio'] * b0['s2_perm']:.4f}</td><td>{q['trans_ratio'] * b0['s2_trans']:.4f}</td>"
                      f"<td>{b0['s2_perm']:.4f} and {q['trans_ratio'] * b0['s2_trans']:.4f}</td></tr>")
                V[f"cg.{key}.{bn}.tr"] = f"{q['trans_ratio']:.3f}"
                V[f"cg.{key}.{bn}.pr"] = f"{q['perm_ratio']:.3f}"
                V[f"cg.{key}.{bn}.s2t"] = f"{q['trans_ratio'] * b0['s2_trans']:.4f}"
                V[f"cg.{key}.{bn}.s2p"] = f"{q['perm_ratio'] * b0['s2_perm']:.4f}"
        T["cgmex"] = h + "</tbody>"
    # self-employment shares by third
    if os.path.exists(os.path.join(OUT, "level_sesh.csv")):
        for _, r in rd_("level_sesh.csv").iterrows():
            V[f"sesh.{r['measure']}.{r['bin']}.{r['what']}"] = f"{r['value']:.1f}"
    # --- shift-share, symmetric split
    SS = rd_("shiftshare.csv")
    for lvl in ("thirds", "thirds_sw", "industry"):
        r = SS[(SS["level"] == lvl) & (SS["outcome"] == "loss30") & (SS["period"] == "2000-2022")].iloc[0]
        V[f"ss.{lvl}.between_sym"] = f"{r['between_sym']:.2f}"
        V[f"ss.{lvl}.between_sym_se"] = f"{r['between_sym_se']:.2f}"
        V[f"ss.{lvl}.between"] = f"{r['between']:.2f}"
        V[f"ss.{lvl}.between_ci"] = f"{r['between'] - 1.96 * r['between_se']:.2f} to {r['between'] + 1.96 * r['between_se']:.2f}"
        V[f"ss.{lvl}.dR"] = f"{r['dR']:.2f}"
    return T, V


def fill_review(html):
    import re
    T, V = review_parts()
    for k, v in T.items():
        html = html.replace(f"<!--T:{k}-->", v)
    miss = sorted(set(re.findall(r"\{lv:([\w.+-]+)\}", html)) - set(V))
    if miss:
        raise SystemExit(f"unresolved {{lv:}} tokens: {miss}")
    left = re.findall(r"<!--T:(\w+)-->", html)
    if left:
        raise SystemExit(f"unfilled tables: {left}")
    return re.sub(r"\{lv:([\w.+-]+)\}", lambda m: V[m.group(1)], html)


def calibration_json(mr):
    """dataset/tech_level_calibration.json: multiplicative adjustments to a household income process by technology
    third (the level report's model-ready output; the AI report's dataset/tech_jump_scenario.json holds the additive
    transition risk)."""
    hh = json.load(open(os.path.join(os.path.dirname(TR), "dataset", "income_process_model.json")))["baseline_1969_2022"]["all"]
    out = {"description": ("Variance ratios by industry technology-intensity third (within-year rank of the man's origin "
                           "industry), relative to the mean of the three private-sector thirds. Multiply a baseline "
                           "household income process's permanent and transitory variances by these ratios. Descriptive "
                           "cross-industry differences, not causal effects; historical baselines already contain past "
                           "technology transitions, so use with the AI report's jump component only as incremental risk."),
           "source": "tech_risk/output/model_ready.csv (build_report.py); estimates in tech_risk.py, level_review.py",
           "reference_population": "PSID SRC men 25-60, earnings >= $2,000 of 1992, 1967-2022, private sector",
           "baseline_household_process": {"s2_perm": hh["s2_perm"], "s2_trans": hh["s2_trans"],
                                          "source": "dataset/income_process_model.json baseline_1969_2022.all"},
           "estimators": {"two_year_moments": "men's own earnings, origin third, all years",
                          "carroll_samwick": "men's own earnings, modal third over 1967-2022",
                          "household_direct": ("household income (CGM definition) of male heads, two-year moments, "
                                               "by the man's origin third; ratio SEs from a 200-draw man x industry "
                                               "bootstrap")},
           "recommended": ("household_direct where available, or household_direct_employees for employee-only "
                           "models; two_year_moments only as a check"),
           "recommended_permanent_treatment": ("Hold permanent variance at the pooled value in the main calibration; "
                                               "use the estimated permanent ratios as a sensitivity."),
           "normalization": ("Each ratio is the third's variance divided by the equally weighted arithmetic mean of the "
                             "three private-sector thirds, so the three ratios average to one only with equal group "
                             "weights. A model with a different employment mix may renormalize them to preserve its own "
                             "pooled baseline."),
           "permanent_risk_uncertainty": ("Permanent ratios are point estimates close to one and their intervals are "
                                          "wide; they are not evidence that permanent variance differs reliably across "
                                          "thirds. Holding permanent variance at the baseline and scaling only "
                                          "transitory variance is a reasonable sensitivity case."),
           "relative_not_absolute": ("Ratios transfer the relative gradient onto baseline_household_process (pooled "
                                     "Carroll-Samwick). They are not the absolute household variances of the level "
                                     "report's household table (two-year moments, a different level)."),
           "employee_only": ("household_direct_employees: the same household ratios for windows where the man was not "
                             "self-employed at t-2; use for models that exclude the self-employed. Their transitory "
                             "high/low intervals include one."),
           "ai_jump_combination": ("If combined with dataset/tech_jump_scenario.json, the jump is incremental future "
                                   "transition risk, in one of three alternative forms (explicit jump, CGM statistical "
                                   "approximation with k = 1, or CGM welfare approximation with k x extra variances). Its "
                                   "welfare factors k were solved on the pooled baseline."),
           "how_to_use": [
               "1. Start from your own household income process (permanent variance s2_P0, transitory s2_T0); "
               "baseline_household_process is the project's pooled one.",
               "2. Choose the ratio set: household_direct by default; household_direct_employees if the model "
               "leaves out the self-employed; the individual-earnings estimators only as checks.",
               "3. Permanent risk: in the main calibration hold it at s2_P0 for every third (the permanent ratios are "
               "close to one and imprecise, and they decide welfare rankings); scale it by perm_ratio as a sensitivity.",
               "4. Renormalize to your own employment mix if it is not one third each: r'_g = r_g / sum_h(w_h r_h), so "
               "the weighted mean variance equals your baseline.",
               "5. Set s2_P,g = r'_P,g x s2_P0 and s2_T,g = r'_T,g x s2_T0. Keep the same age profile and keep shocks "
               "mean-one by recentring each lognormal shock on minus half its new variance (log shock ~ "
               "N(-s2_g/2, s2_g)): the ratios change risk, not expected income.",
               "6. Optional: add the AI report's transition risk (dataset/tech_jump_scenario.json) on top, as "
               "incremental future risk, in ONE of three alternative forms (not cumulative): the explicit jump (jump "
               "state, probability and loss path); the CGM statistical approximation (cgm_equivalent extra variances "
               "with k = 1 plus its mean adjustments); or the CGM welfare approximation (k x extra variances, mean "
               "adjustments unscaled). Subtracting the pooled average-exposure jump from a group baseline assumes the "
               "group's historical exposure was average.",
               "7. Read the results as descriptive differences between industries, not effects of technology "
               "investment; part of the transitory gap is self-employment and possibly reporting error."],
           "measures": {}}
    lk = os.path.join(OUT, "level_lifecycle_keys.csv")
    if os.path.exists(lk):
        K = pd.read_csv(lk)
        rel = K[K["key"].str.endswith(".rel")]["value"]
        out["ai_jump_combination"] += (
            f" Check (level_lifecycle.py, risk aversion 5, PSID lasting path): the welfare cost of the explicit jump, "
            f"once at 40 or over a high-exposure career, is {rel.min():.2f}-{rel.max():.2f} times its cost on the "
            f"pooled baseline across the 15 third baselines.")
        kc = os.path.join(OUT, "level_lifecycle_kcheck.csv")
        if os.path.exists(kc):
            KC = pd.read_csv(kc)
            KC = KC[KC["set"] != "pooled"]
            e1 = KC[KC["case"] == "once40"]["rel_error"].abs().max() * 100
            e2 = KC[KC["case"] == "high"]["rel_error"].abs().max() * 100
            out["ai_jump_combination"] += (
                f" Direct test (level_lifecycle.py --kcheck): the CGM welfare approximation with the pooled k on each "
                f"third baseline is within {e1:.1f}% of the explicit jump's cost on that baseline for one rise at 40 "
                f"and within {e2:.1f}% for a high-exposure career, so the pooled k can be used on the tested "
                f"group baselines with negligible welfare error (validated with the unrounded k; the exported factors are "
                f"rounded). Other persistence paths, risk aversion levels or materially different baseline processes may "
                f"require recalibration with ai_cgm_equiv.py.")
    HE = pd.read_csv(os.path.join(OUT, "level_hh.csv"))
    HE = HE[HE["sample"] == "employees"].set_index(["measure", "key"])
    lab = {"rdgo": "R&D/sales", "swgo": "software/sales", "rd": "R&D stock share", "ict": "ICT share"}
    rd = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 4)
    for m, D in mr.groupby("measure"):
        bins = {}
        for _, r in D.iterrows():
            if r["bin"] == "gov":
                continue
            b = {"two_year_moments": {"perm_ratio": rd(r["perm_ratio_2yr"]), "trans_ratio": rd(r["trans_ratio_2yr"])},
                 "carroll_samwick": {"perm_ratio": rd(r["perm_ratio_cs"]), "trans_ratio": rd(r["trans_ratio_cs"])}}
            if r["hh_direct_perm_ratio"] is not None and np.isfinite(r["hh_direct_perm_ratio"]):
                b["household_direct"] = {"perm_ratio": rd(r["hh_direct_perm_ratio"]),
                                         "perm_ratio_se": rd(r["hh_direct_perm_ratio_se"]),
                                         "trans_ratio": rd(r["hh_direct_trans_ratio"]),
                                         "trans_ratio_se": rd(r["hh_direct_trans_ratio_se"])}
            ke = (m, f"household.perm.{r['bin']}.ratio_to_mean")
            if ke in HE.index:
                kt = (m, f"household.trans.{r['bin']}.ratio_to_mean")
                b["household_direct_employees"] = {"perm_ratio": rd(HE.loc[ke, "coef"]), "perm_ratio_se": rd(HE.loc[ke, "se"]),
                                                   "trans_ratio": rd(HE.loc[kt, "coef"]), "trans_ratio_se": rd(HE.loc[kt, "se"])}
            bins[r["bin"]] = b
        out["measures"][m] = {"label": lab[m], "thirds": bins}
    with open(os.path.join(os.path.dirname(TR), "dataset", "tech_level_calibration.json"), "w") as f:
        json.dump(out, f, indent=1)


def main():
    g = pd.read_csv(os.path.join(OUT, "growth_moments.csv"))
    s = pd.read_csv(os.path.join(OUT, "shocks_moments.csv"))
    cs = pd.read_csv(os.path.join(OUT, "shocks_cs.csv"))
    d = pd.read_csv(os.path.join(OUT, "dispersion.csv"))
    dec = pd.read_csv(os.path.join(OUT, "growth_by_decile.csv"))
    gy = pd.read_csv(os.path.join(OUT, "growth_by_year.csv"))
    iy = pd.read_csv(os.path.join(OUT, "intensity_by_year.csv"))
    reg = pd.read_csv(os.path.join(OUT, "regressions.csv"))
    bi = pd.read_csv(os.path.join(OUT, "bin_industries.csv"))
    lags = pd.read_csv(os.path.join(OUT, "regressions_c_lags.csv"))
    ext = {k: pd.read_csv(os.path.join(OUT, f"ext_{k}.csv")) for k in
           ["percentiles", "quantile_regs", "regressions", "heterogeneity", "change_shocks", "change_summary"]}
    q = ext["quantile_regs"]
    q = q[q["q"] != "mean"].assign(q=lambda d: d["q"].astype(float))
    smp = pd.read_csv(os.path.join(OUT, "sample.csv")).iloc[0]
    odd = {k: pd.read_csv(os.path.join(OUT, f"odd_{k}.csv")) for k in
           ["growth_moments", "shocks2", "annual", "regressions", "sample"]}

    # smoothed yearly SD of growth and loss share: centred 5-year window of available years (+-2 years)
    sm = []
    for (m, bn), D in gy[gy["bin"].isin(["low", "mid", "high", "gov"])].groupby(["measure", "bin"]):
        D = D.set_index("t").sort_index()
        for t in D.index:
            W = D[(D.index >= t - 2) & (D.index <= t + 2)]
            w = W["n_obs"]
            sm.append(dict(measure=m, bin=bn, t=int(t), sd=float((W["sd"] * w).sum() / w.sum()),
                           loss30=float((W["loss30"] * w).sum() / w.sum()),
                           p90_p50=float((W["p90_p50"] * w).sum() / w.sum()),
                           p50_p10=float((W["p50_p10"] * w).sum() / w.sum())))
    sm = pd.DataFrame(sm)
    dy = d[d["period"].str.startswith("y")].copy()
    dy["t"] = dy["period"].str[1:].astype(int)
    dsm = []
    for (m, bn), D in dy[dy["sex"] == "men"].groupby(["measure", "bin"]):
        D = D.set_index("t").sort_index()
        for t in D.index:
            W = D[(D.index >= t - 2) & (D.index <= t + 2)]
            dsm.append(dict(measure=m, bin=bn, t=int(t), sd=float((W["sd"] * W["n_obs"]).sum() / W["n_obs"].sum())))
    dsm = pd.DataFrame(dsm)

    top = []
    for m in ["rd", "ict", "rdgo", "swgo"]:
        for pk in ["1967-1985", "2000-2022"]:
            x = bi[(bi["measure"] == m) & (bi["period"] == pk) & (bi["bin"] == "high")].sort_values("n", ascending=False).head(6)
            top.append(dict(measure=m, period=pk, rows=records(x, ["bea_title", "share_of_bin", "mean_intensity"], 3)))

    data = dict(
        sample=dict(rows=int(smp["rows"]), persons=int(smp["persons"]), growth_obs=int(smp["growth_obs"]),
                    shock_obs=int(smp["shock_obs"])),
        growth=records(g[g["period"] != "x"], [c for c in g.columns if c not in ("n_obs_ext",)]),
        shocks=records(s, list(s.columns)),
        cs=records(cs, ["sex", "measure", "period", "bin", "n_persons", "n_pairs", "s2_perm", "s2_perm_se", "s2_trans",
                        "s2_trans_se"]),
        disp=records(d[~d["period"].str.startswith("y")], ["sex", "measure", "period", "bin", "n_obs", "sd", "p90_p10",
                                                           "p50_p10", "p90_p50", "rel_level"]),
        dec=records(dec, ["measure", "decile", "n_obs", "mean_resid", "sd", "loss30", "gain30", "drop_half", "kelley", "p50_p10",
                          "p90_p50"]),
        smooth=records(sm, list(sm.columns)),
        dsmooth=records(dsm, list(dsm.columns)),
        intensity=records(iy, ["year", "mean_rd", "mean_ict", "mean_rdgo", "mean_rd_high", "mean_ict_high",
                               "mean_rdgo_high", "mean_rd_mid", "mean_ict_mid", "mean_rdgo_mid", "mean_swgo",
                               "mean_swgo_high", "mean_swgo_mid"]),
        reg=records(reg, ["sex", "outcome", "measure", "spec", "term", "coef", "se", "n_obs", "mean_y"]),
        top=top,
        ext=dict(pct=records(ext["percentiles"], list(ext["percentiles"].columns)),
                 rif=records(q, ["q", "measure", "spec", "coef", "se"]),
                 reg=records(ext["regressions"], ["outcome", "measure", "spec", "coef", "se", "n_obs", "mean_y"]),
                 het=records(ext["heterogeneity"], ["dim", "group", "outcome", "measure", "coef", "se", "diff_vs_first",
                                                    "diff_se", "n_obs"]),
                 chs=records(ext["change_shocks"], ["measure", "period", "bin", "s2_perm", "s2_trans"]),
                 chsum=records(ext["change_summary"], list(ext["change_summary"].columns))),
        odd=dict(g=records(odd["growth_moments"], ["set", "measure", "bin", "n_obs", "sd", "loss30", "gain30", "drop_half",
                                                   "loss30_se", "gain30_se", "drop_half_se"]),
                 s=records(odd["shocks2"], ["set", "measure", "bin", "s2_perm", "s2_perm_se", "s2_trans", "s2_trans_se"]),
                 a=records(odd["annual"], ["set", "measure", "bin", "n_obs", "sd1", "loss30_1", "gain30_1", "s2_perm",
                                           "s2_perm_se", "s2_trans", "s2_trans_se"]),
                 r=records(odd["regressions"], ["set", "outcome", "measure", "spec", "coef", "se", "n_obs", "mean_y"]),
                 n={k: int(v) for k, v in odd["sample"].iloc[0].items()}),
        se=records(pd.read_csv(os.path.join(OUT, "se_clustering.csv")),
                   ["sample", "outcome", "measure", "spec", "coef", "se_person", "se_industry", "se_industry_year",
                    "se_twoway"]),
        lags=records(lags, ["measure", "outcome", "timing", "coef", "se", "n_obs", "mean_y", "scale_sd", "within_sd"]),
    )
    # ---- macro review checks: cyclicality, confounders, shift-share, model-ready moments and welfare
    rd_ = lambda f: pd.read_csv(os.path.join(OUT, f))
    gmm = g[(g["sex"] == "men") & (g["period"] == "all")]
    smm = s[(s["sex"] == "men") & (s["period"] == "all")]
    csm = cs[(cs["sex"] == "men") & (cs["period"] == "all")]
    oa = odd["annual"][odd["annual"]["set"].str.startswith("1968")]
    oy, wf, wh = rd_("oneyear_moments.csv"), rd_("welfare.csv"), rd_("welfare_household.csv")
    pc = ext["percentiles"][ext["percentiles"]["period"] == "all"]
    mrows = []
    for m in ["rdgo", "rd", "ict", "swgo"]:
        for bn in ["low", "mid", "high", "gov"]:
            def one(D, col):
                x = D[(D["measure"] == m) & (D["bin"] == bn)]
                return float(x[col].iloc[0]) if len(x) else None
            w2 = wf[(wf["measure"] == m) & (wf["bin"] == bn) & (wf["estimator"] == "two-year moments")]
            wc = wf[(wf["measure"] == m) & (wf["bin"] == bn) & (wf["estimator"] == "Carroll-Samwick")]
            h2 = wh[(wh["measure"] == m) & (wh["bin"] == bn) & (wh["estimator"] == "two-year moments")]
            hc = wh[(wh["measure"] == m) & (wh["bin"] == bn) & (wh["estimator"] == "Carroll-Samwick")]
            wv = lambda D, gm, col: float(D[D["gamma"] == gm][col].iloc[0]) if len(D) else None
            mrows.append(dict(
                measure=m, bin=bn,
                perm_2yr=one(smm, "s2_perm"), trans_2yr=one(smm, "s2_trans"),
                perm_cs=one(csm, "s2_perm"), trans_cs=one(csm, "s2_trans"),
                perm_1yr=one(oa, "s2_perm"), trans_1yr=one(oa, "s2_trans"),
                sd_1yr=one(oy, "sd1"), skew_1yr=one(oy, "skew1"), kurt_1yr=one(oy, "kurt1"), kelley_1yr=one(oy, "kelley1"),
                sd_2yr=one(gmm, "sd"), skew_2yr=one(gmm, "skew"), kurt_2yr=one(gmm, "kurt"), kelley_2yr=one(gmm, "kelley"),
                loss30=one(gmm, "loss30") * 100, drop_half=one(gmm, "drop_half") * 100,
                gain30=one(pc, "gain30") if bn != "gov" else None,
                cost_g2=wv(w2, 2, "cost_total"), cost_trans_g2=wv(w2, 2, "cost_trans_only"),
                cost_trans_g5=wv(w2, 5, "cost_trans_only"), pay_high_g2=wv(w2, 2, "pay_for_high"),
                cost_g2_cs=wv(wc, 2, "cost_total"), cost_trans_g2_cs=wv(wc, 2, "cost_trans_only"),
                pay_high_g2_cs=wv(wc, 2, "pay_for_high"),
                hh_perm=wv(h2, 2, "s2_perm_hh"), hh_trans=wv(h2, 2, "s2_trans_hh"),
                hh_cost_g2=wv(h2, 2, "cost_total"), hh_cost_trans_g2=wv(h2, 2, "cost_trans_only"),
                hh_cost_g5=wv(h2, 5, "cost_total"), hh_cost_trans_g5=wv(h2, 5, "cost_trans_only"),
                hh_pay_high_g2=wv(h2, 2, "pay_for_high"), hh_pay_high_g5=wv(h2, 5, "pay_for_high"),
                hh_pay_high_g2_cs=wv(hc, 2, "pay_for_high"), hh_pay_high_g5_cs=wv(hc, 5, "pay_for_high"),
                # added 2026-12-10: the portable inputs (variance ratios to the private-third mean, by estimator), the
                # household-scaled variances under Carroll-Samwick ratios, and household income variances estimated
                # directly (level_review.py hh block; private thirds of R&D/sales and software/sales only)
                cost_g5=wv(w2, 5, "cost_total"),
                perm_ratio_2yr=wv(h2, 2, "ratio_perm"), trans_ratio_2yr=wv(h2, 2, "ratio_trans"),
                perm_ratio_cs=wv(hc, 2, "ratio_perm"), trans_ratio_cs=wv(hc, 2, "ratio_trans"),
                hh_perm_cs=wv(hc, 2, "s2_perm_hh"), hh_trans_cs=wv(hc, 2, "s2_trans_hh"),
                **direct(m, bn)))
    mr = pd.DataFrame(mrows)
    mr.to_csv(os.path.join(OUT, "model_ready.csv"), index=False, float_format="%.5g")
    calibration_json(mr)
    data["macro"] = dict(
        cyc=records(rd_("cyc_regressions.csv"), ["sample", "outcome", "measure", "spec", "rank", "rank_se", "rank_x_dU",
                                                 "rank_x_dU_se", "sd_dU"]),
        cyct=records(rd_("cyc_terciles.csv"), ["measure", "state", "bin", "n_obs", "loss30", "loss30_se", "gain30",
                                               "gain30_se", "kelley", "kelley_se"]),
        conf=records(rd_("conf_regressions.csv"), list(rd_("conf_regressions.csv").columns)),
        ss=records(rd_("shiftshare.csv"), list(rd_("shiftshare.csv").columns)),
        ssc=records(rd_("shiftshare_composition.csv"), ["measure", "t", "low", "mid", "high"]),
        ssg=records(rd_("shiftshare_thirds.csv"), list(rd_("shiftshare_thirds.csv").columns)),
        model=records(mr, list(mr.columns)))
    # ---- changes in R&D/sales and software/sales (intensity_changes.py)
    data["ic"] = {k: records(rd_(f"ic_{k}.csv"), list(rd_(f"ic_{k}.csv").columns))
                  for k in ["timing", "rise_fall", "period", "heterogeneity", "event", "scale", "sales_check", "terciles"]}
    sv = rd_("ic_surges.csv")
    sv = sv[sv["surge"]].merge(pd.read_csv(os.path.join(os.path.dirname(TR), "psid", "tech", "bea_tech_intensity.csv"))
                               [["bea_code", "bea_title"]].drop_duplicates("bea_code"), on="bea_code", how="left")
    data["ic"]["surges"] = records(sv.sort_values(["measure", "size"], ascending=[True, False]),
                                   ["measure", "bea_code", "bea_title", "J", "size"])
    # ---- checks added after the quantitative-analyst review (review_checks.py)
    loo = rd_("review_loo.csv")
    data["rev"] = dict(
        gaps=records(rd_("review_gaps.csv"), ["measure", "period", "outcome", "gap", "se", "lo", "hi"]),
        dec=records(rd_("review_deciles.csv"), list(rd_("review_deciles.csv").columns)),
        doers=records(rd_("review_doers.csv"), list(rd_("review_doers.csv").columns)),
        cuts=records(rd_("review_cuts.csv"), list(rd_("review_cuts.csv").columns), 5),
        lev=records(rd_("review_leverage.csv"), list(rd_("review_leverage.csv").columns)),
        loo=records(loo[~loo["variant"].str.startswith("loo:")], list(loo.columns)),
        hours=records(rd_("review_hours.csv"), list(rd_("review_hours.csv").columns)))
    # ---- post-2000 within-industry exceptions (post2000_within.py)
    pw = rd_("post2000_within.csv")
    data["post"] = dict(est=records(pw[pw["kind"] == "est"], ["measure", "outcome", "coef", "se_twoway", "p_wild", "eff_n",
                                                              "coef_wo_top1", "coef_wo_top3", "loo_min", "loo_max"]),
                        lev=records(pw[pw["kind"] == "lev"], ["measure", "outcome", "rank", "bea_title", "share"]))
    # ---- software/sales next to R&D/sales (software_compare.py)
    sw = rd_("sw_compare.csv")
    data["swc"] = dict(corr=records(sw[sw["kind"] == "corr"], ["period", "what", "n", "pearson", "spearman"]),
                       cross=records(sw[sw["kind"] == "crosstab"], ["rd_third", "sw_third", "share", "n"]),
                       cell=records(sw[sw["kind"] == "loss_cell"], ["rd_third", "sw_third", "loss30", "n"]),
                       top=records(sw[sw["kind"] == "top"], ["bea_code", "bea_title", "n", "share", "sw_pct", "rdgo_pct"]))
    html = number(fill_review(open(TEMPLATE).read())).replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    with open(PAGE, "w") as f:
        f.write(html)
    print(f"wrote {PAGE} ({len(html) / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
