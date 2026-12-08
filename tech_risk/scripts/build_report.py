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
                hh_pay_high_g2_cs=wv(hc, 2, "pay_for_high"), hh_pay_high_g5_cs=wv(hc, 5, "pay_for_high")))
    mr = pd.DataFrame(mrows)
    mr.to_csv(os.path.join(OUT, "model_ready.csv"), index=False, float_format="%.5g")
    data["macro"] = dict(
        cyc=records(rd_("cyc_regressions.csv"), ["sample", "outcome", "measure", "spec", "rank", "rank_se", "rank_x_dU",
                                                 "rank_x_dU_se", "sd_dU"]),
        cyct=records(rd_("cyc_terciles.csv"), ["measure", "state", "bin", "n_obs", "loss30", "loss30_se", "gain30",
                                               "gain30_se", "kelley", "kelley_se"]),
        conf=records(rd_("conf_regressions.csv"), list(rd_("conf_regressions.csv").columns)),
        ss=records(rd_("shiftshare.csv"), list(rd_("shiftshare.csv").columns)),
        ssc=records(rd_("shiftshare_composition.csv"), ["t", "low", "mid", "high"]),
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
    html = number(open(TEMPLATE).read()).replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    with open(PAGE, "w") as f:
        f.write(html)
    print(f"wrote {PAGE} ({len(html) / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
