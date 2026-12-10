"""Tables, values and the scenario explorer for the follow-ups to the outside review of 2026-12-09 (ai_review2.py,
ai_common.py and the extended ai_jump.py). Called from build_ai_report.main()."""
import json

import numpy as np


def blocks(E, V, B, e, se, cc, pcell, table, td, f):
    has = lambda k: k in E.index
    sig = lambda k, d=2: cc(k, d)

    # ---- exposure magnitudes (item 9.4): linear predictions from the slope
    rows = []
    slope = e("sw.loss30.rise")
    for lab, x in [("Typical rise (average of rises from 1990)", e("sw.mean_rise")), ("Large-rise threshold", 0.30),
                   ("Average rise in the large-rise group", e("sw.loss30.band.rise30.chg")), ("One point", 1.0)]:
        rows.append([td(lab), td(f(x, 2)), td(f(slope * x, 2, True))])
    rows.append([td("<i>Large-rise estimate (dummy against flat windows)</i>"), td("0.3+"), td(f(e("sw.loss30.band.rise30"), 2, True))])
    B["tab_mag"] = table(["Rise in software/sales over two years", "Points of sales", "Extra men with a large loss, pp"], rows)
    V["d_mag_typ"] = f(slope * e("sw.mean_rise"), 2)
    V["d_mag_cut"] = f(slope * 0.3, 2)
    V["d_mag_avgbig"] = f(slope * e("sw.loss30.band.rise30.chg"), 2)

    # ---- mix
    rows = []
    for h in (2, 4, 6):
        for c in (20, 30, 50, 70, 100, "mean"):
            k = f"mx.own.m.{h}.{c}"
            lab = f"{h} years: mean change, log points" if c == "mean" else f"{h} years: loss of {c}+ log points, pp"
            rows.append([td(lab), cc(k, 1 if c == "mean" else 2), td(f(e(f"mx.own.fit.{h}.{c}"), 2, True))])
    rows.append([td("<b>Fitted share &pi;, %</b>"), cc("mx.own.pi"), td("")])
    for h in (2, 4, 6):
        rows.append([td(f"<b>Fitted extra fall &delta; at {h} years, log points</b>"), cc(f"mx.own.delta.{h}", 0), td("")])
    rows.append([td("Two-year moments only, full sample: &pi;, %; &delta;"), td(f"{V['mx_own2_pi']}; {V['mx_own2_delta_2']}"), td("")])
    B["tab_mix"] = table(["Moment (own earnings, men followed to six years)", "Effect of a large rise (SE)", "Fitted"], rows)

    # ---- identification checks
    rows = []
    for k, lab in [("id.base", "Headline (all windows)"), ("id.trend", "Plus a linear trend for every industry"),
                   ("id.cond0", "Windows with industry data (same sample as the next row)"),
                   ("id.cond", "Plus the industry's own hours, real output, output per hour, pay per hour and labour share, over t-2..t and t-4..t-2")]:
        rows.append([td(lab), cc(f"{k}.band"), cc(f"{k}.rise")])
    rows.append([td("Rise split: surprise part (rise minus the industry's average change over the previous six years), alone"), td("&ndash;"), cc("id.surp.rise")])
    rows.append([td("Surprise part and trend part together: surprise / trend"), td("&ndash;"),
                 td(f"{f(e('id.surp.joint_surp'), 2, True)} ({f(se('id.surp.joint_surp'), 2)}) / {f(e('id.surp.joint_trend'), 2, True)} ({f(se('id.surp.joint_trend'), 2)})")])
    B["tab_ident"] = table(["Specification", "Large rise vs flat, pp", "Per 1-pt rise, pp"], rows)
    rows = []
    for nm, lab in [("nominal", "Software/sales as published (nominal), the report's measure"),
                    ("real", "Real software/sales (software deflated by its own price, output by the industry's)"),
                    ("perhr", "Real software investment per hour worked, growth")]:
        rows.append([td(lab), cc(f"id.alt.{nm}.big"), cc(f"id.alt.{nm}.sd"),
                     td(V.get(f"id_alt_{nm}_corr", "1") if nm != "nominal" else "1"),
                     td(V.get(f"id_alt_{nm}_overlap", "100") if nm != "nominal" else "100")])
    B["tab_idalt"] = table(["Exposure", f"Top {V['id_alt_share']}% of rises vs all other windows, pp", "Per SD of the rise, pp",
                            "Correlation with the published measure", "Share of its top windows that are 0.3+ published rises, %"], rows)

    # ---- inference
    rows = []
    pfmt = lambda p: "&lt;0.001" if p < 0.0005 else f"{p:.3f}"
    for nm in ("band", "rise"):
        for k in ("webb_p", "sector_wild_p"):
            V[f"inf_{nm}_{k}"] = pfmt(e(f"inf.{nm}.{k}"))
    for nm, lab in [("band", "Large rise vs flat"), ("rise", "Per 1-pt rise")]:
        rows.append([td(lab), cc(f"inf.{nm}.base"), td(f"{V[f'inf_{nm}_ci_lo']} to {V[f'inf_{nm}_ci_hi']}"),
                     td(V[f"inf_{nm}_webb_p"]), td(f"{V[f'inf_{nm}_sector_cl_se']} / {V[f'inf_{nm}_sector_wild_p']}"),
                     td(f"{V[f'inf_cell_{nm}']} ({V[f'inf_cell_{nm}_se']}); p {V.get(f'inf_cell_{nm}_p', '&ndash;')}")])
    B["tab_infer"] = table(["Coefficient", "Estimate (two-way SE)", "95% wild-bootstrap interval", "Bootstrap p, Webb weights",
                            "Person x broad-sector clusters: SE / bootstrap p", "Industry-year panel: estimate (SE); bootstrap p"], rows)

    # ---- waves
    rows = []
    for w, lab in [("dotcom", "Dot-com wave (windows starting 1998-2002)"), ("late2010s", "Late-2010s wave (2014-2020)")]:
        rows.append([td(lab), td(V[f"wv_{w}_share_of_big"] + "%"), cc(f"wv.{w}.band.rest"), cc(f"wv.{w}.band.wave"),
                     cc(f"wv.{w}.rise.rest"), cc(f"wv.{w}.rise.wave"),
                     td(f"{V[f'wv_{w}_pred_extra']} / {V[f'wv_{w}_obs_extra']}")])
    B["tab_wave"] = table(["Wave left out", "Share of large-rise windows", "Large rise: fit without the wave", "Large rise: the wave alone",
                           "Per point: without the wave", "Per point: the wave alone", "Extra large losses in the wave, pp: predicted / estimated"], rows)

    # ---- second moment
    B["tab_mom"] = table(["Outcome per 1-pt rise", "Estimate (SE)", "Bootstrap p"],
                         [[td("Raw second moment of the two-year change (the report's 'variance')"), cc("mm.raw", 3), pcell("sw.sq.rise")],
                          [td("Variance proper: squared deviation from the fitted conditional mean"), cc("mm.centred", 3), pcell("mm.centred")]])

    # ---- decomposition
    rows = []
    for nm, lab in [("self", "Self-employed at t or t+2"), ("employer", "Changed employer (a job ended, or under 3 years with the employer at t+2)"),
                    ("hours", "Same employer, annual hours down 30+ log points"), ("pay", "Same employer, hours steady: hourly pay down (includes reporting error)"),
                    ("all", "All large losses")]:
        rate = V.get(f"dc_{nm}_rate", V.get("dc_rate"))
        share = V.get(f"dc_{nm}_share_ord", "100")
        b, s_ = e(f"dc.{nm}.band"), se(f"dc.{nm}.band")
        ext = f(b / e("dc.all.band") * 100, 0)
        rows.append([td(lab), td(rate), td(share), cc(f"dc.{nm}.band"), td(ext), cc(f"dc.{nm}.rise")])
    B["tab_decomp"] = table(["Kind of large loss (mutually exclusive)", "Share of men from 1990, %", "Share of all large losses, %",
                             "After a large rise, pp", "Share of the extra losses, %", "Per 1-pt rise, pp"], rows)
    V["d_dc_emp_share"] = f(e("dc.employer.band") / e("dc.all.band") * 100, 0)
    V["d_dc_pay_share"] = f(e("dc.pay.band") / e("dc.all.band") * 100, 0)
    V["d_dc_hrs_share"] = f(e("dc.hours.band") / e("dc.all.band") * 100, 0)
    V["d_dc_self_share"] = f(e("dc.self.band") / e("dc.all.band") * 100, 0)

    # ---- common support
    B["tab_common"] = _common_table(E, e, se, cc, td, f, V)

    # ---- life-cycle: scenario grid
    probs = [("zero", "0 (no extra risk)"), ("low", f"{V['jump_low_p']}% (pooled-survey low case)"),
             ("alt", f"{V['jump_p_alt']}% (large rise vs all other windows)"), ("psid", f"{V['jump_p_big']}% (PSID, vs flat windows; main)"),
             ("stress", f"{V['jump_p_stress']}% (stress assumption, not an estimate)")]
    pers = [("rec", "Full recovery after six years"), ("last", "PSID path, six-year loss lasts"), ("ord", "Ordinary-loss path, lasts")]
    rows = []
    for pn, plab in probs:
        r = [td(plab)]
        for g in (5, 10):
            for qn, _ in pers:
                r.append(td("0.00" if pn == "zero" else V[f"jump_g{g}_grid_{pn}_{qn}_cost"]))
        rows.append(r)
    B["tab_grid"] = table(["Extra jump probability per large rise"] + [f"{q} (risk aversion {g})" for g in (5, 10) for _, q in pers], rows)

    # ---- life-cycle checks
    rows = []
    for nm, lab in [("once40_lasting", "One large rise at 40, PSID path lasting"), ("once40_ordinary", "One large rise at 40, ordinary-loss path"),
                    ("high", "High-exposure career, PSID path lasting"), ("high_ordinary", "High-exposure career, ordinary-loss path")]:
        for g in (5, 10):
            rows.append([td(f"{lab}, risk aversion {g}"), td(V[f"jump_g{g}_{nm}_cost"]), td(V[f"jump_g{g}_{nm}_det_cost"]),
                         td(V[f"jump_g{g}_{nm}_mp_cost"]), td(V[f"jump_g{g}_{nm}_incloss"])])
    B["tab_meanrisk"] = table(["Scenario", "Jump as estimated (lower mean + risk)", "Deterministic loss of the same expected size (mean only)",
                               "Mean-preserving jump (risk only)", "Expected income lost, % (PV)"], rows)
    rows = []
    for nm, lab in [("once40_lasting", "One large rise at 40, PSID path lasting"), ("high", "High-exposure career, PSID path lasting")]:
        rows.append([td(lab), td(V[f"jump_g5_{nm}_cost"]), td(V[f"jump_g5_{nm}_retneg_cost"]), td(V[f"jump_g5_{nm}_retpos_cost"]),
                     td(f"{V[f'jump_g5_{nm}_share45']} / {V[f'jump_g5_{nm}_retneg_share45']} / {V[f'jump_g5_{nm}_retpos_share45']}")])
    B["tab_retdep"] = table(["Scenario (risk aversion 5)", "Independent of stock returns", "Jumps likelier after bad stock years",
                             "Jumps likelier after good stock years", "Stock share at 45: indep. / bad / good, %"], rows)
    # ---- normal alternative to the jump (ai_gauss.py)
    if "gauss.p" in E.index:
        rows = []
        labs = {"rec": "Full recovery after six years", "last": "PSID path, six-year loss lasts", "ord": "Ordinary-loss path, lasts"}
        for g in (5, 10):
            for nm in ("rec", "last", "ord"):
                rows.append([td(f"{labs[nm]}, risk aversion {g}"), td(V[f"gauss_g{g}_jump_{nm}_cost"]), td(V[f"gauss_g{g}_A_{nm}_cost"]),
                             td(V[f"gauss_g{g}_jump_{nm}_incloss"]), td(V[f"gauss_g{g}_A_{nm}_incloss"])])
        for g in (5, 10):
            jo, ao = e(f"gauss.g{g}.jump.ord.cost"), e(f"gauss.g{g}.A.ord.cost")
            V[f"d_gauss_under{g}"] = f((jo - ao) / jo * 100, 0)
        V["d_gauss_maxshare"] = f(max(abs(e(k)) for k in E.index if k.startswith("gauss.g") and k.endswith("dshare45")), 1)
        B["tab_gauss"] = table(["One large rise at 40", "Jump (3.3% chance of a deep loss)", "Normal shock, same mean and variance",
                                "Expected income lost, %: jump", "Expected income lost, %: normal"], rows)
        rows = []
        for g in (5, 10):
            for nm, lab in (("rec", "recovers after six years"), ("last", "six-year part lasts")):
                rows.append([td(f"Normal shift for every exposed household, {lab}, risk aversion {g}"), td(V[f"gauss_g{g}_B_{nm}_cost"]),
                             td(V[f"gauss_g{g}_B_{nm}_incloss"]), td(V[f"gauss_g{g}_B_{nm}_dshare45"])])
        B["tab_gaussb"] = table(["Calibrated to the quantile effects", "Welfare cost, % of consumption", "Expected income lost, %",
                                 "Stock share at 45, change in pp"], rows)
    # ---- CGM-equivalent shocks (ai_cgm_equiv.py)
    if "cgmeq.p" in E.index:
        labs = {"rec": "PSID path, regained after six years", "last": "PSID path, six-year loss lasts",
                "ord": "Ordinary-loss path, lasts"}
        v5 = lambda k: f(e(k), 5)
        v6 = lambda k: f(e(k), 6)
        for nm in ("rec", "last", "ord"):
            kk = [e(f"cgmeq.g{g}.{c}.{nm}.scale") for g in (5, 10) for c in ("avg", "high")]
            V[f"d_cgmeq_car_{nm}_lo"], V[f"d_cgmeq_car_{nm}_hi"] = f(min(kk), 2), f(max(kk), 2)
        rows = []
        for nm in ("rec", "last", "ord"):
            rows.append([td(labs[nm]), td(f"{v5(f'cgmeq.once.{nm}.dvp')} / {V[f'cgmeq_once_{nm}_mp']}"),
                         td(f"{v5(f'cgmeq.once.{nm}.dvt12')} / {V[f'cgmeq_once_{nm}_mt12']}"),
                         td(f"{v5(f'cgmeq.once.{nm}.dvt34')} / {V[f'cgmeq_once_{nm}_mt34']}"),
                         td(f"{v5(f'cgmeq.once.{nm}.dvt56')} / {V[f'cgmeq_once_{nm}_mt56']}"),
                         *[td(f"{v6(f'cgmeq.{c}.{nm}.dvt')} ({V[f'cgmeq_{c}_{nm}_dvt_pct']}%) / {v6(f'cgmeq.{c}.{nm}.dvp')} ({V[f'cgmeq_{c}_{nm}_dvp_pct']}%)"
                              f"<br>mean drop {f(abs(e(f'cgmeq.{c}.{nm}.mt_ss')), 3)} / {f(abs(e(f'cgmeq.{c}.{nm}.mp_yr')), 4)} a year")
                           for c in ("avg", "high")]])
        gaps = [(e(f"cgmeq.g{g}.once.{nm}.jump_cost") - e(f"cgmeq.g{g}.once.{nm}.cgm_cost")) for g in (5, 10) for nm in ("rec", "last", "ord")]
        rel = [(e(f"cgmeq.g{g}.once.{nm}.jump_cost") - e(f"cgmeq.g{g}.once.{nm}.cgm_cost")) / e(f"cgmeq.g{g}.once.{nm}.jump_cost") * 100
               for g in (5, 10) for nm in ("rec", "last", "ord")]
        ks = [e(f"cgmeq.g{g}.once.{nm}.scale") for g in (5, 10) for nm in ("rec", "last", "ord")]
        V["d_cgmeq_once_gap_lo"], V["d_cgmeq_once_gap_hi"] = f(min(rel), 0), f(max(rel), 0)
        V["d_cgmeq_once_gap_max"] = f(max(gaps), 2)
        V["d_cgmeq_once_k_lo"], V["d_cgmeq_once_k_hi"] = f(min(ks), 1), f(max(ks), 1)
        B["tab_cgmeq"] = table(["Persistence path", "One rise at 40: permanent shock at the rise, extra variance / mean drop",
                                "Transitory, ages 41-42: extra variance a year / mean drop", "Ages 43-44", "Ages 45-46",
                                "Average exposure: extra transitory / permanent variance a year (% of baseline); mean drop in log points, transitory / permanent drift",
                                "High-exposure career: the same"], rows)
        rows = []
        for kind, kl in (("avg", "Average exposure"), ("high", "High-exposure career")):
            for nm in ("rec", "last", "ord"):
                r = [td(f"{kl}; {labs[nm] if labs[nm].startswith('PSID') else labs[nm][0].lower() + labs[nm][1:]}")]
                r.append(td(f"{v6(f'cgmeq.{kind}.{nm}.dvt')} / {v6(f'cgmeq.{kind}.{nm}.dvp')}"))
                for tag in ("1_15", "1_10", "3_22"):
                    r.append(td(f"{v6(f'cgmeq.lag.{kind}.{nm}.{tag}.dvt')} / {v6(f'cgmeq.lag.{kind}.{nm}.{tag}.dvp')}"))
                rows.append(r)
        kx = round(e("cgmeq.g5.high.last.scale"), 2)
        V["d_cgmex_k"] = f(kx, 2)
        V["d_cgmex_dvp"], V["d_cgmex_dvt"] = f(e("cgmeq.high.last.dvp"), 7), f(e("cgmeq.high.last.dvt"), 7)
        V["d_cgmex_dvp_k"], V["d_cgmex_dvt_k"] = f(kx * e("cgmeq.high.last.dvp"), 7), f(kx * e("cgmeq.high.last.dvt"), 7)
        V["d_cgmex_s2p"], V["d_cgmex_s2t"] = f(e("cgmeq.s2p_full"), 7), f(e("cgmeq.s2t_full"), 7)
        V["d_cgmex_s2p_new"] = f(e("cgmeq.s2p_full") + kx * e("cgmeq.high.last.dvp"), 7)
        V["d_cgmex_s2t_new"] = f(e("cgmeq.s2t_full") + kx * e("cgmeq.high.last.dvt"), 7)
        V["d_cgmex_mp"], V["d_cgmex_mt"] = f(e("cgmeq.high.last.mp_yr"), 4), f(e("cgmeq.high.last.mt_ss"), 3)
        B["tab_cgmlag"] = table(["Scenario", "Lags 1-22 (used): transitory / permanent", "Lags 1-15", "Lags 1-10", "Lags 3-22"], rows)
        lagr = [e(f"cgmeq.lag.{c}.last.{t}.dvt") / e(f"cgmeq.{c}.last.dvt") for c in ("avg", "high") for t in ("1_15", "1_10", "3_22")]
        V["d_cgmlag_last_lo"], V["d_cgmlag_last_hi"] = f(min(lagr) * 100, 0), f(max(lagr) * 100, 0)
        rows = []
        for kind, kl in (("once", "One large rise at 40"), ("avg", "Average exposure"), ("high", "High-exposure career")):
            for nm in ("rec", "last", "ord"):
                r = [td(f"{kl}; {labs[nm] if labs[nm].startswith('PSID') else labs[nm][0].lower() + labs[nm][1:]}")]
                for g in (5, 10):
                    k = f"cgmeq.g{g}.{kind}.{nm}"
                    r += [td(V[f"cgmeq_g{g}_{kind}_{nm}_jump_cost"]), td(V[f"cgmeq_g{g}_{kind}_{nm}_cgm_cost"]),
                          td(f(e(f"{k}.scale"), 2) if np.isfinite(e(f"{k}.scale")) else "&gt;40")]
                rows.append(r)
        B["tab_cgmeqw"] = table(["Scenario", "Jump (5)", "CGM-equivalent (5)", "Scale factor (5)", "Jump (10)",
                                 "CGM-equivalent (10)", "Scale factor (10)"], rows)
    # ---- distribution of income changes: jump vs its CGM stand-in vs PSID data (ai_dist.py)
    if "dist.p" in E.index:
        pct = lambda x: f(100 * (np.exp(x / 100) - 1), 0)
        cell = lambda k: td(f"{f(e(k), 1)} ({pct(e(k))}%)")
        rows = []
        for h in (2, 4, 6):
            for q in (50, 25, 10, 5, 1):
                lab = f"<b>{h} years</b>: " if q == 50 else f"{h} years: "
                lab += "median" if q == 50 else f"{q}th percentile" if q != 1 else "1st percentile"
                rows.append([td(lab), cell(f"dist.h{h}.data.q{q}"), cell(f"dist.h{h}.base.q{q}"),
                             cell(f"dist.h{h}.last.jump.q{q}"), cell(f"dist.h{h}.last.cgm.q{q}"),
                             cell(f"dist.h{h}.ord.jump.q{q}"), cell(f"dist.h{h}.ord.cgm.q{q}")])
        B["tab_cgmdist"] = table(["Change in household income since the year before the rise", "PSID data, windows without a large rise",
                                  "CGM baseline, no rise", "PSID path: jump", "PSID path: CGM stand-in",
                                  "Ordinary-loss path: jump", "Ordinary-loss path: CGM stand-in"], rows)
        rows = []
        for h in (2, 4, 6):
            for c in (30, 50, 75, 100):
                lab = (f"<b>{h} years</b>: " if c == 30 else f"{h} years: ") + f"{c}+ log points ({f(100 * (1 - np.exp(-c / 100)), 0)}%+ fall)"
                rows.append([td(lab), td(f(e(f"dist.h{h}.data.loss{c}"), 1)), td(f(e(f"dist.h{h}.base.loss{c}"), 1)),
                             *[td(f(e(f"dist.h{h}.{nm}.{m}.loss{c}"), 2, True)) for nm in ("last", "ord") for m in ("jump", "cgm")]])
        B["tab_cgmprob"] = table(["Two-, four- or six-year change", "PSID data, no large rise, %", "CGM baseline, no rise, %",
                                  "PSID path: jump adds, pp", "PSID path: CGM adds, pp",
                                  "Ordinary-loss path: jump adds, pp", "Ordinary-loss path: CGM adds, pp"], rows)
        for k in ["dist.h2.base.q1", "dist.h2.last.jump.q1", "dist.h2.last.cgm.q1", "dist.h2.base.q5", "dist.h2.last.jump.q5",
                  "dist.h2.last.cgm.q5", "dist.h2.data.q1", "dist.h2.data.q25", "dist.h2.base.q25", "dist.h2.sd", "dist.h2.data.sd",
                  "dist.h2.base.loss30", "dist.h2.data.loss30", "dist.h2.base.loss100", "dist.h2.data.loss100"]:
            V["d_" + k.replace(".", "_")] = f(e(k), 1)
        for k in ["dist.h2.last.jump.loss30", "dist.h2.last.cgm.loss30", "dist.h2.last.jump.loss100", "dist.h2.last.cgm.loss100"]:
            V["d_" + k.replace(".", "_")] = f(e(k), 2)
        V["d_dist_h2_short100"] = f(100 * (1 - e("dist.h2.last.cgm.loss100") / e("dist.h2.last.jump.loss100")), 0)
        V["d_dist_h2_rel100"] = f(100 * e("dist.h2.last.jump.loss100") / e("dist.h2.base.loss100"), 0)
        V["d_dist_h2_rel30"] = f(100 * e("dist.h2.last.jump.loss30") / e("dist.h2.base.loss30"), 0)
        gap46 = max(abs(e(f"dist.h{h}.{nm}.jump.{x}") - e(f"dist.h{h}.{nm}.cgm.{x}")) for h in (4, 6) for nm in ("last", "ord")
                    for x in [f"loss{c}" for c in (30, 50, 75, 100)])
        V["d_dist_gap46"] = f(gap46, 2)
        V["d_dist_n2"] = f"{int(e('dist.h2.data.n')):,}"
        V["d_dist_skew2"] = f(e("dist.h2.last.jump.skew"), 2)
    rows = []
    for step in ("10", "05", "02"):
        rows.append([td(f"{int(step)}% steps"), td(V[f"jump_conv{step}_once40_lasting_cost"]), td(V[f"jump_conv{step}_high_cost"]),
                     td(V[f"jump_conv{step}_high_ordinary_cost"]),
                     td(f"{V[f'jump_conv{step}_none_share30']} / {V[f'jump_conv{step}_none_share45']} / {V[f'jump_conv{step}_none_share60']}")])
    rows.append([td(f"{V['jump_alpha_step']}% steps (used)"), td(V["jump_g5_once40_lasting_cost"]), td(V["jump_g5_high_cost"]),
                 td(V["jump_g5_high_ordinary_cost"]),
                 td(f"{V['jump_g5_none_share30']} / {V['jump_g5_none_share45']} / {V['jump_g5_none_share60']}")])
    B["tab_conv"] = table(["Stock-share grid", "Cost: one rise at 40, lasting, %", "Cost: high-exposure career, PSID path, %",
                           "Cost: high-exposure career, ordinary path, %", "Stock share with no jump at 30 / 45 / 60, %"], rows)
    V["d_ret_ind_ci"] = f(1.96 * se("ret.w.ind_diff"), 1)
    V["d_net_avg_vs_hist5"] = f(e("jump.g5.avg_net.vs_hist"), 2)
    V["d_net_avg_vs_hist10"] = f(e("jump.g10.avg_net.vs_hist"), 2)

    # ---- scenario explorer data (precomputed model results + the inputs of the expected-loss calculator)
    grid = {f"{pn}.{qn}.{g}": (0.0 if pn == "zero" else float(e(f"jump.g{g}.grid.{pn}.{qn}.cost")))
            for pn, _ in probs for qn, _ in pers for g in (5, 10)}
    paths = {"rec": [e("jump.hpath.0"), e("jump.hpath.1"), e("jump.hpath.2"), 0.0],
             "last": [e("jump.hpath.0"), e("jump.hpath.1"), e("jump.hpath.2"), e("jump.hpath.2")],
             "ord": [e("jump.opath.0"), e("jump.opath.1"), e("jump.opath.2"), e("jump.opath.2")]}
    pr = {"zero": 0.0, "low": float(e("jump.low.p")), "alt": float(e("jump.p_alt")), "psid": float(e("jump.p_big")),
          "stress": float(e("jump.p_stress"))}
    data = dict(grid=grid, paths={k: [round(float(x), 2) for x in v] for k, v in paths.items()}, probs=pr,
                plabels={k: v for k, v in probs}, qlabels={k: v for k, v in pers})
    B["explorer_data"] = json.dumps(data)


def _common_table(E, e, se, cc, td, f, V):
    dl = {"native": "Each survey's own windows", "years": "Common start years", "cells": "Common industry-year cells",
          "comp": "Common cells and age-education mix"}
    rows = []
    for tag, svs, lab in [("two", ["psid", "sipp"], "Two-year changes: PSID and SIPP"),
                          ("one", ["psid", "cps", "sipp"], "One-year changes: PSID, matched CPS and SIPP")]:
        rows.append([f'<td colspan="5"><b>{lab}</b> ({V[f"cm_{tag}_n_years"]} common start years, {V[f"cm_{tag}_n_common_cells"]} common industry-year cells)</td>'])
        for dn in ("native", "years", "cells", "comp"):
            for sv in svs:
                nm = {"psid": "PSID", "sipp": "SIPP", "cps": "Matched CPS"}[sv]
                diff = (td("") if sv == "psid" else
                        td(f"{f(e(f'cm.{tag}.diff_{sv}.{dn}.slope'), 2, True)} <span class='small'>({f(se(f'cm.{tag}.diff_{sv}.{dn}.slope'), 2)})</span>"))
                rows.append([td(f"{dl[dn]}: {nm}" if sv == "psid" else f"&nbsp;&nbsp;{nm}"), cc(f"cm.{tag}.{sv}.{dn}.slope"),
                             cc(f"cm.{tag}.{sv}.{dn}.big"), td(V[f"cm_{tag}_{sv}_{dn}_slope_n"]), diff])
    head = ["Design and survey", "Per 1-pt rise, pp", "Large rise, pp", "Windows", "PSID minus this survey, per point"]
    return ('<table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(r) + "</tr>" for r in rows) + "</tbody></table>")
