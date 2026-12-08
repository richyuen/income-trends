"""Targeted checks on the post-2000 within-industry (spec C) estimates that show LOWER risk with higher intensity:
R&D stock share on halving and R&D/sales on squared growth, 2000-2022 windows with the odd years added (the
'2000-2022 both' sample of oddyears.py). For each: coefficient, person / industry / two-way SEs, wild cluster bootstrap
p-value by industry (null imposed, 999 draws), effective number of industries, the most influential industries, and
the estimate without the top one and top three industries and leaving each industry out in turn (review_checks.py
machinery). The other two measure-outcome pairs are run for comparison.

Writes tech_risk/output/post2000_within.csv (kind=est|lev).
Usage: python3 -I tech_risk/scripts/post2000_within.py   (a few minutes)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oddyears as od  # noqa: E402
import review_checks as rc  # noqa: E402
import tech_risk as tr  # noqa: E402

CASES = [("rd", "drop_half", 100), ("rdgo", "sq", 1), ("rdgo", "drop_half", 100), ("rd", "sq", 1),
         ("swgo", "drop_half", 100), ("swgo", "sq", 1)]


def main():
    G = od.panel(od.load_all())
    H0 = G[G["bin_rd_m2"].isin(tr.BINS) & G["t"].between(2000, 2020)].reset_index(drop=True)
    T = pd.read_csv(tr.TECH, usecols=["bea_code", "bea_title"]).drop_duplicates("bea_code")
    titles = dict(zip(T.bea_code, T.bea_title))
    rows = []
    for m, oc, sc in CASES:
        D = H0[H0[oc].notna() & H0[f"z_{m}_m2"].notna()].reset_index(drop=True)
        y, x = D[oc].to_numpy(float) * sc, D[f"z_{m}_m2"].to_numpy(float)
        full, share = rc.one_coef(y, x, [], D, "bea")
        eff = 1 / (share ** 2).sum()
        key = tr.ind_key(D)
        codes = list(share.index)

        def drop(cs):
            keep = ~np.isin(key, cs)
            b, s2, sp, n = rc.quick(y[keep], x[keep], [], D[keep].reset_index(drop=True), "bea")
            return b, s2
        b1, s1 = drop(codes[:1])
        b3, s3 = drop(codes[:3])
        loo = [drop([c])[0] for c in codes]
        rows.append(dict(kind="est", measure=m, outcome=oc, **full, eff_n=eff, coef_wo_top1=b1, se_wo_top1=s1,
                         coef_wo_top3=b3, se_wo_top3=s3, loo_min=min(loo), loo_max=max(loo)))
        for rk, (c, sh) in enumerate(share.head(5).items(), 1):
            rows.append(dict(kind="lev", measure=m, outcome=oc, rank=rk, bea_code=c, bea_title=titles.get(c, c), share=sh))
        print(m, oc, round(full["coef"], 4), "twoway se", round(full["se_twoway"], 4), "p wild", full["p_wild"],
              "eff", round(eff, 1), "wo top1", round(b1, 4), "wo top3", round(b3, 4), "loo", round(min(loo), 4), round(max(loo), 4),
              "top", [titles.get(c, c)[:30] + f" {s:.2f}" for c, s in share.head(3).items()], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(tr.OUT, "post2000_within.csv"), index=False, float_format="%.5g")


if __name__ == "__main__":
    main()
