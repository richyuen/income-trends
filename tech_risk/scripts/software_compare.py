"""Software / sales (sw_go) next to R&D / sales (rd_go): how the two measures sort men's origin industries.

Writes tech_risk/output/sw_compare.csv (men, two-year windows on the main regression sample):
  kind=corr       Pearson / Spearman correlation of the two within-year ranks and of the two levels, by period
  kind=crosstab   share of windows in each R&D/sales third x software/sales third (all years)
  kind=loss_cell  large-loss share (30+) and windows in each cell of that cross-tab
  kind=top        largest industries in the high software/sales third, 2000-2022, with both levels (% of sales)

Usage: python3 -I tech_risk/scripts/software_compare.py   (about 1 minute)
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tech_risk as tr  # noqa: E402


def main():
    W, _ = tr.load(1)
    W = tr.residualize(W)
    W = tr.add_bins(W)
    G = tr.growth_panel(W)
    H = G[G["bin_rdgo_m2"].isin(tr.BINS) & G["bin_swgo_m2"].isin(tr.BINS) & G["g"].notna()].copy()
    H["loss30"] = (H["g"] <= -0.3).astype(float)
    rows = []
    for pk, (a, b) in tr.PERIODS.items():
        P = H[H["t"].between(a, b)]
        for what, x, y in [("rank", "rank_rdgo_m2", "rank_swgo_m2"), ("level", "rd_go_m2", "sw_go_m2")]:
            rows.append(dict(kind="corr", period=pk, what=what, n=len(P),
                             pearson=P[x].astype(float).corr(P[y].astype(float)),
                             spearman=P[x].astype(float).rank().corr(P[y].astype(float).rank())))
    for r in tr.BINS:
        for c in tr.BINS:
            D = H[(H["bin_rdgo_m2"] == r) & (H["bin_swgo_m2"] == c)]
            rows.append(dict(kind="crosstab", period="all", rd_third=r, sw_third=c, share=len(D) / len(H), n=len(D)))
            rows.append(dict(kind="loss_cell", period="all", rd_third=r, sw_third=c, n=len(D),
                             loss30=D["loss30"].mean() * 100 if len(D) else None))
    P = H[H["t"] >= 2000]
    T = pd.read_csv(tr.TECH, usecols=["bea_code", "bea_title"]).drop_duplicates("bea_code").set_index("bea_code")["bea_title"]
    top = P[P["bin_swgo_m2"] == "high"].groupby("bea_code_m2").agg(n=("t", "size"), sw=("sw_go_m2", "mean"),
                                                                    rdgo=("rd_go_m2", "mean"))
    top["share"] = top["n"] / top["n"].sum()
    top = top.sort_values("n", ascending=False).head(10)
    for code, r in top.iterrows():
        rows.append(dict(kind="top", period="2000-2022", bea_code=code, bea_title=T.get(code, code), n=int(r["n"]),
                         share=r["share"], sw_pct=r["sw"] * 100, rdgo_pct=r["rdgo"] * 100))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(tr.OUT, "sw_compare.csv"), index=False, float_format="%.5g")
    print(out.to_string())


if __name__ == "__main__":
    main()
