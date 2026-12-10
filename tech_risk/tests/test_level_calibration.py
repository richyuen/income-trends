"""Consistency checks for dataset/tech_level_calibration.json (the level report's model inputs)."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tech_risk", "output")
J = json.load(open(os.path.join(ROOT, "dataset", "tech_level_calibration.json")))


def test_schema():
    sch = json.load(open(os.path.join(ROOT, "dataset", "tech_level_calibration.schema.json")))
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(J, sch)
    for k in sch["required"]:
        assert k in J, k


def test_ratios_average_to_one():
    """Ratios are relative to the equally weighted mean of the three private thirds."""
    for m, M in J["measures"].items():
        for est in ("two_year_moments", "carroll_samwick", "household_direct", "household_direct_employees"):
            for comp in ("perm_ratio", "trans_ratio"):
                v = [M["thirds"][b].get(est, {}).get(comp) for b in ("low", "mid", "high")]
                if all(x is not None for x in v):
                    assert abs(np.mean(v) - 1) < 1e-3, (m, est, comp, v)


def test_matches_model_ready():
    mr = pd.read_csv(os.path.join(OUT, "model_ready.csv")).set_index(["measure", "bin"])
    cols = {"two_year_moments": ("perm_ratio_2yr", "trans_ratio_2yr"), "carroll_samwick": ("perm_ratio_cs", "trans_ratio_cs"),
            "household_direct": ("hh_direct_perm_ratio", "hh_direct_trans_ratio")}
    n = 0
    for m, M in J["measures"].items():
        for b, T in M["thirds"].items():
            for est, (cp, ct) in cols.items():
                if est in T:
                    assert abs(T[est]["perm_ratio"] - mr.loc[(m, b), cp]) < 6e-5
                    assert abs(T[est]["trans_ratio"] - mr.loc[(m, b), ct]) < 6e-5
                    n += 1
    assert n >= 18


def test_employee_ratios_match_level_hh():
    h = pd.read_csv(os.path.join(OUT, "level_hh.csv"))
    h = h[h["sample"] == "employees"].set_index(["measure", "key"])
    for m in ("swgo", "rdgo"):
        for b in ("low", "mid", "high"):
            e = J["measures"][m]["thirds"][b]["household_direct_employees"]
            assert abs(e["trans_ratio"] - h.loc[(m, f"household.trans.{b}.ratio_to_mean"), "coef"]) < 6e-5
            assert abs(e["perm_ratio_se"] - h.loc[(m, f"household.perm.{b}.ratio_to_mean"), "se"]) < 6e-5


def test_simulation_interval_ordered():
    w = pd.read_csv(os.path.join(OUT, "welfare_grid.csv")).dropna(subset=["cost_lo"])
    assert len(w) > 0 and (w["cost_lo"] <= w["cost_total"]).all() and (w["cost_total"] <= w["cost_hi"]).all()


def test_pooled_k_carries_over():
    """level_lifecycle.py --kcheck: the CGM welfare approximation with the pooled k stays close to the explicit jump's
    cost on every third baseline (the claim in Sections 31-32 and the JSON)."""
    import pandas as pd
    p = os.path.join(ROOT, "tech_risk", "output", "level_lifecycle_kcheck.csv")
    K = pd.read_csv(p)
    assert len(K) == 32
    assert K["rel_error"].abs().max() < 0.02
