# Pipeline for the AI report (When technology intensity rises / Technology investment and earnings risk).
# Each target is an estimate table in output/; make rebuilds only what is older than its script or its inputs.
# Run from tech_risk/:   make report      (NBOOT=999 make report for a quick pass)
# Person-level PSID files are read from /mnt/project-files/psid/ and never written here.
PY = python3 -I
S = scripts
O = output
PANEL = /mnt/project-files/psid/worker_panel.csv
# household baseline and age profile read by every life-cycle model (ai_jump, ai_gauss, ai_cgm_equiv, welfare,
# level_lifecycle)
MODEL_INPUTS = ../dataset/income_process_model.json ../dataset/age_profiles.csv

CORE = main dose lev checks persist who hours timing rif pt size alt women extra level
REV = cut recov sizeq cycle sample swtype holdout returns occ hh bargain selfemp ctl rev work gaps
REV2 = ident infer wave mom decomp mix

.PHONY: report all check test
report: ai_change_report.html

$(addprefix $(O)/ai_est_,$(addsuffix .csv,$(CORE))): $(O)/ai_est_%.csv: $(S)/ai_changes.py $(PANEL)
	cd .. && ONLY=$* $(PY) tech_risk/$(S)/ai_changes.py

$(O)/ai_est_industry.csv: $(S)/ai_changes.py
	cd .. && ONLY=industry $(PY) tech_risk/$(S)/ai_changes.py

$(O)/ai_est_scenario.csv: $(S)/ai_changes.py $(O)/ai_est_main.csv $(O)/ai_est_dose.csv
	cd .. && ONLY=scenario $(PY) tech_risk/$(S)/ai_changes.py

$(addprefix $(O)/ai_est_,$(addsuffix .csv,$(REV))): $(O)/ai_est_%.csv: $(S)/ai_review.py $(S)/ai_changes.py $(PANEL)
	cd .. && ONLY=$* $(PY) tech_risk/$(S)/ai_review.py

$(addprefix $(O)/ai_est_,$(addsuffix .csv,$(REV2))): $(O)/ai_est_%.csv: $(S)/ai_review2.py $(S)/ai_changes.py $(PANEL)
	cd .. && ONLY=$* $(PY) tech_risk/$(S)/ai_review2.py

# derived blocks: rebuilt whenever an input block changes (the stale-dollar problem of 2026-12-09)
$(O)/ai_est_dollars.csv: $(S)/ai_review.py $(O)/ai_est_recov.csv $(O)/ai_est_sizeq.csv $(O)/ai_est_dose.csv $(O)/ai_est_mix.csv
	cd .. && ONLY=dollars $(PY) tech_risk/$(S)/ai_review.py

$(O)/ai_est_cps.csv: $(S)/ai_cps.py
	cd .. && $(PY) tech_risk/$(S)/ai_cps.py
$(O)/ai_est_sipp.csv: $(S)/ai_sipp.py
	cd .. && $(PY) tech_risk/$(S)/ai_sipp.py
$(O)/ai_est_recon_psid.csv: $(S)/ai_reconcile.py
	cd .. && $(PY) tech_risk/$(S)/ai_reconcile.py
$(O)/ai_est_common.csv: $(S)/ai_common.py $(S)/ai_reconcile.py $(S)/ai_sipp.py $(S)/ai_cps.py
	cd .. && $(PY) tech_risk/$(S)/ai_common.py
$(O)/ai_est_lehd.csv: $(S)/ai_lehd.py
	cd .. && $(PY) tech_risk/$(S)/ai_lehd.py

$(O)/ai_est_jump.csv $(O)/ai_jump_spec.json &: $(S)/ai_jump.py $(MODEL_INPUTS) $(O)/ai_est_hh.csv $(O)/ai_est_dose.csv $(O)/ai_est_recon_psid.csv $(O)/ai_est_cps.csv $(O)/ai_est_sipp.csv $(O)/ai_est_mix.csv
	cd .. && $(PY) tech_risk/$(S)/ai_jump.py

$(O)/ai_est_gauss.csv: $(S)/ai_gauss.py $(S)/ai_jump.py $(MODEL_INPUTS) $(O)/ai_est_hh.csv $(O)/ai_est_dose.csv $(O)/ai_est_recov.csv
	cd .. && $(PY) tech_risk/$(S)/ai_gauss.py

$(O)/ai_est_cgmeq.csv: $(S)/ai_cgm_equiv.py $(S)/ai_jump.py $(MODEL_INPUTS) $(O)/ai_est_hh.csv $(O)/ai_est_dose.csv
	cd .. && $(PY) tech_risk/$(S)/ai_cgm_equiv.py --nojson

$(O)/ai_est_dist.csv: $(S)/ai_dist.py $(O)/ai_est_cgmeq.csv $(O)/ai_est_jump.csv $(PANEL)
	cd .. && $(PY) tech_risk/$(S)/ai_dist.py

# the scenario file has one writer, run after both model blocks
../dataset/tech_jump_scenario.json: $(S)/ai_cgm_equiv.py $(O)/ai_jump_spec.json $(O)/ai_est_cgmeq.csv
	cd .. && $(PY) tech_risk/$(S)/ai_cgm_equiv.py --json

EST = $(wildcard $(O)/ai_est_*.csv)
ai_change_report.html: $(S)/build_ai_report.py $(S)/build_ai_review2.py $(S)/ai_report_template.html $(EST) \
                       $(O)/ai_est_dollars.csv $(O)/ai_est_jump.csv $(O)/ai_est_gauss.csv $(O)/ai_est_cgmeq.csv $(O)/ai_est_dist.csv $(O)/ai_est_common.csv \
                       ../dataset/tech_jump_scenario.json \
                       $(addprefix $(O)/ai_est_,$(addsuffix .csv,$(REV2)))
	cd .. && $(PY) tech_risk/$(S)/build_ai_report.py

test:
	cd .. && python3 -m pytest -q tech_risk/tests || python3 tech_risk/tests/test_ai_report.py

# ---- Tech intensity (level) report: make tech
# Estimates in tech_risk.py / shiftshare.py / level_review.py are run by hand (slow, person-level data); the model
# outputs and the page are rebuilt whenever the solver, the variances or the household baseline change.
LEVEL = $(wildcard $(O)/level_*.csv)
.PHONY: tech
tech: tech_risk_report.html

$(O)/welfare.csv $(O)/welfare_household.csv $(O)/welfare_grid.csv &: $(S)/welfare.py $(S)/ai_jump.py $(O)/shocks_moments.csv $(O)/shocks_cs.csv $(O)/level_hh_variances.csv $(MODEL_INPUTS)
	cd .. && $(PY) tech_risk/$(S)/welfare.py --grid

# life-cycle comparisons of the thirds (and the pooled-k check) in the AI report's portfolio model; both passes run
# together because the k check appends its keys to level_lifecycle_keys.csv
LIFECYCLE = $(O)/level_lifecycle.csv $(O)/level_lifecycle_keys.csv $(O)/level_lifecycle_kcheck.csv
$(LIFECYCLE) &: $(S)/level_lifecycle.py $(S)/ai_jump.py $(S)/ai_cgm_equiv.py $(O)/level_hh_variances.csv $(O)/ai_est_hh.csv $(O)/ai_est_dose.csv $(O)/ai_est_cgmeq.csv $(MODEL_INPUTS)
	cd .. && $(PY) tech_risk/$(S)/level_lifecycle.py && $(PY) tech_risk/$(S)/level_lifecycle.py --kcheck

tech_risk_report.html $(O)/model_ready.csv ../dataset/tech_level_calibration.json &: $(S)/build_report.py $(S)/report_template.html $(O)/welfare.csv $(O)/welfare_household.csv $(O)/welfare_grid.csv $(LEVEL) $(LIFECYCLE) $(O)/shiftshare.csv
	cd .. && $(PY) tech_risk/$(S)/build_report.py
