.DEFAULT_GOAL := help
PYTHON ?= python3
NMPC_ENV ?= build/fixed_nmpc
NMPC_PYTHON ?= $(abspath $(NMPC_ENV))/env/bin/python
NMPC_NATIVE ?= $(abspath $(NMPC_ENV))/persson_ldl
NMPC_GENERATED ?= $(abspath $(NMPC_ENV))/generated
NMPC_OUT ?= rerun/fixed_nmpc
NMPC_DATA ?= experiments/fixed_nmpc/data
NMPC_AUDIT ?= build/audit/fixed_nmpc
NMPC_CPU ?= 23
NMPC_BUILD_JOBS ?= 4
NMPC_ACTIVATE = . "$(abspath $(NMPC_ENV))/activate.sh"
NMPC_COMMAND = env PERSSON_LDL_BUILD="$(NMPC_NATIVE)" "$(NMPC_PYTHON)" -B
NMPC_MEASURE = env PERSSON_LDL_BUILD="$(NMPC_NATIVE)" $(if $(NMPC_CPU),taskset -c "$(NMPC_CPU)") "$(NMPC_PYTHON)" -B
CERTIFICATION_OUT ?= rerun/numerical_certification
CERTIFICATION_DATA ?= experiments/numerical_certification/data
CERTIFICATION_GENERATED ?= $(abspath $(NMPC_ENV))/numerical_certification
CERTIFICATION_RUNTIMES ?= $(abspath build/dispatch_runtime)/worker_runtimes.json
CERTIFICATION_FIGURES ?= presentation/supplementary/numerical_certification
CERTIFICATION_AUDIT ?= rerun/numerical_certification_work.json
REUSE_OUT ?= rerun/certificate_reuse
REUSE_DATA ?= $(REUSE_OUT)
REUSE_GENERATED ?= $(abspath $(NMPC_ENV))/certificate_reuse
REUSE_IDLE_CONFIRMED ?= 0
REUSE_AUDIT ?= $(REUSE_DATA)/work_validation.json
REUSE_FIGURES ?= presentation/supplementary/certificate_reuse
SCOUT_FIXED_OUT ?= rerun/scout_fixed_mpc
SCOUT_FIXED_DATA ?= $(SCOUT_FIXED_OUT)/measured
SCOUT_FIXED_MODEL ?= $(SCOUT_MODEL)
SCOUT_FIXED_TEST_MODEL ?=
SCOUT_FIXED_IDLE_CONFIRMED ?= 0
SCOUT_FIXED_SHARED_HOST_CONFIRMED ?= 0
SCOUT_FIXED_FIGURES ?= presentation/supplementary/scout_fixed_mpc
SCOUT_FIXED_COMMAND = taskset -c "$(NMPC_CPU)" "$(PYTHON)" -B -m experiments.scout_fixed_mpc.run measure --model "$(SCOUT_FIXED_MODEL)" $(if $(filter 1,$(SCOUT_FIXED_IDLE_CONFIRMED)),--idle-confirmed) $(if $(filter 1,$(SCOUT_FIXED_SHARED_HOST_CONFIRMED)),--shared-host-confirmed)
.PHONY: scout-fixed-test scout-fixed-develop scout-fixed-select scout-fixed-immediate scout-fixed-measure scout-fixed-verify scout-fixed-audit scout-fixed-report

scout-fixed-test:
	SCOUT_MODEL="$(SCOUT_FIXED_TEST_MODEL)" "$(PYTHON)" -B -m unittest discover -s experiments/scout_fixed_mpc -t . -p 'test_*.py'

scout-fixed-develop:
	$(SCOUT_FIXED_COMMAND) --phase development --out "$(SCOUT_FIXED_OUT)/development"

scout-fixed-select:
	"$(PYTHON)" -B -m experiments.scout_fixed_mpc.run select --data "$(SCOUT_FIXED_OUT)/development" --out "$(SCOUT_FIXED_OUT)/selection.json"

scout-fixed-immediate:
	$(SCOUT_FIXED_COMMAND) --phase immediate --selection "$(SCOUT_FIXED_OUT)/selection.json" --out "$(SCOUT_FIXED_OUT)/immediate"

scout-fixed-measure:
	$(SCOUT_FIXED_COMMAND) --phase measured --selection "$(SCOUT_FIXED_OUT)/selection.json" --out "$(SCOUT_FIXED_OUT)/measured"

scout-fixed-verify:
	"$(PYTHON)" -B -m experiments.scout_fixed_mpc.run verify --model "$(SCOUT_FIXED_MODEL)" --data "$(SCOUT_FIXED_DATA)" --development-data "$(SCOUT_FIXED_OUT)/development"

scout-fixed-audit:
	"$(PYTHON)" -B -m experiments.scout_fixed_mpc.run audit --data "$(SCOUT_FIXED_DATA)" --development-data "$(SCOUT_FIXED_OUT)/development"

scout-fixed-report:
	"$(PYTHON)" -B -m experiments.scout_fixed_mpc.run report --data "$(SCOUT_FIXED_DATA)" --development-data "$(SCOUT_FIXED_OUT)/development" --out "$(SCOUT_FIXED_DATA)/report"

.PHONY: scout-fixed-publication
scout-fixed-publication:
	"$(PYTHON)" -B figure_source/publication/scout_fixed_mpc.py --data "$(SCOUT_FIXED_OUT)" --out "$(SCOUT_FIXED_FIGURES)"
	"$(PYTHON)" -B figure_source/publication/scout_fixed_task_analysis.py --data "$(SCOUT_FIXED_OUT)" --out "$(SCOUT_FIXED_FIGURES)"

# Execution-interface regression. Measurement is serial; parallel verification
# is untimed post-processing and must not overlap a measurement campaign.
SCOUT_ACTUATION_OUT ?= rerun/scout_actuation
SCOUT_ACTUATION_DATA ?= $(SCOUT_ACTUATION_OUT)/measured
SCOUT_ACTUATION_MODEL ?= $(SCOUT_MODEL)
SCOUT_ACTUATION_REGISTRY ?= experiments/scout_actuation/registration.json
SCOUT_ACTUATION_WORKERS ?= 8
SCOUT_ACTUATION_CORES ?= 0,1,2,3,4,5,6,7
SCOUT_ACTUATION_AUDIT ?= $(SCOUT_ACTUATION_OUT)/audit_measured
SCOUT_ACTUATION_VERIFY ?= $(SCOUT_ACTUATION_OUT)/replays/measured
SCOUT_ACTUATION_FIGURES ?= presentation/supplementary/scout_actuation
SCOUT_ACTUATION_SHARED_HOST_CONFIRMED ?= 0
SCOUT_ACTUATION_MEASURE = taskset -c "$(NMPC_CPU)" "$(PYTHON)" -B -m experiments.scout_actuation.run measure --model "$(SCOUT_ACTUATION_MODEL)" --registration "$(SCOUT_ACTUATION_REGISTRY)" $(if $(filter 1,$(SCOUT_ACTUATION_SHARED_HOST_CONFIRMED)),--shared-host-confirmed)
.PHONY: scout-actuation-test scout-actuation-develop scout-actuation-immediate scout-actuation-measure scout-actuation-verify scout-actuation-audit scout-actuation-report scout-actuation-publication

scout-actuation-test:
	"$(PYTHON)" -B -m unittest tests.test_scout_actuator tests.test_scout_actuation_runner tests.test_scout_actuation_audit experiments.scout_actuation.test_report

scout-actuation-develop:
	$(SCOUT_ACTUATION_MEASURE) --phase development --out "$(SCOUT_ACTUATION_OUT)/development"

scout-actuation-immediate:
	$(SCOUT_ACTUATION_MEASURE) --phase immediate --out "$(SCOUT_ACTUATION_OUT)/immediate"

scout-actuation-measure:
	$(SCOUT_ACTUATION_MEASURE) --phase measured --out "$(SCOUT_ACTUATION_OUT)/measured"

scout-actuation-verify:
	"$(PYTHON)" -B scripts/scout_actuation_verify.py --data "$(SCOUT_ACTUATION_DATA)" --out "$(SCOUT_ACTUATION_VERIFY)" --model "$(SCOUT_ACTUATION_MODEL)" --registration "$(SCOUT_ACTUATION_REGISTRY)" --workers "$(SCOUT_ACTUATION_WORKERS)" --cores "$(SCOUT_ACTUATION_CORES)"
	cp "$(SCOUT_ACTUATION_VERIFY)/verification.json" "$(SCOUT_ACTUATION_DATA)/verification.json"

scout-actuation-audit:
	"$(PYTHON)" -B scripts/scout_actuation_audit.py --data "$(SCOUT_ACTUATION_DATA)" --out "$(SCOUT_ACTUATION_AUDIT)" --registration "$(SCOUT_ACTUATION_REGISTRY)" --workers "$(SCOUT_ACTUATION_WORKERS)" --cores "$(SCOUT_ACTUATION_CORES)"
	cp "$(SCOUT_ACTUATION_AUDIT)/same_input_check.json" "$(SCOUT_ACTUATION_AUDIT)/same_input.jsonl.gz" "$(SCOUT_ACTUATION_DATA)/"

scout-actuation-report:
	"$(PYTHON)" -B -m experiments.scout_actuation.report --data "$(SCOUT_ACTUATION_DATA)" --out "$(SCOUT_ACTUATION_DATA)/report" --registration "$(SCOUT_ACTUATION_REGISTRY)"

scout-actuation-publication:
	"$(PYTHON)" -B figure_source/publication/scout_actuation.py --data "$(SCOUT_ACTUATION_OUT)" --out "$(SCOUT_ACTUATION_FIGURES)" --registration "$(SCOUT_ACTUATION_REGISTRY)"

SCOUT_EXECUTION_REUSE_OUT ?= rerun/scout_execution_reuse
SCOUT_EXECUTION_REUSE_DATA ?= $(SCOUT_EXECUTION_REUSE_OUT)/measured
SCOUT_EXECUTION_REUSE_REGISTRY ?= experiments/scout_execution_reuse/registration.json
SCOUT_EXECUTION_REUSE_AUDIT ?= $(SCOUT_EXECUTION_REUSE_OUT)/audit_measured
SCOUT_EXECUTION_REUSE_VERIFY ?= $(SCOUT_EXECUTION_REUSE_OUT)/replays/measured
SCOUT_EXECUTION_REUSE_FIGURES ?= presentation/supplementary/scout_execution_reuse
SCOUT_EXECUTION_RELEASE_CHECK ?= build/scout-execution-release-check.json
SCOUT_EXECUTION_HISTORICAL_RELEASE_CHECK ?= build/scout-execution-historical-release-check.json
SCOUT_EXECUTION_RELEASE_BASE_ARGS = --actuation-data "$(SCOUT_ACTUATION_OUT)" --actuation-registration "$(SCOUT_ACTUATION_REGISTRY)" --reuse-data "$(SCOUT_EXECUTION_REUSE_OUT)" --reuse-registration "$(SCOUT_EXECUTION_REUSE_REGISTRY)"
SCOUT_EXECUTION_REUSE_MODULE = experiments.scout_execution_reuse.run
SCOUT_EXECUTION_REUSE_MEASURE = taskset -c "$(NMPC_CPU)" "$(PYTHON)" -B -m $(SCOUT_EXECUTION_REUSE_MODULE) measure --model "$(SCOUT_ACTUATION_MODEL)" --registration "$(SCOUT_EXECUTION_REUSE_REGISTRY)" $(if $(filter 1,$(SCOUT_ACTUATION_SHARED_HOST_CONFIRMED)),--shared-host-confirmed)
.PHONY: scout-execution-reuse-test scout-execution-reuse-develop scout-execution-reuse-immediate scout-execution-reuse-measure scout-execution-reuse-verify scout-execution-reuse-audit scout-execution-reuse-report scout-execution-reuse-publication scout-execution-release-check scout-execution-release-check-historical

scout-execution-reuse-test:
	"$(PYTHON)" -B -m unittest tests.test_scout_execution_reuse tests.test_scout_execution_reuse_reporting tests.test_scout_actuation_audit tests.test_scout_actuation_verify

scout-execution-reuse-develop:
	$(SCOUT_EXECUTION_REUSE_MEASURE) --phase development --out "$(SCOUT_EXECUTION_REUSE_OUT)/development"

scout-execution-reuse-immediate:
	$(SCOUT_EXECUTION_REUSE_MEASURE) --phase immediate --out "$(SCOUT_EXECUTION_REUSE_OUT)/immediate"

scout-execution-reuse-measure:
	$(SCOUT_EXECUTION_REUSE_MEASURE) --phase measured --out "$(SCOUT_EXECUTION_REUSE_OUT)/measured"

scout-execution-reuse-verify:
	"$(PYTHON)" -B scripts/scout_actuation_verify.py --study-module $(SCOUT_EXECUTION_REUSE_MODULE) --data "$(SCOUT_EXECUTION_REUSE_DATA)" --out "$(SCOUT_EXECUTION_REUSE_VERIFY)" --model "$(SCOUT_ACTUATION_MODEL)" --registration "$(SCOUT_EXECUTION_REUSE_REGISTRY)" --workers "$(SCOUT_ACTUATION_WORKERS)" --cores "$(SCOUT_ACTUATION_CORES)"
	cp "$(SCOUT_EXECUTION_REUSE_VERIFY)/verification.json" "$(SCOUT_EXECUTION_REUSE_DATA)/verification.json"

scout-execution-reuse-audit:
	"$(PYTHON)" -B scripts/scout_actuation_audit.py --study-module $(SCOUT_EXECUTION_REUSE_MODULE) --data "$(SCOUT_EXECUTION_REUSE_DATA)" --out "$(SCOUT_EXECUTION_REUSE_AUDIT)" --registration "$(SCOUT_EXECUTION_REUSE_REGISTRY)" --workers "$(SCOUT_ACTUATION_WORKERS)" --cores "$(SCOUT_ACTUATION_CORES)"
	cp "$(SCOUT_EXECUTION_REUSE_AUDIT)/same_input_check.json" "$(SCOUT_EXECUTION_REUSE_AUDIT)/same_input.jsonl.gz" "$(SCOUT_EXECUTION_REUSE_DATA)/"

scout-execution-reuse-report:
	"$(PYTHON)" -B -m experiments.scout_execution_reuse.report --data "$(SCOUT_EXECUTION_REUSE_DATA)" --out "$(SCOUT_EXECUTION_REUSE_DATA)/report" --registration "$(SCOUT_EXECUTION_REUSE_REGISTRY)"

scout-execution-reuse-publication:
	"$(PYTHON)" -B figure_source/publication/scout_execution_reuse.py --data "$(SCOUT_EXECUTION_REUSE_OUT)" --out "$(SCOUT_EXECUTION_REUSE_FIGURES)" --registration "$(SCOUT_EXECUTION_REUSE_REGISTRY)"

# Final publication admission includes all three registered campaigns. Each
# *_OUT is a complete archive root (three phases, replays/<phase>, audit shards).
# Missing guard evidence must fail; use the explicitly historical target below
# only to inspect the two predecessor campaigns. Override *_OUT and *_REGISTRY
# for custom archives; use a fresh output path for each retained check result.
scout-execution-release-check:
	"$(PYTHON)" -B scripts/scout_execution_release_check.py --study all --include-guard $(SCOUT_EXECUTION_RELEASE_BASE_ARGS) --guard-data "$(SCOUT_EXECUTION_GUARD_OUT)" --guard-registration "$(SCOUT_EXECUTION_GUARD_REGISTRY)" --out "$(SCOUT_EXECUTION_RELEASE_CHECK)"

scout-execution-release-check-historical:
	"$(PYTHON)" -B scripts/scout_execution_release_check.py --study all $(SCOUT_EXECUTION_RELEASE_BASE_ARGS) --out "$(SCOUT_EXECUTION_HISTORICAL_RELEASE_CHECK)"

SCOUT_EXECUTION_GUARD_OUT ?= rerun/scout_execution_guard
SCOUT_EXECUTION_GUARD_DATA ?= $(SCOUT_EXECUTION_GUARD_OUT)/measured
SCOUT_EXECUTION_GUARD_REGISTRY ?= experiments/scout_execution_guard/registration.json
SCOUT_EXECUTION_GUARD_AUDIT ?= $(SCOUT_EXECUTION_GUARD_OUT)/audit_measured
SCOUT_EXECUTION_GUARD_VERIFY ?= $(SCOUT_EXECUTION_GUARD_OUT)/replays/measured
SCOUT_EXECUTION_GUARD_FIGURES ?= presentation/supplementary/scout_execution_guard
SCOUT_EXECUTION_GUARD_MODULE = experiments.scout_execution_guard.run
SCOUT_EXECUTION_GUARD_MEASURE = taskset -c "$(NMPC_CPU)" "$(PYTHON)" -B -m $(SCOUT_EXECUTION_GUARD_MODULE) measure --model "$(SCOUT_ACTUATION_MODEL)" --registration "$(SCOUT_EXECUTION_GUARD_REGISTRY)" $(if $(filter 1,$(SCOUT_ACTUATION_SHARED_HOST_CONFIRMED)),--shared-host-confirmed)
.PHONY: scout-execution-guard-register scout-execution-guard-test scout-execution-guard-develop scout-execution-guard-immediate scout-execution-guard-measure scout-execution-guard-verify scout-execution-guard-audit scout-execution-guard-report scout-execution-guard-publication

scout-execution-guard-register:
	"$(PYTHON)" -B -m $(SCOUT_EXECUTION_GUARD_MODULE) register --model "$(SCOUT_ACTUATION_MODEL)" --registration "$(SCOUT_EXECUTION_GUARD_REGISTRY)"

scout-execution-guard-test:
	"$(PYTHON)" -B -m unittest tests.test_scout_execution_guard tests.test_scout_execution_guard_interface tests.test_scout_execution_guard_reporting

scout-execution-guard-develop:
	$(SCOUT_EXECUTION_GUARD_MEASURE) --phase development --out "$(SCOUT_EXECUTION_GUARD_OUT)/development"

scout-execution-guard-immediate:
	$(SCOUT_EXECUTION_GUARD_MEASURE) --phase immediate --out "$(SCOUT_EXECUTION_GUARD_OUT)/immediate"

scout-execution-guard-measure:
	$(SCOUT_EXECUTION_GUARD_MEASURE) --phase measured --out "$(SCOUT_EXECUTION_GUARD_OUT)/measured"

scout-execution-guard-verify:
	"$(PYTHON)" -B scripts/scout_actuation_verify.py --study-module $(SCOUT_EXECUTION_GUARD_MODULE) --data "$(SCOUT_EXECUTION_GUARD_DATA)" --out "$(SCOUT_EXECUTION_GUARD_VERIFY)" --model "$(SCOUT_ACTUATION_MODEL)" --registration "$(SCOUT_EXECUTION_GUARD_REGISTRY)" --workers "$(SCOUT_ACTUATION_WORKERS)" --cores "$(SCOUT_ACTUATION_CORES)"
	cp "$(SCOUT_EXECUTION_GUARD_VERIFY)/verification.json" "$(SCOUT_EXECUTION_GUARD_DATA)/verification.json"

scout-execution-guard-audit:
	"$(PYTHON)" -B scripts/scout_actuation_audit.py --study-module $(SCOUT_EXECUTION_GUARD_MODULE) --data "$(SCOUT_EXECUTION_GUARD_DATA)" --out "$(SCOUT_EXECUTION_GUARD_AUDIT)" --registration "$(SCOUT_EXECUTION_GUARD_REGISTRY)" --workers "$(SCOUT_ACTUATION_WORKERS)" --cores "$(SCOUT_ACTUATION_CORES)"
	cp "$(SCOUT_EXECUTION_GUARD_AUDIT)/same_input_check.json" "$(SCOUT_EXECUTION_GUARD_AUDIT)/same_input.jsonl.gz" "$(SCOUT_EXECUTION_GUARD_DATA)/"

scout-execution-guard-report:
	"$(PYTHON)" -B -m experiments.scout_execution_guard.report --data "$(SCOUT_EXECUTION_GUARD_DATA)" --out "$(SCOUT_EXECUTION_GUARD_DATA)/report" --registration "$(SCOUT_EXECUTION_GUARD_REGISTRY)"

scout-execution-guard-publication:
	"$(PYTHON)" -B figure_source/publication/scout_execution_guard.py --data "$(SCOUT_EXECUTION_GUARD_OUT)" --out "$(SCOUT_EXECUTION_GUARD_FIGURES)" --registration "$(SCOUT_EXECUTION_GUARD_REGISTRY)"

.PHONY: certificate-reuse-test certificate-reuse certificate-reuse-report certificate-reuse-audit certificate-reuse-publication

certificate-reuse-test:
	"$(PYTHON)" -B -m unittest tests.test_certificate_reuse_bounds tests.test_certificate_reuse_controller tests.test_certificate_reuse_report tests.test_verified_search tests.test_certificate_reuse_validation tests.test_certificate_reuse_publication tests.test_certificate_reuse_platform

certificate-reuse:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.certificate_reuse.run measure --runtimes "$(CERTIFICATION_RUNTIMES)" --out "$(REUSE_OUT)" --generated "$(REUSE_GENERATED)" $(if $(filter 1,$(REUSE_IDLE_CONFIRMED)),--idle-confirmed)

certificate-reuse-report:
	"$(PYTHON)" -B -m experiments.certificate_reuse.run report --out "$(REUSE_DATA)"

certificate-reuse-audit:
	"$(PYTHON)" -B -m experiments.certificate_reuse.validate --data "$(REUSE_DATA)" --out "$(REUSE_AUDIT)"

certificate-reuse-publication:
	"$(PYTHON)" -B -m experiments.certificate_reuse.publication --data "$(REUSE_DATA)" --out "$(REUSE_FIGURES)"

REUSE_CAMPAIGN ?= experiments/certificate_reuse/rental_retest/evidence
REUSE_PLATFORM_AUDIT ?= build/audit/certificate_reuse_platform.json
.PHONY: certificate-reuse-platform-audit
certificate-reuse-platform-audit:
	"$(PYTHON)" -B -m experiments.certificate_reuse.rental_retest.validate_platform --campaign "$(REUSE_CAMPAIGN)" --out "$(REUSE_PLATFORM_AUDIT)"

# Strict benefit-aware certification; fresh plans/results never replace history.
BUDGET_PLAN ?= rerun/certificate_budget/plan
BUDGET_OUT ?= rerun/certificate_budget/data
BUDGET_DATA ?= $(BUDGET_OUT)
BUDGET_GENERATED ?= $(abspath $(NMPC_ENV))/certificate_budget
BUDGET_RUNTIMES ?= $(CERTIFICATION_RUNTIMES)
BUDGET_FIGURES ?= rerun/certificate_budget/figures
BUDGET_CPU ?= $(NMPC_CPU)
BUDGET_IDLE_CONFIRMED ?= 0
BUDGET_IDLE_NOTE ?= Reserved allocated instance; physical-host isolation unverified
BUDGET_TESTS = tests.test_certificate_budget_search tests.test_certificate_budget_witness tests.test_certificate_budget_run tests.test_certificate_budget_publication
.PHONY: certificate-budget-test certificate-budget-prepare certificate-budget-freeze certificate-budget-measure certificate-budget-report certificate-budget-audit certificate-budget-publication

certificate-budget-test:
	"$(PYTHON)" -B -m unittest $(BUDGET_TESTS)

certificate-budget-prepare:
	"$(PYTHON)" -B -m experiments.certificate_budget.run prepare --out "$(BUDGET_PLAN)"

certificate-budget-freeze:
	"$(PYTHON)" -B -m experiments.certificate_budget.run freeze --out "$(BUDGET_PLAN)"

certificate-budget-measure:
	taskset -c "$(BUDGET_CPU)" "$(PYTHON)" -B -m experiments.certificate_budget.run measure --plan "$(BUDGET_PLAN)" --out "$(BUDGET_OUT)" --runtimes "$(BUDGET_RUNTIMES)" --generated "$(BUDGET_GENERATED)" --passes 6 $(if $(filter 1,$(BUDGET_IDLE_CONFIRMED)),--idle-confirmed) --idle-note "$(BUDGET_IDLE_NOTE)"

certificate-budget-report:
	"$(PYTHON)" -B -m experiments.certificate_budget.run report --out "$(BUDGET_DATA)"

certificate-budget-audit:
	"$(PYTHON)" -B -m experiments.certificate_budget.run audit --out "$(BUDGET_DATA)"

certificate-budget-publication:
	"$(PYTHON)" -B scripts/publish_certificate_budget.py --data "$(BUDGET_DATA)" --out "$(BUDGET_FIGURES)"

# Strict certification in the unchanged delayed nonlinear executor.
LOOP_OUT ?= rerun/certificate_closed_loop
LOOP_DATA ?= $(LOOP_OUT)/data
LOOP_AUDIT ?= $(LOOP_OUT)/audit
LOOP_REPORT ?= $(LOOP_OUT)/report
LOOP_FIGURES ?= $(LOOP_OUT)/figures
LOOP_SUPPLEMENTAL ?= $(LOOP_OUT)/supplemental
LOOP_GENERATED ?= $(abspath $(NMPC_ENV))/certificate_closed_loop
LOOP_RUNTIMES ?= $(CERTIFICATION_RUNTIMES)
LOOP_CPU ?= $(NMPC_CPU)
.PHONY: certificate-loop-test certificate-loop-plan certificate-loop-measure certificate-loop-verify certificate-loop-audit certificate-loop-audit-verify certificate-loop-report certificate-loop-figure

certificate-loop-test:
	"$(PYTHON)" -B -m unittest discover -s tests -p 'test_certificate_closed_loop*.py'

certificate-loop-plan:
	"$(PYTHON)" -B -m experiments.certificate_closed_loop.run plan

certificate-loop-measure:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c "$(LOOP_CPU)" "$(PYTHON)" -B -m experiments.certificate_closed_loop.workflow --data "$(LOOP_DATA)" --generated "$(LOOP_GENERATED)" --runtimes "$(LOOP_RUNTIMES)" --hop "$(HOP_SOURCE)" --supplemental "$(LOOP_SUPPLEMENTAL)"

certificate-loop-verify:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.certificate_closed_loop.supplemental verify --data "$(LOOP_DATA)" --out "$(LOOP_SUPPLEMENTAL)" --hop "$(HOP_SOURCE)"

certificate-loop-audit:
	taskset -c "$(LOOP_CPU)" "$(PYTHON)" -B -m experiments.certificate_closed_loop.audit measure --data "$(LOOP_DATA)/immediate" --out "$(LOOP_AUDIT)" --generated "$(LOOP_GENERATED)/audit" --runtimes "$(LOOP_RUNTIMES)" --hop "$(HOP_SOURCE)" --passes 6

certificate-loop-audit-verify:
	"$(PYTHON)" -B -m experiments.certificate_closed_loop.audit verify --data "$(LOOP_DATA)/immediate" --out "$(LOOP_AUDIT)" --hop "$(HOP_SOURCE)"

certificate-loop-report:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.certificate_closed_loop.report --data "$(LOOP_DATA)" --identity-audit "$(LOOP_AUDIT)" --out "$(LOOP_REPORT)" --hop "$(HOP_SOURCE)" --supplemental-validation "$(LOOP_SUPPLEMENTAL)"

certificate-loop-figure:
	"$(PYTHON)" -B -m experiments.certificate_closed_loop.figure --report "$(LOOP_REPORT)" --out "$(LOOP_FIGURES)"

# Frozen strict latency retest: complete requests and actual 5 ms installation.
STRICT_OUT ?= rerun/strict_latency
STRICT_DATA ?= $(STRICT_OUT)/data
STRICT_AUDIT ?= $(STRICT_OUT)/audit
STRICT_REPORT ?= $(STRICT_OUT)/report
STRICT_FIGURES ?= $(STRICT_OUT)/figures
STRICT_SUPPLEMENTAL ?= $(STRICT_OUT)/supplemental
STRICT_GENERATED ?= $(abspath $(NMPC_ENV))/strict_latency
STRICT_RUNTIMES ?= $(CERTIFICATION_RUNTIMES)
STRICT_CPU ?= $(NMPC_CPU)
.PHONY: strict-latency-test strict-latency-plan strict-latency-measure strict-latency-verify strict-latency-audit strict-latency-audit-verify strict-latency-report strict-latency-figure

strict-latency-test:
	"$(PYTHON)" -B -m unittest discover -s tests -p 'test_strict_latency*.py'

strict-latency-plan:
	"$(PYTHON)" -B -m experiments.strict_latency.run plan

strict-latency-measure:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c "$(STRICT_CPU)" "$(PYTHON)" -B -m experiments.strict_latency.workflow --data "$(STRICT_DATA)" --generated "$(STRICT_GENERATED)" --runtimes "$(STRICT_RUNTIMES)" --hop "$(HOP_SOURCE)" --supplemental "$(STRICT_SUPPLEMENTAL)"

strict-latency-verify:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.strict_latency.supplemental verify --data "$(STRICT_DATA)" --out "$(STRICT_SUPPLEMENTAL)" --hop "$(HOP_SOURCE)"

strict-latency-audit:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c "$(STRICT_CPU)" "$(PYTHON)" -B -m experiments.strict_latency.audit measure --data "$(STRICT_DATA)/immediate" --out "$(STRICT_AUDIT)" --generated "$(STRICT_GENERATED)/audit" --runtimes "$(STRICT_RUNTIMES)" --hop "$(HOP_SOURCE)" --passes 6

strict-latency-audit-verify:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.strict_latency.audit verify --data "$(STRICT_DATA)/immediate" --out "$(STRICT_AUDIT)" --hop "$(HOP_SOURCE)"

strict-latency-report:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.strict_latency.report --data "$(STRICT_DATA)" --identity-audit "$(STRICT_AUDIT)" --out "$(STRICT_REPORT)" --hop "$(HOP_SOURCE)" --supplemental-validation "$(STRICT_SUPPLEMENTAL)"

strict-latency-figure:
	"$(PYTHON)" -B -m experiments.strict_latency.figure --report "$(STRICT_REPORT)" --out "$(STRICT_FIGURES)"

.PHONY: certification certification-test certification-report certification-figure certification-audit

certification-test:
	"$(PYTHON)" -B -m unittest tests.test_verified_interval_bounds tests.test_verified_search tests.test_verified_report

certification:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.numerical_certification.run measure --runtimes "$(CERTIFICATION_RUNTIMES)" --out "$(CERTIFICATION_OUT)" --generated "$(CERTIFICATION_GENERATED)"

certification-report:
	"$(PYTHON)" -B -m experiments.numerical_certification.run report --out "$(CERTIFICATION_DATA)"

certification-figure:
	"$(PYTHON)" -B -m experiments.numerical_certification.figure --data "$(CERTIFICATION_DATA)" --out "$(CERTIFICATION_FIGURES)"

certification-audit:
	"$(PYTHON)" -B -m experiments.numerical_certification.validate_work --data "$(CERTIFICATION_DATA)" --out "$(CERTIFICATION_AUDIT)"

.PHONY: fixed-nmpc-bootstrap fixed-nmpc fixed-nmpc-check
NLSCREEN_OUT ?= rerun/nonlinear_screen
NLSCREEN_DATA ?= experiments/nonlinear_screen/data
NLSCREEN_GENERATED ?= $(abspath $(NMPC_ENV))/nonlinear_screen
NLSCREEN_AUDIT ?= build/audit/nonlinear_screen
.PHONY: nonlinear-screen nonlinear-screen-check
REFINE_OUT ?= rerun/refinement_frontier
REFINE_DATA ?= experiments/refinement_frontier/data
REFINE_GENERATED ?= $(abspath $(NMPC_ENV))/refinement_frontier
REFINE_AUDIT ?= build/audit/refinement_frontier
.PHONY: refinement-frontier refinement-frontier-check
POLICY_OUT ?= rerun/horizon_policy
POLICY_DATA ?= experiments/horizon_policy/data
POLICY_GENERATED ?= $(abspath $(NMPC_ENV))/horizon_policy
POLICY_AUDIT ?= build/audit/horizon_policy
.PHONY: horizon-policy horizon-policy-check
LATENCY_OUT ?= rerun/tail_latency
LATENCY_DATA ?= experiments/tail_latency/data
LATENCY_GENERATED ?= $(abspath $(NMPC_ENV))/tail_latency
LATENCY_AUDIT ?= build/audit/tail_latency
.PHONY: tail-latency tail-latency-check
RUNTIME_TAIL_OUT ?= rerun/runtime_tail
RUNTIME_TAIL_DATA ?= experiments/runtime_tail/data
RUNTIME_TAIL_GENERATED ?= $(abspath $(NMPC_ENV))/runtime_tail
RUNTIME_TAIL_AUDIT ?= build/audit/runtime_tail
.PHONY: runtime-tail runtime-tail-check
EXECUTION_TAIL_OUT ?= rerun/execution_tail
EXECUTION_TAIL_DATA ?= experiments/execution_tail/data
EXECUTION_TAIL_GENERATED ?= $(abspath $(NMPC_ENV))/execution_tail
EXECUTION_TAIL_AUDIT ?= build/audit/execution_tail
EXECUTION_ORDER_OUT ?= rerun/execution_tail_order
EXECUTION_ORDER_DATA ?= $(EXECUTION_TAIL_DATA)/order_confirmation
.PHONY: execution-tail execution-tail-check execution-order-confirmation execution-order-check
FIRST_TICK_OUT ?= rerun/first_tick
FIRST_TICK_DATA ?= experiments/first_tick/data
FIRST_TICK_GENERATED ?= $(abspath $(NMPC_ENV))/first_tick
FIRST_TICK_AUDIT ?= build/audit/first_tick
FIRST_TICK_EXTRA_TESTS ?= tests.test_first_tick_bounds tests.test_first_tick_backend tests.test_first_tick_controller
.PHONY: first-tick first-tick-check
REFINEMENT_LATENCY_OUT ?= rerun/refinement_latency
REFINEMENT_LATENCY_DATA ?= experiments/refinement_latency/data
REFINEMENT_LATENCY_GENERATED ?= $(abspath $(NMPC_ENV))/refinement_latency
REFINEMENT_LATENCY_AUDIT ?= build/audit/refinement_latency
REFINEMENT_LATENCY_EXTRA_TESTS ?= tests.test_refinement_latency_backend tests.test_refinement_latency_controller
.PHONY: refinement-latency refinement-latency-check
DISPATCH_LATENCY_OUT ?= rerun/dispatch_latency
DISPATCH_LATENCY_DATA ?= experiments/dispatch_latency/data
DISPATCH_LATENCY_GENERATED ?= $(abspath $(NMPC_ENV))/dispatch_latency
DISPATCH_LATENCY_AUDIT ?= build/audit/dispatch_latency
DISPATCH_LATENCY_RUNTIME ?= build/dispatch_runtime
DISPATCH_LATENCY_ACTIVATE = $(NMPC_ACTIVATE) && . "$(abspath $(DISPATCH_LATENCY_RUNTIME))/activate.sh"
DISPATCH_LATENCY_TESTS ?= tests.test_dispatch_latency_campaign tests.test_dispatch_latency_policy tests.test_dispatch_latency_runtime tests.test_dispatch_latency_backend tests.test_dispatch_latency_controller tests.test_dispatch_latency_bounds tests.test_dispatch_latency_probe
.PHONY: dispatch-latency-bootstrap dispatch-latency dispatch-latency-check
SHARED_FACE_OUT ?= rerun/shared_face
SHARED_FACE_DATA ?= experiments/shared_face/data
SHARED_FACE_GENERATED ?= $(abspath $(NMPC_ENV))/shared_face
SHARED_FACE_AUDIT ?= build/audit/shared_face
SHARED_FACE_RUNTIME ?= $(DISPATCH_LATENCY_RUNTIME)
SHARED_FACE_ACTIVATE = $(NMPC_ACTIVATE) && . "$(abspath $(SHARED_FACE_RUNTIME))/activate.sh"
SHARED_FACE_TESTS ?= tests.test_shared_face_campaign tests.test_shared_face_policy tests.test_shared_face_prototype
.PHONY: shared-face-bootstrap shared-face shared-face-check
CPU_LATENCY_OUT ?= rerun/cpu_latency
CPU_LATENCY_DATA ?= experiments/cpu_latency/data
CPU_LATENCY_PROFILE_OUT ?= $(CPU_LATENCY_OUT)_runtime_profile
CPU_LATENCY_PROFILE ?= $(CPU_LATENCY_DATA)_runtime_profile
CPU_LATENCY_GENERATED ?= $(abspath $(NMPC_ENV))/cpu_latency
CPU_LATENCY_AUDIT ?= build/audit/cpu_latency
CPU_LATENCY_RESERVATION_JOURNAL ?=
CPU_LATENCY_TESTS ?= tests.test_cpu_latency_protocol tests.test_cpu_latency_reservation tests.test_cpu_latency_user_reservation
.PHONY: cpu-latency-plan cpu-latency cpu-latency-check
ALGORITHM_LATENCY_OUT ?= rerun/algorithm_latency
ALGORITHM_LATENCY_DATA ?= experiments/algorithm_latency/data
ALGORITHM_LATENCY_PROFILE_OUT ?= $(ALGORITHM_LATENCY_OUT)_runtime_profile
ALGORITHM_LATENCY_PROFILE ?= $(ALGORITHM_LATENCY_DATA)_runtime_profile
ALGORITHM_LATENCY_GENERATED ?= $(abspath $(NMPC_ENV))/algorithm_latency
ALGORITHM_LATENCY_AUDIT ?= build/audit/algorithm_latency
ALGORITHM_LATENCY_SELECTION ?= experiments/algorithm_latency/engineering/selection/selection.json
ALGORITHM_LATENCY_RESERVATION_JOURNAL ?=
ALGORITHM_LATENCY_TESTS ?= tests.test_algorithm_controller tests.test_algorithm_nominal_tail tests.test_algorithm_sqp_seed tests.test_algorithm_latency_search_schedule tests.test_algorithm_probe tests.test_algorithm_development tests.test_algorithm_latency_campaign tests.test_algorithm_latency_selection tests.test_algorithm_latency_resource tests.test_algorithm_publication tests.test_algorithm_figure tests.test_algorithm_nonlinear_costate tests.test_costate_variants tests.test_costate_mechanism tests.test_algorithm_development_replay tests.test_algorithm_diagnose tests.test_causal_pilot tests.test_causal_controller tests.test_causal_native_probe tests.test_costate_development tests.test_algorithm_development_figure tests.test_causal_timing
ALGORITHM_MECHANISM_FIXTURES ?= experiments/algorithm_latency/engineering/initial_grid/probe
ALGORITHM_MECHANISM_OUT ?= rerun/costate_mechanism
ALGORITHM_MECHANISM_GENERATED ?= $(abspath $(NMPC_ENV))/costate_mechanism
ALGORITHM_LATENCY_ACTIVATE = $(SHARED_FACE_ACTIVATE) && export ALGORITHM_LATENCY_WORKER_RUNTIMES="$(abspath $(SHARED_FACE_RUNTIME))/worker_runtimes.json" ALGORITHM_LATENCY_SELECTION="$(abspath $(ALGORITHM_LATENCY_SELECTION))"
.PHONY: algorithm-latency-plan algorithm-latency algorithm-latency-check algorithm-latency-mechanism
WARM_OUT ?= rerun/orbital_warm
WARM_CPU ?=
WARM_ALLOCATION ?=
WARM = env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.orbital_warm.run
WARM_INPUTS = experiments/orbital_fast/data/immediate experiments/orbital_fast/data/dispatch
NONLINEAR_OUT ?= rerun/nonlinear_onepass
NONLINEAR_AUDIT ?= $(AUDIT)/nonlinear-onepass
NONLINEAR_CPU ?=
NONLINEAR_ALLOCATION ?=
NONLINEAR = env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$(PYTHON)" -B -m experiments.nonlinear_onepass
.PHONY: orbital-warm orbital-warm-check nonlinear-baseline nonlinear-baseline-check prepare-hop
ORBITAL_PREFIX_OUT ?= rerun/orbital_prefix
ORBITAL_PREFIX_DATA := experiments/orbital_fast/data
ORBITAL_PREFIX_CPU ?=
ORBITAL_PREFIX_ALLOCATION ?=
ORBITAL_PREFIX_WORKERS ?= 4
ORBITAL_PREFIX = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.orbital_fast
ORBITAL_PREFIX_PIN = $(if $(ORBITAL_PREFIX_CPU),taskset -c "$(ORBITAL_PREFIX_CPU)")
.PHONY: orbital-prefix orbital-prefix-check
ORBITAL_OUT ?= rerun/orbital
ORBITAL_DATA := experiments/atcs_orbital/data
ORBITAL_CPU ?=
ORBITAL_ALLOCATION ?=
ORBITAL = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.atcs_orbital
ORBITAL_PIN = $(if $(ORBITAL_CPU),taskset -c "$(ORBITAL_CPU)")
.PHONY: orbital orbital-check
LATERAL_OUT ?= rerun/lateral_quad
LATERAL_DATA := experiments/lateral_quad/data
LATERAL_CPU ?= 23
LATERAL_ALLOCATION ?=
LATERAL_WORKERS ?= 4
LATERAL = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.lateral_quad
.PHONY: lateral-quad lateral-quad-check

CROSS_OUT ?= rerun/cross_task
CROSS_DATA := experiments/cross_task/data
CROSS = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.cross_task
CROSS_CPU ?=
CROSS_ALLOCATION ?=
CROSS_WORKERS ?= 4
.PHONY: cross-task cross-task-check

ATCS_OUT ?= rerun/atcs_quad
ATCS_DATA := experiments/atcs_quad/data
ATCS_RECOVERY_OUT ?= rerun/atcs_recovery
ATCS_RECOVERY_DATA := experiments/atcs_recovery/data/soar
ATCS_RECOVERY = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(PYTHON)" -B -m experiments.atcs_recovery
ATCS_ALLOCATION ?=
ATCS_CPU ?=
.PHONY: atcs-recovery atcs-recovery-check
ATCS_RUN = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$(PYTHON)" -B -m experiments.atcs_quad
ROTOR_DEADLINE := experiments/rotor_deadline
ROTOR_DEADLINE_OUT ?= rerun/rotor_deadline
DEADLINE_MODULE = "$(PYTHON)" -B -m experiments.rotor_deadline
HOVER_DEADLINE := experiments/rotor_deadline_feedback
HOVER_DEADLINE_OUT ?= rerun/rotor_deadline_feedback
HOVER_MODULE = "$(PYTHON)" -B -m experiments.rotor_deadline_feedback
REPLAY_JOBS ?= 2
ROTORTAIL := experiments/rotor_tail
ROTORTAIL_OUT ?= rerun/rotor_tail
ROTORTAIL_MODULE = "$(PYTHON)" -B -m experiments.rotor_tail
PERSSON := experiments/persson_ldl
PERSSON_OUT ?= rerun/persson_ldl
PERSSON_MODULE = "$(PYTHON)" -B -m experiments.persson_ldl
LATEXMK ?= latexmk
PALETTE ?= mist
REVIEW_OUT ?= rerun/reviewer
ADAPTIVE_OUT ?= rerun/adaptive_reach
RECOVERY_OUT ?= rerun/scout_recovery
RECOVERY := experiments/scout_recovery
SCREEN := experiments/scout_screen
SCREEN_OUT ?= rerun/scout_screen
TURN := experiments/scout_turn
TURN_OUT ?= rerun/scout_turn
REFINE := experiments/scout_refine
REFINE_OUT ?= rerun/scout_refine
SETTLE := experiments/scout_settle
SETTLE_OUT ?= rerun/scout_settle
SETTLE_COHORTS := heldout repeat_data diagnostic
SETTLE_MODULE = "$(PYTHON)" -B -m experiments.scout_settle
FLIGHT_AFFINE := experiments/flight_affine
FLIGHT_AFFINE_OUT ?= rerun/flight_affine
TAIL := experiments/scout_tail
TAIL_OUT ?= rerun/scout_tail
ROTOR_REUSE := experiments/rotor_reuse
ROTOR_REUSE_OUT ?= rerun/rotor_reuse
FEEDBACK := experiments/rotor_feedback
FEEDBACK_OUT ?= rerun/rotor_feedback
HOP_SOURCE ?= build/reviewer-dependencies/hop
SCOUT_MODEL ?= build/reviewer-dependencies/scout/plant

BUILD := build
AUDIT := $(BUILD)/audit
SETTLE_AUDIT := $(AUDIT)/scout_settle
QUAD := experiments/bounded_quad
DOCK := experiments/deadline_docking
SCOUT := experiments/scout_mujoco
CAPTURE := experiments/docking_capture_v4
REVERSAL := experiments/capture_drift_reversal
PERF3 := experiments/solver_performance_v3
PERF2 := experiments/solver_performance_v2
PERF := experiments/solver_performance
QUAD_INPUTS := protocol.json runs.jsonl trajectories.csv unbounded_reference.csv
DOCK_INPUTS := episodes.jsonl.gz instant.jsonl.gz

.PHONY: help paper figures audit reproduce theory reach reach-check adaptive adaptive-loop adaptive-check adaptive-replay
.PHONY: recovery recovery-loop recovery-check recovery-replay
.PHONY: screen screen-loop screen-check screen-replay
.PHONY: turn turn-check turn-replay
.PHONY: refine refine-check refine-replay refine-repeat
.PHONY: settle settle-check settle-replay flight-affine flight-affine-check

.PHONY: scout-tail scout-tail-check rotor-reuse rotor-reuse-check rotor-feedback rotor-feedback-check

.PHONY: rotor-deadline rotor-deadline-check hover-deadline hover-deadline-check
.PHONY: persson-build persson persson-check rotor-tail rotor-tail-check rotor-tail-repeat

.PHONY: atcs-quad atcs-quad-check

help:
	@printf '%s\n' \
	  'make certificate-reuse-test / certificate-reuse / certificate-reuse-report / certificate-reuse-audit / certificate-reuse-publication  Test, retime and publish strict verifier reuse; measure requires explicit idle confirmation.' \
	  'make certification-test / certification / certification-report / certification-audit / certification-figure  Test, measure and audit verified numerical screening.' \
	  'make execution-tail / execution-tail-check  Retest certificate work and measured execution cost / verify all records.' \
	  'make runtime-tail / runtime-tail-check  Retest native ownership and array recovery / audit all controls and extreme latencies.' \
	  'make tail-latency / tail-latency-check  Repeat same-input tails and delayed hover / verify full motor queues and archived results.' \
	  'make fixed-nmpc-bootstrap / fixed-nmpc / fixed-nmpc-check  Build pinned NMPC dependencies / run all four arms / replay and compare archived outputs.' \
	  'make orbital-warm / orbital-warm-check  Measure cold/warm ATCS and PACES on fixed inputs / verify complete queues.' \
	  'make nonlinear-baseline / nonlinear-baseline-check  Compare HOP, nonlinear OnePass and PACES / replay all controls.' \
	  'make reproduce Run both closed-loop simulations and write fresh comparison metrics to REVIEW_OUT.' \
	  'make orbital-prefix / orbital-prefix-check  Retime stronger orbital prefix certificates / audit all command sequences.' \
	  'make orbital / orbital-check  Retime original orbital ATCS / replay and audit entire acceleration queues.' \
	  'make lateral-quad / lateral-quad-check  Retime lateral flight / replay and compare complete motor queues.' \
	  'make cross-task / cross-task-check  Retime held-out rotor and arm tasks / verify trajectories and horizon decisions.' \
	  'make atcs-recovery / atcs-recovery-check  Time on a reserved workstation / replay and audit the five controls.' \
	  'make atcs-quad / atcs-quad-check  Measure the simulated ATCS comparison / replay and verify its archive.' \
	  'make paper    Compile main.tex into build/manuscript/main.pdf using latexmk.' \
	  'make platform-overview  Assemble the four-platform Figure 1 as PDF and PNG.' \
	  'make figures  Redraw the recorded scientific figures into build/figures/.' \
	  'make theory   Check the certificate, tie cases, and stage savings against independent oracles.' \
	  'make reach    Time the constrained robot searches and run the multi-step reach ablations.' \
	  'make reach-check  Recheck the archived bounds, decisions and robot reach intervals.' \
	  'make adaptive       Time the five searches on the 84 held-out inputs and redraw the figure.' \
	  'make adaptive-loop  Run and replay 64 deadline-coupled episodes using SCOUT_MODEL.' \
	  'make adaptive-check Check the frozen inputs, cache and published fixed-input statistics.' \
	  'make adaptive-replay  Verify the published Scout episodes and sampled input routes on SCOUT_MODEL.' \
	  'make recovery       Rerun the paired Scout recovery audit and three exact horizon certificates.' \
	  'make recovery-loop  Measure 96 delayed docking episodes, replay them and generate the recovery figure and table.' \
	  'make recovery-check  Test the planner and verify the archived queues, table and horizon certificates.' \
	  'make recovery-replay Verify the 96 recorded episodes on SCOUT_MODEL.' \
	  'make screen / screen-loop   Re-time 237 paired inputs / 144 independently driven Scout docking episodes.' \
	  'make screen-check / screen-replay   Verify screening decisions, horizon certificates / archived physics.' \
	  'make turn / turn-check / turn-replay   Measure, summarize or replay the four Scout turning controllers.' \
	  'make refine / refine-check / refine-replay   Re-time and check the Scout preview and dual-bank ablations.' \
	  'make refine-repeat   Re-time the two selected Scout configurations on the same starts, in reverse order.' \
	  'make settle    Measure Scout search and closed-loop ablations, replay each cohort, and generate the table and figure.' \
	  'make scout-tail / scout-tail-check           Measure Scout capture latency / replay and audit the archive.' \
	  'make rotor-deadline / rotor-deadline-check   Measure or verify the 50 ms complete motor dispatch study.' \
	  'make hover-deadline / hover-deadline-check   Run delayed nonlinear hover or replay all queues and horizons.' \
	  'make rotor-tail / rotor-tail-check   Measure or verify certified horizon windows on demanding rotor inputs.' \
	  'make persson / persson-check   Build and measure the author recursive LDL solver / verify the archived comparison.' \
	  'make rotor-reuse / rotor-reuse-check         Measure rotor solver reuse / verify decisions and physical queues.' \
	  'make rotor-feedback / rotor-feedback-check   Run delayed nonlinear hover / replay the accepted command queues.' \
	  'make settle-check / settle-replay    Verify archived Scout search and statistics / replay the complete physics logs.' \
	  'make flight-affine / flight-affine-check    Measure the flight envelope search / verify its archived decisions and bounds.' \
	  'make audit    Test budgeted search, replay flight and docking logs, and compare archived results.' \
	  'Set PYTHON to your Python interpreter or PALETTE to mist, silver, or celadon.'

reproduce:
	"$(PYTHON)" -B scripts/reproduce_paces.py --out "$(REVIEW_OUT)"

# Both helpers take the archive root followed by the destination root.
# Repeat replay and reporting are bound to the matching primary archive.
define replay-settle-cohorts
set -e; for cohort in $(SETTLE_COHORTS); do \
  $(SETTLE_MODULE).run verify --model "$(SCOUT_MODEL)" --data "$(1)/$$cohort" \
    --out "$(2)/$$cohort" --primary "$(1)/heldout"; \
  $(SETTLE_MODULE).settling --model "$(SCOUT_MODEL)" --data "$(1)/$$cohort" \
    --out "$(2)/$$cohort" --primary "$(1)/heldout"; \
done
endef

define report-settle-cohorts
$(SETTLE_MODULE).results --data "$(1)/heldout" --out "$(2)/heldout" --table "$(2)/table.tex"
set -e; for cohort in heldout repeat_data; do \
  $(SETTLE_MODULE).paired_settling --data "$(1)/$$cohort" --out "$(2)/$$cohort"; \
done
set -e; for cohort in repeat_data diagnostic; do \
  $(SETTLE_MODULE).results --data "$(1)/$$cohort" --out "$(2)/$$cohort" --primary "$(1)/heldout"; \
done
endef

settle:
	$(SETTLE_MODULE).fixed measure --out "$(SETTLE_OUT)/fixed_data"
	$(SETTLE_MODULE).run measure --cohort heldout --model "$(SCOUT_MODEL)" --out "$(SETTLE_OUT)/heldout"
	$(SETTLE_MODULE).run measure --cohort repeat --model "$(SCOUT_MODEL)" --out "$(SETTLE_OUT)/repeat_data" --primary "$(SETTLE_OUT)/heldout"
	$(SETTLE_MODULE).run measure --cohort diagnostic --model "$(SCOUT_MODEL)" --out "$(SETTLE_OUT)/diagnostic"
	$(SETTLE_MODULE).fixed verify --data "$(SETTLE_OUT)/fixed_data" --out "$(SETTLE_OUT)/fixed_data"
	$(call replay-settle-cohorts,$(SETTLE_OUT),$(SETTLE_OUT))
	$(SETTLE_MODULE).run compare --data "$(SETTLE_OUT)/heldout" --out "$(SETTLE_OUT)/heldout"
	$(SETTLE_MODULE).oracle --data "$(SETTLE_OUT)/heldout" --out "$(SETTLE_OUT)/heldout"
	$(call report-settle-cohorts,$(SETTLE_OUT),$(SETTLE_OUT))
	$(SETTLE_MODULE).figure --data "$(SETTLE_OUT)/heldout" --out "$(SETTLE_OUT)/scout_settle.pdf"

settle-check:
	"$(PYTHON)" -B -m unittest $(patsubst %.py,%,$(subst /,.,$(wildcard $(SETTLE)/test_*.py)))
	$(SETTLE_MODULE).fixed verify --data "$(SETTLE)/fixed_data" --out "$(SETTLE_AUDIT)/fixed_data"
	cmp "$(SETTLE_AUDIT)/fixed_data/summary.csv" "$(SETTLE)/fixed_data/summary.csv"
	$(SETTLE_MODULE).run compare --data "$(SETTLE)/heldout" --out "$(SETTLE_AUDIT)/heldout"
	$(SETTLE_MODULE).oracle --data "$(SETTLE)/heldout" --out "$(SETTLE_AUDIT)/heldout"
	set -e; for name in same_state.csv same_state.json oracle_requests.csv oracle_horizons.csv oracle.json; do \
	  cmp "$(SETTLE_AUDIT)/heldout/$$name" "$(SETTLE)/heldout/$$name"; \
	done
	$(call report-settle-cohorts,$(SETTLE),$(SETTLE_AUDIT))
	set -e; for cohort in $(SETTLE_COHORTS); do \
	  for name in aggregate.csv paired_contrasts.csv phase_timing.csv; do \
	    cmp "$(SETTLE_AUDIT)/$$cohort/$$name" "$(SETTLE)/$$cohort/$$name"; \
	  done; \
	done
	set -e; for cohort in heldout repeat_data; do \
	  cmp "$(SETTLE_AUDIT)/$$cohort/paired_settling.csv" "$(SETTLE)/$$cohort/paired_settling.csv"; \
	done
	cmp "$(SETTLE_AUDIT)/table.tex" sections/scout_settle_table.tex

settle-replay:
	$(call replay-settle-cohorts,$(SETTLE),$(SETTLE_AUDIT))
	set -e; for cohort in $(SETTLE_COHORTS); do \
	  for name in per_episode.csv settling.csv verification.json settling_check.json; do \
	    cmp "$(SETTLE_AUDIT)/$$cohort/$$name" "$(SETTLE)/$$cohort/$$name"; \
	  done; \
	done
	set -e; for name in summary.csv paired.csv; do \
	  cmp "$(SETTLE_AUDIT)/repeat_data/$$name" "$(SETTLE)/repeat_data/$$name"; \
	done

scout-tail:
	"$(PYTHON)" -B -m experiments.scout_tail.run measure --model "$(SCOUT_MODEL)" --out "$(TAIL_OUT)"
	"$(PYTHON)" -B -m experiments.scout_tail.run verify --model "$(SCOUT_MODEL)" --data "$(TAIL_OUT)" --out "$(TAIL_OUT)"
	"$(PYTHON)" -B -m experiments.scout_tail.oracle --data "$(TAIL_OUT)" --out "$(TAIL_OUT)"
	"$(PYTHON)" -B -m experiments.scout_tail.figure --data "$(TAIL_OUT)" --out "$(TAIL_OUT)/scout_tail.pdf"

scout-tail-check:
	"$(PYTHON)" -B -m unittest experiments.scout_tail.test_planner
	"$(PYTHON)" -B -m experiments.scout_tail.run verify --model "$(SCOUT_MODEL)" --data "$(TAIL)/data" --out "$(AUDIT)/scout_tail"
	"$(PYTHON)" -B -m experiments.scout_tail.oracle --data "$(TAIL)/data" --out "$(AUDIT)/scout_tail"
	set -e; for f in summary.csv by_phase.csv paired.csv verification.json oracle.json oracle_work.csv oracle_requests.csv oracle_horizons.csv; do cmp "$(AUDIT)/scout_tail/$$f" "$(TAIL)/data/$$f"; done

rotor-deadline: persson-build
	$(DEADLINE_MODULE).bench measure --out "$(ROTOR_DEADLINE_OUT)/data"
	$(DEADLINE_MODULE).bench measure --primary "$(ROTOR_DEADLINE_OUT)/data" --out "$(ROTOR_DEADLINE_OUT)/repeat_data"
	$(DEADLINE_MODULE).independent generate --out "$(ROTOR_DEADLINE_OUT)/reference"
	$(DEADLINE_MODULE).independent compare --data "$(ROTOR_DEADLINE_OUT)/data" --reference "$(ROTOR_DEADLINE_OUT)/reference" --out "$(ROTOR_DEADLINE_OUT)/data"
	$(DEADLINE_MODULE).paper_table --data "$(ROTOR_DEADLINE_OUT)/data" --out "$(ROTOR_DEADLINE_OUT)/table.tex"
	$(DEADLINE_MODULE).figure --data "$(ROTOR_DEADLINE_OUT)/data" --repeat "$(ROTOR_DEADLINE_OUT)/repeat_data" --out "$(ROTOR_DEADLINE_OUT)/rotor_deadline.pdf"

rotor-deadline-check: persson-build
	"$(PYTHON)" -B -m unittest experiments.rotor_deadline.test_planner
	$(DEADLINE_MODULE).bench verify --data "$(ROTOR_DEADLINE)/data" --out "$(AUDIT)/rotor_deadline/data"
	$(DEADLINE_MODULE).bench verify --data "$(ROTOR_DEADLINE)/repeat_data" --primary "$(ROTOR_DEADLINE)/data" --out "$(AUDIT)/rotor_deadline/repeat_data"
	$(DEADLINE_MODULE).independent generate --out "$(AUDIT)/rotor_deadline/reference"
	$(DEADLINE_MODULE).independent check-reference --published "$(ROTOR_DEADLINE)/reference" --regenerated "$(AUDIT)/rotor_deadline/reference" --out "$(AUDIT)/rotor_deadline/reference_comparison"
	$(DEADLINE_MODULE).independent compare --data "$(ROTOR_DEADLINE)/data" --reference "$(ROTOR_DEADLINE)/reference" --out "$(AUDIT)/rotor_deadline/data"
	$(DEADLINE_MODULE).paper_table --data "$(AUDIT)/rotor_deadline/data" --out "$(AUDIT)/rotor_deadline/table.tex"
	set -e; for cohort in data repeat_data; do for f in summary.csv by_order.csv paired.csv requests_audit.csv audit.json; do cmp "$(AUDIT)/rotor_deadline/$$cohort/$$f" "$(ROTOR_DEADLINE)/$$cohort/$$f"; done; done
	set -e; for f in independent_summary.csv independent_requests.csv; do cmp "$(AUDIT)/rotor_deadline/data/$$f" "$(ROTOR_DEADLINE)/data/$$f"; done
	cmp "$(AUDIT)/rotor_deadline/table.tex" sections/rotor_deadline_table.tex

hover-deadline: persson-build
	$(HOVER_MODULE).run measure --hop "$(HOP_SOURCE)" --out "$(HOVER_DEADLINE_OUT)"
	$(HOVER_MODULE).run verify --hop "$(HOP_SOURCE)" --data "$(HOVER_DEADLINE_OUT)" --out "$(HOVER_DEADLINE_OUT)"
	$(HOVER_MODULE).same_state --data "$(HOVER_DEADLINE_OUT)" --out "$(HOVER_DEADLINE_OUT)" --jobs "$(REPLAY_JOBS)"
	$(HOVER_MODULE).figure --data "$(HOVER_DEADLINE_OUT)" --out "$(HOVER_DEADLINE_OUT)/nonlinear_hover.pdf"
	$(HOVER_MODULE).paper_figure --data "$(HOVER_DEADLINE_OUT)" --out "$(HOVER_DEADLINE_OUT)/hover_outcomes.pdf"

hover-deadline-check: persson-build
	"$(PYTHON)" -B -m unittest experiments.rotor_deadline_feedback.test_feedback
	$(HOVER_MODULE).run verify --hop "$(HOP_SOURCE)" --data "$(HOVER_DEADLINE)/data" --out "$(AUDIT)/rotor_deadline_feedback"
	$(HOVER_MODULE).same_state --data "$(HOVER_DEADLINE)/data" --out "$(AUDIT)/rotor_deadline_feedback" --jobs "$(REPLAY_JOBS)" --expected "$(HOVER_DEADLINE)/data"
	set -e; for f in summary.csv per_episode.csv paired.csv audit.json; do cmp "$(AUDIT)/rotor_deadline_feedback/$$f" "$(HOVER_DEADLINE)/data/$$f"; done

rotor-tail: persson-build
	$(ROTORTAIL_MODULE).bench measure --out "$(ROTORTAIL_OUT)/data"
	$(ROTORTAIL_MODULE).bench verify --data "$(ROTORTAIL_OUT)/data" --out "$(ROTORTAIL_OUT)/data"
	$(ROTORTAIL_MODULE).independent generate --out "$(ROTORTAIL_OUT)/reference"
	$(ROTORTAIL_MODULE).independent compare --data "$(ROTORTAIL_OUT)/data" --reference "$(ROTORTAIL_OUT)/reference" --out "$(ROTORTAIL_OUT)/data"
	$(ROTORTAIL_MODULE).figure --data "$(ROTORTAIL_OUT)/data" --out "$(ROTORTAIL_OUT)/rotor_tail.pdf"
	$(ROTORTAIL_MODULE).table --data "$(ROTORTAIL_OUT)/data" --out "$(ROTORTAIL_OUT)/table.tex"
	$(ROTORTAIL_MODULE).work_figure --data "$(ROTORTAIL_OUT)/data" --out "$(ROTORTAIL_OUT)/rotor_tail_work.pdf"

rotor-tail-repeat: persson-build
	$(ROTORTAIL_MODULE).repeat measure --primary "$(ROTORTAIL)/data" --out "$(ROTORTAIL_OUT)/repeat_data"
	$(ROTORTAIL_MODULE).repeat verify --primary "$(ROTORTAIL)/data" --data "$(ROTORTAIL_OUT)/repeat_data" --out "$(ROTORTAIL_OUT)/repeat_data"

rotor-tail-check: persson-build
	"$(PYTHON)" -B -m unittest experiments.rotor_tail.test_bench experiments.rotor_tail.test_bounds experiments.rotor_tail.test_window
	$(ROTORTAIL_MODULE).diagnose --out "$(AUDIT)/rotor_tail/development"
	$(ROTORTAIL_MODULE).wrench_relaxation --out "$(AUDIT)/rotor_tail/development"
	$(ROTORTAIL_MODULE).bench verify --data "$(ROTORTAIL)/data" --out "$(AUDIT)/rotor_tail/data"
	$(ROTORTAIL_MODULE).independent generate --out "$(AUDIT)/rotor_tail/reference"
	$(ROTORTAIL_MODULE).independent check-reference --published "$(ROTORTAIL)/reference" --regenerated "$(AUDIT)/rotor_tail/reference" --out "$(AUDIT)/rotor_tail/reference_comparison"
	$(ROTORTAIL_MODULE).independent compare --data "$(ROTORTAIL)/data" --reference "$(ROTORTAIL)/reference" --out "$(AUDIT)/rotor_tail/data"
	$(ROTORTAIL_MODULE).table --data "$(AUDIT)/rotor_tail/data" --out "$(AUDIT)/rotor_tail/table.tex"
	set -e; for f in summary.csv paired.csv by_order.csv requests_audit.csv audit.json independent_requests.csv independent_summary.csv independent_floors.csv; do cmp "$(AUDIT)/rotor_tail/data/$$f" "$(ROTORTAIL)/data/$$f"; done
	cmp "$(AUDIT)/rotor_tail/table.tex" sections/rotor_tail_table.tex
	$(ROTORTAIL_MODULE).repeat verify --primary "$(ROTORTAIL)/data" --data "$(ROTORTAIL)/repeat_data" --out "$(AUDIT)/rotor_tail/repeat_data"
	set -e; for f in summary.csv by_order.csv checks.csv audit.json; do cmp "$(AUDIT)/rotor_tail/repeat_data/$$f" "$(ROTORTAIL)/repeat_data/$$f"; done

persson-build:
	$(PERSSON_MODULE).native.build $(if $(PERSSON_SOURCE),--source "$(PERSSON_SOURCE)")

persson: persson-build
	$(PERSSON_MODULE).bench measure --out "$(PERSSON_OUT)/data"
	$(PERSSON_MODULE).bench verify --data "$(PERSSON_OUT)/data" --out "$(PERSSON_OUT)/data"
	$(PERSSON_MODULE).uncertainty --data "$(PERSSON_OUT)/data" --out "$(PERSSON_OUT)/data"
	$(PERSSON_MODULE).independent generate --out "$(PERSSON_OUT)/reference"
	$(PERSSON_MODULE).independent compare --data "$(PERSSON_OUT)/data" --reference "$(PERSSON_OUT)/reference" --out "$(PERSSON_OUT)/data"
	$(PERSSON_MODULE).table --data "$(PERSSON_OUT)/data" --out "$(PERSSON_OUT)/table.tex"
	$(PERSSON_MODULE).figure --data "$(PERSSON_OUT)/data" --out "$(PERSSON_OUT)/persson_ldl.pdf"

persson-check: persson-build
	"$(PYTHON)" -B -m unittest experiments.persson_ldl.test_bench experiments.persson_ldl.test_problem experiments.persson_ldl.native.test_native
	$(PERSSON_MODULE).bench verify --data "$(PERSSON)/data" --out "$(AUDIT)/persson_ldl/data"
	$(PERSSON_MODULE).uncertainty --data "$(PERSSON)/data" --out "$(AUDIT)/persson_ldl/data"
	$(PERSSON_MODULE).independent generate --out "$(AUDIT)/persson_ldl/reference"
	$(PERSSON_MODULE).independent check-reference --published "$(PERSSON)/reference" --regenerated "$(AUDIT)/persson_ldl/reference" --out "$(AUDIT)/persson_ldl/reference_comparison"
	$(PERSSON_MODULE).independent compare --data "$(PERSSON)/data" --reference "$(PERSSON)/reference" --out "$(AUDIT)/persson_ldl/data"
	$(PERSSON_MODULE).table --data "$(AUDIT)/persson_ldl/data" --out "$(AUDIT)/persson_ldl/table.tex"
	set -e; for f in summary.csv paired.csv by_order.csv p95_sensitivity.csv per_request.csv audit.json independent_requests.csv independent_summary.csv; do cmp "$(AUDIT)/persson_ldl/data/$$f" "$(PERSSON)/data/$$f"; done
	cmp "$(AUDIT)/persson_ldl/table.tex" sections/persson_ldl_table.tex

rotor-reuse:
	"$(PYTHON)" -B -m experiments.rotor_reuse.run measure --out "$(ROTOR_REUSE_OUT)"
	"$(PYTHON)" -B -m experiments.rotor_reuse.paper_table --data "$(ROTOR_REUSE_OUT)" --out "$(ROTOR_REUSE_OUT)/table.tex"
	"$(PYTHON)" -B -m experiments.rotor_reuse.figure --data "$(ROTOR_REUSE_OUT)" --out "$(ROTOR_REUSE_OUT)/rotor_reuse.pdf"

rotor-reuse-check:
	"$(PYTHON)" -B -m unittest experiments.rotor_reuse.test_backend
	"$(PYTHON)" -B -m experiments.rotor_reuse.run verify --data "$(ROTOR_REUSE)/data" --out "$(AUDIT)/rotor_reuse"
	"$(PYTHON)" -B -m experiments.rotor_reuse.paper_table --data "$(AUDIT)/rotor_reuse" --out "$(AUDIT)/rotor_reuse/table.tex"
	set -e; for f in summary.csv paired.csv verification.json requests_audit.csv audit_by_mode.csv; do cmp "$(AUDIT)/rotor_reuse/$$f" "$(ROTOR_REUSE)/data/$$f"; done
	cmp "$(AUDIT)/rotor_reuse/table.tex" sections/rotor_reuse_table.tex

rotor-feedback:
	"$(PYTHON)" -B -m experiments.rotor_feedback.run measure --hop "$(HOP_SOURCE)" --out "$(FEEDBACK_OUT)"

rotor-feedback-check:
	"$(PYTHON)" -B -m unittest experiments.rotor_feedback.test_feedback
	"$(PYTHON)" -B -m experiments.rotor_feedback.run verify --hop "$(HOP_SOURCE)" --data "$(FEEDBACK)/data" --out "$(AUDIT)/rotor_feedback"
	set -e; for f in per_episode.csv summary.csv verification.json; do cmp "$(AUDIT)/rotor_feedback/$$f" "$(FEEDBACK)/data/$$f"; done

flight-affine:
	"$(PYTHON)" -B -m experiments.flight_affine.run measure --out "$(FLIGHT_AFFINE_OUT)"

flight-affine-check:
	"$(PYTHON)" -B -m experiments.flight_affine.run verify --data "$(FLIGHT_AFFINE)/data" --out "$(AUDIT)/flight_affine"
	cmp "$(AUDIT)/flight_affine/summary.csv" "$(FLIGHT_AFFINE)/data/summary.csv"
	cmp "$(AUDIT)/flight_affine/verification.json" "$(FLIGHT_AFFINE)/data/verification.json"

refine:
	"$(PYTHON)" -B -m experiments.scout_refine.paired measure --out "$(REFINE_OUT)/fixed_data"
	"$(PYTHON)" -B -m experiments.scout_refine.run measure --model "$(SCOUT_MODEL)" --out "$(REFINE_OUT)/heldout"
	"$(PYTHON)" -B -m experiments.scout_refine.run measure --cohort diagnostic --model "$(SCOUT_MODEL)" --out "$(REFINE_OUT)/diagnostic"
	"$(PYTHON)" -B -m experiments.scout_refine.run verify --model "$(SCOUT_MODEL)" --out "$(REFINE_OUT)/heldout"
	"$(PYTHON)" -B -m experiments.scout_refine.run verify --model "$(SCOUT_MODEL)" --out "$(REFINE_OUT)/diagnostic"
	"$(PYTHON)" -B -m experiments.scout_refine.run compare --data "$(REFINE_OUT)/heldout" --out "$(REFINE_OUT)/heldout"
	"$(PYTHON)" -B -m experiments.scout_refine.oracle --data "$(REFINE_OUT)/heldout" --out "$(REFINE_OUT)/heldout"
	"$(PYTHON)" -B -m experiments.scout_refine.results --data "$(REFINE_OUT)/heldout" --out "$(REFINE_OUT)/heldout" --table "$(REFINE_OUT)/table.tex" --figure "$(REFINE_OUT)/scout_refine.pdf"
	"$(PYTHON)" -B -m experiments.scout_refine.results --data "$(REFINE_OUT)/diagnostic" --out "$(REFINE_OUT)/diagnostic"

refine-repeat:
	"$(PYTHON)" -B -m experiments.scout_refine.repeat measure --primary "$(REFINE)/heldout" --model "$(SCOUT_MODEL)" --out "$(REFINE_OUT)/repeat_data"
	"$(PYTHON)" -B -m experiments.scout_refine.repeat verify --primary "$(REFINE)/heldout" --model "$(SCOUT_MODEL)" --out "$(REFINE_OUT)/repeat_data"

refine-check:
	"$(PYTHON)" -B -m unittest $(patsubst %.py,%,$(subst /,.,$(wildcard $(REFINE)/test_*.py)))
	"$(PYTHON)" -B -m experiments.scout_refine.paired verify --data "$(REFINE)/fixed_data" --out "$(AUDIT)/scout_refine/fixed_data"
	"$(PYTHON)" -B -m experiments.scout_refine.run compare --data "$(REFINE)/heldout" --out "$(AUDIT)/scout_refine/heldout"
	"$(PYTHON)" -B -m experiments.scout_refine.oracle --data "$(REFINE)/heldout" --out "$(AUDIT)/scout_refine/heldout"
	"$(PYTHON)" -B -m experiments.scout_refine.results --data "$(REFINE)/heldout" --out "$(AUDIT)/scout_refine/heldout" --table "$(AUDIT)/scout_refine/table.tex"
	"$(PYTHON)" -B -m experiments.scout_refine.results --data "$(REFINE)/diagnostic" --out "$(AUDIT)/scout_refine/diagnostic"
	cmp "$(AUDIT)/scout_refine/table.tex" sections/scout_refine_table.tex
	cmp "$(AUDIT)/scout_refine/heldout/aggregate.csv" "$(REFINE)/heldout/aggregate.csv"
	cmp "$(AUDIT)/scout_refine/heldout/paired_contrasts.csv" "$(REFINE)/heldout/paired_contrasts.csv"
	cmp "$(AUDIT)/scout_refine/heldout/phase_timing.csv" "$(REFINE)/heldout/phase_timing.csv"
	cmp "$(AUDIT)/scout_refine/heldout/same_state.csv" "$(REFINE)/heldout/same_state.csv"
	cmp "$(AUDIT)/scout_refine/heldout/oracle_requests.csv" "$(REFINE)/heldout/oracle_requests.csv"
	cmp "$(AUDIT)/scout_refine/heldout/oracle_horizons.csv" "$(REFINE)/heldout/oracle_horizons.csv"
	cmp "$(AUDIT)/scout_refine/fixed_data/summary.csv" "$(REFINE)/fixed_data/summary.csv"
	cmp "$(AUDIT)/scout_refine/diagnostic/aggregate.csv" "$(REFINE)/diagnostic/aggregate.csv"

refine-replay:
	"$(PYTHON)" -B -m experiments.scout_refine.run verify --model "$(SCOUT_MODEL)" --data "$(REFINE)/heldout" --out "$(AUDIT)/scout_refine/heldout"
	"$(PYTHON)" -B -m experiments.scout_refine.run verify --model "$(SCOUT_MODEL)" --data "$(REFINE)/diagnostic" --out "$(AUDIT)/scout_refine/diagnostic"
	cmp "$(AUDIT)/scout_refine/heldout/per_episode.csv" "$(REFINE)/heldout/per_episode.csv"
	cmp "$(AUDIT)/scout_refine/diagnostic/per_episode.csv" "$(REFINE)/diagnostic/per_episode.csv"
	"$(PYTHON)" -B -m experiments.scout_refine.repeat verify --primary "$(REFINE)/heldout" --model "$(SCOUT_MODEL)" --data "$(REFINE)/repeat_data" --out "$(AUDIT)/scout_refine/repeat_data"
	cmp "$(AUDIT)/scout_refine/repeat_data/summary.csv" "$(REFINE)/repeat_data/summary.csv"

turn:
	"$(PYTHON)" -B -m experiments.scout_turn.closed_loop measure --model "$(SCOUT_MODEL)" --out "$(TURN_OUT)/heldout"
	"$(PYTHON)" -B -m experiments.scout_turn.closed_loop measure --cohort diagnostic --model "$(SCOUT_MODEL)" --out "$(TURN_OUT)/diagnostic"
	"$(PYTHON)" -B -m experiments.scout_turn.closed_loop verify --model "$(SCOUT_MODEL)" --out "$(TURN_OUT)/heldout"
	"$(PYTHON)" -B -m experiments.scout_turn.closed_loop verify --model "$(SCOUT_MODEL)" --out "$(TURN_OUT)/diagnostic"
	"$(PYTHON)" -B -m experiments.scout_turn.results --data "$(TURN_OUT)/heldout" --out "$(TURN_OUT)/heldout" --table "$(TURN_OUT)/table.tex" --figure "$(TURN_OUT)/scout_turn.pdf"
	"$(PYTHON)" -B -m experiments.scout_turn.results --data "$(TURN_OUT)/diagnostic" --out "$(TURN_OUT)/diagnostic"

turn-check:
	"$(PYTHON)" -B -m unittest experiments.scout_turn.test_closed_loop experiments.scout_turn.test_predictor experiments.scout_turn.test_guidance
	"$(PYTHON)" -B -m experiments.scout_turn.diagnose --out "$(AUDIT)/scout_turn/failure_history.csv"
	cmp "$(AUDIT)/scout_turn/failure_history.csv" "$(TURN)/failure_history.csv"
	"$(PYTHON)" -B -m experiments.scout_turn.results --data "$(TURN)/heldout" --out "$(AUDIT)/scout_turn/heldout" --table "$(AUDIT)/scout_turn/table.tex"
	"$(PYTHON)" -B -m experiments.scout_turn.results --data "$(TURN)/diagnostic" --out "$(AUDIT)/scout_turn/diagnostic"
	cmp "$(AUDIT)/scout_turn/table.tex" sections/scout_turn_table.tex
	cmp "$(AUDIT)/scout_turn/heldout/aggregate.csv" "$(TURN)/heldout/aggregate.csv"
	cmp "$(AUDIT)/scout_turn/heldout/paired_contrasts.csv" "$(TURN)/heldout/paired_contrasts.csv"
	cmp "$(AUDIT)/scout_turn/diagnostic/aggregate.csv" "$(TURN)/diagnostic/aggregate.csv"
	cmp "$(AUDIT)/scout_turn/diagnostic/paired_contrasts.csv" "$(TURN)/diagnostic/paired_contrasts.csv"

turn-replay:
	"$(PYTHON)" -B -m experiments.scout_turn.closed_loop verify --model "$(SCOUT_MODEL)" --data "$(TURN)/heldout" --out "$(AUDIT)/scout_turn/heldout"
	"$(PYTHON)" -B -m experiments.scout_turn.closed_loop verify --model "$(SCOUT_MODEL)" --data "$(TURN)/diagnostic" --out "$(AUDIT)/scout_turn/diagnostic"
	cmp "$(AUDIT)/scout_turn/heldout/per_episode.csv" "$(TURN)/heldout/per_episode.csv"
	cmp "$(AUDIT)/scout_turn/diagnostic/per_episode.csv" "$(TURN)/diagnostic/per_episode.csv"

screen:
	"$(PYTHON)" -B -m experiments.scout_screen.paired measure --out "$(SCREEN_OUT)/paired"
	"$(PYTHON)" -B -m experiments.scout_screen.ablation --data "$(SCREEN_OUT)/paired" --out "$(SCREEN_OUT)/paired/ablation.json" --table "$(SCREEN_OUT)/paired/table.tex"
	"$(PYTHON)" -B -m experiments.scout_screen.certify --out "$(SCREEN_OUT)/paired/certificates.json"

screen-loop:
	"$(PYTHON)" -B -m experiments.scout_screen.loop measure --model "$(SCOUT_MODEL)" --out "$(SCREEN_OUT)/closed_loop"
	"$(PYTHON)" -B -m experiments.scout_screen.loop verify --model "$(SCOUT_MODEL)" --out "$(SCREEN_OUT)/closed_loop"
	"$(PYTHON)" -B -m experiments.scout_screen.results --data "$(SCREEN_OUT)/closed_loop" --table "$(SCREEN_OUT)/closed_loop/table.tex" --figure "$(SCREEN_OUT)/closed_loop"

screen-check:
	"$(PYTHON)" -B -m unittest experiments.scout_screen.test_planner experiments.scout_screen.test_dual experiments.scout_screen.test_loop
	"$(PYTHON)" -B -m experiments.scout_screen.paired verify --data "$(SCREEN)/paired_data" --out "$(AUDIT)/scout_screen/paired"
	cmp "$(AUDIT)/scout_screen/paired/summary.json" "$(SCREEN)/paired_data/summary.json"
	cmp "$(AUDIT)/scout_screen/paired/paired.csv" "$(SCREEN)/paired_data/paired.csv"
	"$(PYTHON)" -B -m experiments.scout_screen.ablation --data "$(SCREEN)/paired_data" --out "$(AUDIT)/scout_screen/paired/ablation.json" --table "$(AUDIT)/scout_screen/paired/table.tex"
	cmp "$(AUDIT)/scout_screen/paired/table.tex" sections/screen_paired_table.tex
	cmp "$(AUDIT)/scout_screen/paired/ablation.json" "$(SCREEN)/paired_data/ablation.json"
	"$(PYTHON)" -B -m experiments.scout_screen.certify --out "$(AUDIT)/scout_screen/paired/certificates.json"
	"$(PYTHON)" -B -m experiments.scout_screen.results --data "$(SCREEN)/closed_loop_data" --table "$(AUDIT)/scout_screen/table.tex"
	cmp "$(AUDIT)/scout_screen/table.tex" sections/scout_screen_table.tex

screen-replay:
	"$(PYTHON)" -B -m experiments.scout_screen.loop verify --model "$(SCOUT_MODEL)" --data "$(SCREEN)/closed_loop_data" --out "$(AUDIT)/scout_screen/closed_loop"
	cmp "$(AUDIT)/scout_screen/closed_loop/summary.csv" "$(SCREEN)/closed_loop_data/summary.csv"
	cmp "$(AUDIT)/scout_screen/closed_loop/families.csv" "$(SCREEN)/closed_loop_data/families.csv"
	cmp "$(AUDIT)/scout_screen/closed_loop/per_episode.csv" "$(SCREEN)/closed_loop_data/per_episode.csv"

recovery:
	"$(PYTHON)" -B -m experiments.scout_recovery.paired measure --out "$(RECOVERY_OUT)/paired"
	"$(PYTHON)" -B -m experiments.scout_recovery.witness --out "$(RECOVERY_OUT)/paired/witness.json"

recovery-loop:
	"$(PYTHON)" -B -m experiments.scout_recovery.loop measure --model "$(SCOUT_MODEL)" --out "$(RECOVERY_OUT)/closed_loop"
	"$(PYTHON)" -B -m experiments.scout_recovery.loop verify --model "$(SCOUT_MODEL)" --out "$(RECOVERY_OUT)/closed_loop"
	"$(PYTHON)" -B -m experiments.scout_recovery.results --data "$(RECOVERY_OUT)/closed_loop" --table "$(RECOVERY_OUT)/closed_loop/table.tex" --figure "$(RECOVERY_OUT)/closed_loop"

recovery-check:
	"$(PYTHON)" -B -m unittest experiments.scout_recovery.test_planner experiments.scout_recovery.test_loop
	"$(PYTHON)" -B -m experiments.scout_recovery.paired verify --data "$(RECOVERY)/paired_data" --out "$(AUDIT)/scout_recovery/paired"
	cmp "$(AUDIT)/scout_recovery/paired/summary.json" "$(RECOVERY)/paired_data/summary.json"
	cmp "$(AUDIT)/scout_recovery/paired/paired.csv" "$(RECOVERY)/paired_data/paired.csv"
	"$(PYTHON)" -B -m experiments.scout_recovery.witness --compare "$(RECOVERY)/paired_data/witness.json" --out "$(AUDIT)/scout_recovery/paired/witness.json"
	"$(PYTHON)" -B -m experiments.scout_recovery.results --data "$(RECOVERY)/closed_loop_data" --table "$(AUDIT)/scout_recovery/table.tex"
	cmp "$(AUDIT)/scout_recovery/table.tex" sections/scout_recovery_table.tex

recovery-replay:
	"$(PYTHON)" -B -m experiments.scout_recovery.loop verify --model "$(SCOUT_MODEL)" --data "$(RECOVERY)/closed_loop_data" --out "$(AUDIT)/scout_recovery/closed_loop"
	cmp "$(AUDIT)/scout_recovery/closed_loop/per_episode.csv" "$(RECOVERY)/closed_loop_data/per_episode.csv"
	cmp "$(AUDIT)/scout_recovery/closed_loop/summary.csv" "$(RECOVERY)/closed_loop_data/summary.csv"

adaptive:
	"$(PYTHON)" -B -m experiments.adaptive_reach.benchmark --inputs experiments/adaptive_reach/data/inputs.npz --out "$(ADAPTIVE_OUT)/heldout"
	"$(PYTHON)" -B -m experiments.adaptive_reach.figure --data "$(ADAPTIVE_OUT)/heldout" --out "$(ADAPTIVE_OUT)/heldout"

adaptive-loop:
	"$(PYTHON)" -B -m experiments.adaptive_reach.closed_loop measure --model "$(SCOUT_MODEL)" --out "$(ADAPTIVE_OUT)/closed_loop"
	"$(PYTHON)" -B -m experiments.adaptive_reach.closed_loop verify --model "$(SCOUT_MODEL)" --out "$(ADAPTIVE_OUT)/closed_loop"
	"$(PYTHON)" -B -m experiments.adaptive_reach.diagnostics --data "$(ADAPTIVE_OUT)/closed_loop" --out "$(ADAPTIVE_OUT)/closed_loop"
	"$(PYTHON)" -B -m experiments.adaptive_reach.table --data "$(ADAPTIVE_OUT)/closed_loop" --out "$(ADAPTIVE_OUT)/closed_loop/table.tex"

adaptive-check:
	"$(PYTHON)" -B -m unittest experiments.adaptive_reach.test_cache experiments.adaptive_reach.test_schedule
	"$(PYTHON)" -B -m experiments.adaptive_reach.input_audit --inputs experiments/adaptive_reach/data/inputs.npz
	"$(PYTHON)" -B -m experiments.adaptive_reach.summarize --data experiments/adaptive_reach/data --out "$(AUDIT)/adaptive_reach/heldout"
	cmp "$(AUDIT)/adaptive_reach/heldout/summary.json" experiments/adaptive_reach/data/summary.json
	cmp "$(AUDIT)/adaptive_reach/heldout/paired.csv" experiments/adaptive_reach/data/paired.csv
	"$(PYTHON)" -B -m experiments.adaptive_reach.diagnostics --data experiments/adaptive_reach/closed_loop_data --out "$(AUDIT)/adaptive_reach/closed_loop"
	cmp "$(AUDIT)/adaptive_reach/closed_loop/diagnostics.json" experiments/adaptive_reach/closed_loop_data/diagnostics.json
	"$(PYTHON)" -B -m experiments.adaptive_reach.table --data experiments/adaptive_reach/closed_loop_data --out "$(AUDIT)/adaptive_reach/closed_loop/table.tex"
	cmp "$(AUDIT)/adaptive_reach/closed_loop/table.tex" sections/adaptive_table.tex

adaptive-replay:
	mkdir -p "$(AUDIT)/adaptive_reach/closed_loop"
	cp experiments/adaptive_reach/closed_loop_data/episodes.jsonl.gz experiments/adaptive_reach/closed_loop_data/protocol.json "$(AUDIT)/adaptive_reach/closed_loop/"
	"$(PYTHON)" -B -m experiments.adaptive_reach.closed_loop verify --model "$(SCOUT_MODEL)" --out "$(AUDIT)/adaptive_reach/closed_loop"
	cmp "$(AUDIT)/adaptive_reach/closed_loop/summary.csv" experiments/adaptive_reach/closed_loop_data/summary.csv
	cmp "$(AUDIT)/adaptive_reach/closed_loop/per_episode.csv" experiments/adaptive_reach/closed_loop_data/per_episode.csv
	"$(PYTHON)" -B -m experiments.adaptive_reach.input_audit --inputs experiments/adaptive_reach/data/inputs.npz --model "$(SCOUT_MODEL)"

reach:
	"$(PYTHON)" -B -m experiments.multistep_reach.run --inputs experiments/multistep_reach/data/inputs.npz --out rerun/multistep_reach
	"$(PYTHON)" -B -m experiments.multistep_reach.ablation --data rerun/multistep_reach --out rerun/multistep_reach
	"$(PYTHON)" -B -m experiments.multistep_reach.figure --data rerun/multistep_reach --out rerun/multistep_reach
	"$(PYTHON)" -B -m experiments.multistep_reach.table --data rerun/multistep_reach --out rerun/multistep_reach/table.tex

reach-check:
	"$(PYTHON)" -B -m unittest experiments.multistep_reach.test_projected experiments.multistep_reach.test_actuator_floor
	"$(PYTHON)" -B -m experiments.multistep_reach.flight
	"$(PYTHON)" -B -c 'from experiments.multistep_reach import scout; print(scout.audit_envelope())'
	"$(PYTHON)" -B -m experiments.multistep_reach.ablation --data experiments/multistep_reach/data --out "$(AUDIT)/multistep_reach"
	cmp "$(AUDIT)/multistep_reach/ablation.csv" experiments/multistep_reach/data/ablation.csv

lateral-quad:
	taskset -c "$(LATERAL_CPU)" env $(LATERAL).runner measure --data "$(LATERAL_OUT)" --cpu "$(LATERAL_CPU)" $(if $(LATERAL_ALLOCATION),--allocation "$(LATERAL_ALLOCATION)")
	$(LATERAL).audit --data "$(LATERAL_OUT)" --workers "$(LATERAL_WORKERS)"
	$(LATERAL).nondelivery --data "$(LATERAL_OUT)" --out "$(LATERAL_OUT)/nondelivery.json"
	$(LATERAL).runner replay --data "$(LATERAL_OUT)"
	$(LATERAL).report --data "$(LATERAL_OUT)" --out "$(LATERAL_OUT)"

lateral-quad-check:
	"$(PYTHON)" -B -m unittest experiments.lateral_quad.test_controller
	$(LATERAL).diagnosis_check
	$(LATERAL).terminal_ablation --out "$(AUDIT)/lateral_quad/terminal_regulation.json" --workers "$(LATERAL_WORKERS)"
	$(LATERAL).nondelivery --data "$(LATERAL_DATA)" --out "$(AUDIT)/lateral_quad/nondelivery.json"
	cmp "$(AUDIT)/lateral_quad/nondelivery.json" "$(LATERAL_DATA)/nondelivery.json"
	$(LATERAL).runner replay --data "$(LATERAL_DATA)"
	$(LATERAL).audit --data "$(LATERAL_DATA)" --out "$(AUDIT)/lateral_quad" --workers "$(LATERAL_WORKERS)"
	$(LATERAL).report --data "$(LATERAL_DATA)" --out "$(AUDIT)/lateral_quad"
	cmp "$(AUDIT)/lateral_quad/summary.csv" "$(LATERAL_DATA)/summary.csv"
	cmp "$(AUDIT)/lateral_quad/paper_table.tex" "$(LATERAL_DATA)/paper_table.tex"

cross-task:
	@test -n "$(CROSS_CPU)" || { echo "Set CROSS_CPU to the logical CPU assigned to this experiment."; exit 2; }
	taskset -c "$(CROSS_CPU)" env $(CROSS).run measure --data "$(CROSS_OUT)" $(if $(CROSS_ALLOCATION),--allocation "$(CROSS_ALLOCATION)")
	taskset -c "$(CROSS_CPU)" env $(CROSS).fixed measure --out "$(CROSS_OUT)" $(if $(CROSS_ALLOCATION),--allocation "$(CROSS_ALLOCATION)")
	$(CROSS).verify --data "$(CROSS_OUT)" --save-waveforms
	$(CROSS).audit --data "$(CROSS_OUT)" --out "$(CROSS_OUT)" --workers "$(CROSS_WORKERS)"
	$(CROSS).immediate --out "$(CROSS_OUT)" --workers "$(CROSS_WORKERS)"
	$(CROSS).report --data "$(CROSS_OUT)" --out "$(CROSS_OUT)"

cross-task-check:
	"$(PYTHON)" -B -m unittest $(patsubst %.py,%,$(subst /,.,$(wildcard experiments/cross_task/test_*.py)))
	$(CROSS).verify --data "$(CROSS_DATA)"
	$(CROSS).fixed verify --out "$(CROSS_DATA)"
	$(CROSS).audit --data "$(CROSS_DATA)" --out "$(AUDIT)/cross_task" --workers "$(CROSS_WORKERS)"
	$(CROSS).report --data "$(CROSS_DATA)" --out "$(AUDIT)/cross_task"
	set -e; for file in summary.csv paper_table.tex; do \
	  cmp "$(AUDIT)/cross_task/$$file" "$(CROSS_DATA)/$$file"; \
	done

atcs-recovery:
	@test -n "$(ATCS_CPU)" || { echo "Set ATCS_CPU to the logical CPU assigned for this run."; exit 2; }
	taskset -c "$(ATCS_CPU)" env $(ATCS_RECOVERY).run measure --data "$(ATCS_RECOVERY_OUT)" $(if $(ATCS_ALLOCATION),--allocation "$(ATCS_ALLOCATION)")
	$(ATCS_RECOVERY).verify --data "$(ATCS_RECOVERY_OUT)" --freeze-traces
	$(ATCS_RECOVERY).correctness --campaign "$(ATCS_RECOVERY_OUT)" --out "$(ATCS_RECOVERY_OUT)" --workers 4
	$(ATCS_RECOVERY).report --data "$(ATCS_RECOVERY_OUT)" --out "$(ATCS_RECOVERY_OUT)"

atcs-recovery-check:
	"$(PYTHON)" -B -m unittest experiments.atcs_recovery.test_planner experiments.atcs_recovery.test_dispatch
	$(ATCS_RECOVERY).verify --data "$(ATCS_RECOVERY_DATA)"
	$(ATCS_RECOVERY).correctness --campaign "$(ATCS_RECOVERY_DATA)" --out "$(AUDIT)/atcs_recovery" --workers 4
	$(ATCS_RECOVERY).report --data "$(ATCS_RECOVERY_DATA)" --out "$(AUDIT)/atcs_recovery"
	set -e; for file in summary.csv paired_changes.csv paper_table.tex; do \
	  cmp "$(AUDIT)/atcs_recovery/$$file" "$(ATCS_RECOVERY_DATA)/$$file"; \
	done

atcs-quad:
	$(ATCS_RUN).run measure --data "$(ATCS_OUT)"
	$(ATCS_RUN).oracle --out "$(ATCS_OUT)"
	$(ATCS_RUN).immediate --out "$(ATCS_OUT)"
	$(ATCS_RUN).run replay --data "$(ATCS_OUT)"
	$(ATCS_RUN).report --data "$(ATCS_OUT)" --out "$(ATCS_OUT)"

atcs-quad-check:
	"$(PYTHON)" -B -m unittest $(patsubst %.py,%,$(subst /,.,$(wildcard experiments/atcs_quad/test_*.py)))
	$(ATCS_RUN).run replay --data "$(ATCS_DATA)"
	$(ATCS_RUN).oracle --out "$(AUDIT)/atcs_quad"
	$(ATCS_RUN).immediate --out "$(AUDIT)/atcs_quad"
	cmp "$(AUDIT)/atcs_quad/fixed.json" "$(ATCS_DATA)/fixed.json"
	cmp "$(AUDIT)/atcs_quad/immediate.json" "$(ATCS_DATA)/immediate.json"
	$(ATCS_RUN).report --data "$(ATCS_DATA)" --out "$(AUDIT)/atcs_quad"
	set -e; for file in summary.csv summary.json table.tex main_table.tex; do \
	  cmp "$(AUDIT)/atcs_quad/$$file" "$(ATCS_DATA)/$$file"; \
	done

.PHONY: platform-overview
platform-overview: figures/fig1_platforms.pdf figures/fig1_platforms.png

figures/fig1_platforms.pdf: figure_source/platforms/overview.tex figures/fig1_quadrotor.pdf \
		figures/platforms/scout.png figures/platforms/go2.png figures/platforms/piper.png \
		figures/platforms/hardware/quadrotor.png figures/platforms/hardware/scout.png figures/platforms/hardware/piper_pick_place.png \
		figures/platforms/hardware/go2_motion_overlay.png \
		figures/platforms $(wildcard figures/platforms/hardware figures/platforms/hardware/*.jpg)
	mkdir -p "$(BUILD)/platform-overview"
	"$(LATEXMK)" -g -pdf -interaction=nonstopmode -halt-on-error -outdir="$(BUILD)/platform-overview" "$<"
	cp "$(BUILD)/platform-overview/overview.pdf" "$@"

figures/fig1_platforms.png: figures/fig1_platforms.pdf
	pdftoppm -r 288 -singlefile -png "$<" figures/fig1_platforms

paper: figures/fig1_platforms.pdf
	mkdir -p "$(BUILD)/manuscript"
	"$(LATEXMK)" -pdf -interaction=nonstopmode -halt-on-error -outdir="$(BUILD)/manuscript" main.tex

# Offline reanalysis of archived records; these targets run no simulator.
.PHONY: revision-evidence revision-check revision-figures supplement
revision-evidence:
	"$(PYTHON)" -B -m experiments.paper_revision_20261122.analyze
	"$(PYTHON)" -B -m experiments.paper_revision_20261122.latency_uncertainty

revision-check:
	"$(PYTHON)" -B -m experiments.paper_revision_20261122.analyze --check
	"$(PYTHON)" -B -m experiments.paper_revision_20261122.latency_uncertainty --check
	"$(PYTHON)" -B -m experiments.task_value.report --check

revision-figures:
	mkdir -p "$(BUILD)/matplotlib"
	MPLCONFIGDIR="$(abspath $(BUILD)/matplotlib)" "$(PYTHON)" -B -m experiments.paper_revision_20261122.plot
	MPLCONFIGDIR="$(abspath $(BUILD)/matplotlib)" "$(PYTHON)" figure_source/publication/revision_20261122/draw.py

supplement:
	mkdir -p "$(BUILD)/supplement"
	"$(LATEXMK)" -pdf -interaction=nonstopmode -halt-on-error -outdir="$(BUILD)/supplement" docs/revision_supplement.tex

# Archived-data follow-up plus a labeled scalar arithmetic diagnostic (no simulator).
FOLLOWUP_ROUNDING_PYTHON ?= $(PYTHON)
.PHONY: followup-evidence followup-check
followup-evidence:
	"$(PYTHON)" -B -m experiments.paper_followup_20261122.oracle
	"$(PYTHON)" -B -m experiments.paper_followup_20261122.comparison
	"$(PYTHON)" -B -m experiments.paper_followup_20261122.lag_work
	"$(FOLLOWUP_ROUNDING_PYTHON)" -B -m experiments.paper_followup_20261122.rounding_case

followup-check:
	"$(PYTHON)" -B -m experiments.paper_followup_20261122.oracle --check
	"$(PYTHON)" -B -m experiments.paper_followup_20261122.comparison --check
	"$(PYTHON)" -B -m experiments.paper_followup_20261122.lag_work --check
	"$(FOLLOWUP_ROUNDING_PYTHON)" -B -m experiments.paper_followup_20261122.rounding_case --check

figures: platform-overview
	mkdir -p "$(BUILD)/figures" "$(BUILD)/matplotlib"
	PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$(abspath $(BUILD)/matplotlib)" \
	  "$(PYTHON)" figure_source/publication/render.py --data-root . --out "$(BUILD)/figures" --palette "$(PALETTE)"
	cp figures/fig1_platforms.pdf "$(BUILD)/figures/"

theory:
	mkdir -p "$(AUDIT)/theory"
	"$(PYTHON)" -B experiments/theory_audit/audit.py --out "$(AUDIT)/theory/summary.json"
	"$(PYTHON)" -B experiments/theory_audit/preview_study.py --out "$(AUDIT)/theory"
	"$(PYTHON)" -B experiments/theory_audit/dual_witness.py > "$(AUDIT)/theory/witnesses.json"
	"$(PYTHON)" -B -m experiments.theory_audit.robot_checks --out "$(AUDIT)/theory"
	cmp "$(AUDIT)/theory/robot_results.json" experiments/theory_audit/robot_results.json

audit: theory
	"$(PYTHON)" -B -m unittest discover -s tests
	mkdir -p "$(AUDIT)/bounded_quad" "$(AUDIT)/deadline_docking/40" "$(AUDIT)/deadline_docking/160"
	"$(PYTHON)" -B -m experiments.certification_lag.weak_price_control > "$(AUDIT)/weak_price_control.csv"
	cp $(addprefix $(QUAD)/data/,$(QUAD_INPUTS)) "$(AUDIT)/bounded_quad/"
	cp $(addprefix $(DOCK)/data/,$(DOCK_INPUTS)) "$(AUDIT)/deadline_docking/40/"
	cp $(addprefix $(DOCK)/data/sensitivity/,$(DOCK_INPUTS)) "$(AUDIT)/deadline_docking/160/"
	"$(PYTHON)" -B "$(QUAD)/summarize.py" --data "$(AUDIT)/bounded_quad"
	"$(PYTHON)" -B "$(DOCK)/test_schedule.py"
	"$(PYTHON)" -B "$(DOCK)/verify_and_summarize.py" --cap 40 --data "$(AUDIT)/deadline_docking/40"
	"$(PYTHON)" -B "$(DOCK)/verify_and_summarize.py" --cap 160 --data "$(AUDIT)/deadline_docking/160"
	"$(PYTHON)" -B "$(DOCK)/repeat_50ms/analyze.py" --out "$(AUDIT)/repeat_50ms"
	"$(PYTHON)" -B "$(PERF)/summarize_performance.py" --data "$(PERF)/data" --out "$(AUDIT)/performance"
	"$(PYTHON)" -B "$(PERF)/feedback.py" --data "$(PERF)/feedback_data" --out "$(AUDIT)/fast-feedback"
	"$(PYTHON)" -B "$(PERF2)/summary.py" --data "$(PERF2)/data" --out "$(AUDIT)/v2-performance"
	"$(PYTHON)" -B "$(PERF)/feedback.py" --methods QR_prefix_fast QR_prefix_v2 --data "$(PERF2)/feedback_data" --out "$(AUDIT)/v2-feedback"
	"$(PYTHON)" -B "$(PERF)/feedback.py" --methods QR_prefix_fast QR_prefix_v2 --seed-first 200 --seeds 24 --data "$(PERF2)/feedback_holdout" --out "$(AUDIT)/v2-holdout"
	"$(PYTHON)" -B "$(PERF3)/aggregate.py" --data "$(PERF3)/data" --out "$(AUDIT)/v3-performance"
	"$(PYTHON)" -B "$(PERF)/feedback.py" --methods QR_prefix_v2 QR_prefix_v3 --seed-first 300 --seeds 24 --data "$(PERF3)/feedback_holdout" --out "$(AUDIT)/v3-holdout"
	"$(PYTHON)" -B "$(PERF3)/ablation.py" --audit "$(PERF3)/ablation_data" --out "$(AUDIT)/v3-ablation"
	"$(PYTHON)" -B "$(CAPTURE)/aggregate.py" --data "$(CAPTURE)/data" --out "$(AUDIT)/docking-v4"
	"$(PYTHON)" -B "$(CAPTURE)/aggregate.py" --study mechanisms --data "$(CAPTURE)/mechanism_data" --out "$(AUDIT)/docking-v4-mechanisms"
	"$(PYTHON)" -B "$(REVERSAL)/aggregate.py" --data "$(REVERSAL)/data" --out "$(AUDIT)/drift-reversal"
	"$(PYTHON)" -B "$(SCOUT)/aggregate.py" --data "$(SCOUT)/data" --out "$(AUDIT)/scout-mujoco"
	"$(PYTHON)" -B scripts/check_audit.py "$(AUDIT)"
	@printf '%s\n' 'Replay, scheduling, and archived-result checks passed. Reports are in $(AUDIT)/.'

orbital:
	$(ORBITAL_PIN) env $(ORBITAL).run immediate --out "$(ORBITAL_OUT)/immediate" $(if $(ORBITAL_CPU),--cpu "$(ORBITAL_CPU)") $(if $(ORBITAL_ALLOCATION),--allocation "$(ORBITAL_ALLOCATION)")
	$(ORBITAL_PIN) env $(ORBITAL).run measure --out "$(ORBITAL_OUT)/measured" $(if $(ORBITAL_CPU),--cpu "$(ORBITAL_CPU)") $(if $(ORBITAL_ALLOCATION),--allocation "$(ORBITAL_ALLOCATION)")
	$(ORBITAL).run verify --data "$(ORBITAL_OUT)/immediate"
	$(ORBITAL).run verify --data "$(ORBITAL_OUT)/measured"
	$(ORBITAL).audit --data "$(ORBITAL_OUT)/immediate" --data "$(ORBITAL_OUT)/measured" --out "$(ORBITAL_OUT)/audit"
	$(ORBITAL).diagnosis --data "$(ORBITAL_OUT)" --out "$(ORBITAL_OUT)/diagnosis.json"
	$(ORBITAL).report --data "$(ORBITAL_OUT)/measured" --immediate "$(ORBITAL_OUT)/immediate" --out "$(ORBITAL_OUT)"

orbital-check:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$(PYTHON)" -B -m unittest experiments.atcs_orbital.test_design tests.test_atcs_orbital_runner tests.test_atcs_orbital_planner
	$(ORBITAL).run verify --data "$(ORBITAL_DATA)/immediate"
	$(ORBITAL).run verify --data "$(ORBITAL_DATA)/measured"
	@mkdir -p "$(AUDIT)"
	@set -e; orbital_audit_dir=$$(mktemp -d "$(AUDIT)/orbital.XXXXXX"); \
	$(ORBITAL).audit --data "$(ORBITAL_DATA)/immediate" --data "$(ORBITAL_DATA)/measured" --out "$$orbital_audit_dir"; \
	$(ORBITAL).report --data "$(ORBITAL_DATA)/measured" --immediate "$(ORBITAL_DATA)/immediate" --out "$$orbital_audit_dir"; \
	$(ORBITAL).diagnosis --data "$(ORBITAL_DATA)" --out "$$orbital_audit_dir/diagnosis.json"; \
	cmp "$$orbital_audit_dir/diagnosis.json" "$(ORBITAL_DATA)/diagnosis.json"; \
	cmp "$$orbital_audit_dir/summary.csv" "$(ORBITAL_DATA)/summary.csv"; \
	cmp "$$orbital_audit_dir/paper_table.tex" "$(ORBITAL_DATA)/paper_table.tex"

orbital-prefix:
	$(ORBITAL_PREFIX_PIN) env $(ORBITAL_PREFIX).run immediate --out "$(ORBITAL_PREFIX_OUT)/immediate" $(if $(ORBITAL_PREFIX_CPU),--cpu "$(ORBITAL_PREFIX_CPU)") $(if $(ORBITAL_PREFIX_ALLOCATION),--allocation "$(ORBITAL_PREFIX_ALLOCATION)")
	$(ORBITAL_PREFIX_PIN) env $(ORBITAL_PREFIX).run measure --out "$(ORBITAL_PREFIX_OUT)/measured" $(if $(ORBITAL_PREFIX_CPU),--cpu "$(ORBITAL_PREFIX_CPU)") $(if $(ORBITAL_PREFIX_ALLOCATION),--allocation "$(ORBITAL_PREFIX_ALLOCATION)")
	$(ORBITAL_PREFIX_PIN) env $(ORBITAL_PREFIX).dispatch_run measure --out "$(ORBITAL_PREFIX_OUT)/dispatch" $(if $(ORBITAL_PREFIX_CPU),--cpu "$(ORBITAL_PREFIX_CPU)") $(if $(ORBITAL_PREFIX_ALLOCATION),--allocation "$(ORBITAL_PREFIX_ALLOCATION)")
	$(ORBITAL_PREFIX_PIN) env $(ORBITAL_PREFIX).prefix_ablation --data "$(ORBITAL_PREFIX_OUT)/immediate" --out "$(ORBITAL_PREFIX_OUT)/prefix_ablation" $(if $(ORBITAL_PREFIX_CPU),--cpu "$(ORBITAL_PREFIX_CPU)") $(if $(ORBITAL_PREFIX_ALLOCATION),--allocation "$(ORBITAL_PREFIX_ALLOCATION)")
	$(ORBITAL_PREFIX).run verify --data "$(ORBITAL_PREFIX_OUT)/immediate"
	$(ORBITAL_PREFIX).run verify --data "$(ORBITAL_PREFIX_OUT)/measured"
	$(ORBITAL_PREFIX).dispatch_run verify --data "$(ORBITAL_PREFIX_OUT)/dispatch"
	$(ORBITAL_PREFIX).audit --data "$(ORBITAL_PREFIX_OUT)/immediate" --data "$(ORBITAL_PREFIX_OUT)/measured" --data "$(ORBITAL_PREFIX_OUT)/dispatch" --data "$(ORBITAL_DATA)/immediate" --data "$(ORBITAL_DATA)/measured" --out "$(ORBITAL_PREFIX_OUT)/audit" --workers "$(ORBITAL_PREFIX_WORKERS)"
	$(ORBITAL_PREFIX).report --data "$(ORBITAL_PREFIX_OUT)/measured" --immediate "$(ORBITAL_PREFIX_OUT)/immediate" --dispatch "$(ORBITAL_PREFIX_OUT)/dispatch" --out "$(ORBITAL_PREFIX_OUT)"

orbital-prefix-check:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$(PYTHON)" -B -m unittest tests.test_orbital_fast_backend tests.test_orbital_prefix_bounds tests.test_orbital_fast_campaign tests.test_orbital_fast_planner tests.test_orbital_fast_report tests.test_orbital_dispatch_ablation tests.test_orbital_dispatch_run tests.test_orbital_prefix_ablation
	$(ORBITAL_PREFIX).run verify --data "$(ORBITAL_PREFIX_DATA)/immediate"
	$(ORBITAL_PREFIX).run verify --data "$(ORBITAL_PREFIX_DATA)/measured"
	$(ORBITAL_PREFIX).dispatch_run verify --data "$(ORBITAL_PREFIX_DATA)/dispatch"
	$(ORBITAL_PREFIX).prefix_ablation --action verify --data "$(ORBITAL_PREFIX_DATA)/immediate" --out "$(ORBITAL_PREFIX_DATA)/prefix_ablation"
	@mkdir -p "$(AUDIT)"
	@set -e; prefix_audit_dir=$$(mktemp -d "$(AUDIT)/orbital-prefix.XXXXXX"); \
	$(ORBITAL_PREFIX).audit --data "$(ORBITAL_PREFIX_DATA)/immediate" --data "$(ORBITAL_PREFIX_DATA)/measured" --data "$(ORBITAL_PREFIX_DATA)/dispatch" --data "$(ORBITAL_DATA)/immediate" --data "$(ORBITAL_DATA)/measured" --out "$$prefix_audit_dir" --workers "$(ORBITAL_PREFIX_WORKERS)"; \
	$(ORBITAL_PREFIX).report --data "$(ORBITAL_PREFIX_DATA)/measured" --immediate "$(ORBITAL_PREFIX_DATA)/immediate" --dispatch "$(ORBITAL_PREFIX_DATA)/dispatch" --out "$$prefix_audit_dir"; \
	cmp "$$prefix_audit_dir/summary.csv" "$(ORBITAL_PREFIX_DATA)/summary.csv"; \
	cmp "$$prefix_audit_dir/dispatch_summary.csv" "$(ORBITAL_PREFIX_DATA)/dispatch_summary.csv"; \
	cmp "$$prefix_audit_dir/dispatch_paper_table.tex" "$(ORBITAL_PREFIX_DATA)/dispatch_paper_table.tex"; \
	cmp "$$prefix_audit_dir/paper_table.tex" "$(ORBITAL_PREFIX_DATA)/paper_table.tex"

orbital-warm:
	$(if $(WARM_CPU),taskset -c "$(WARM_CPU)") $(WARM) --data $(WARM_INPUTS) --out "$(WARM_OUT)" $(if $(WARM_CPU),--cpu "$(WARM_CPU)") $(if $(WARM_ALLOCATION),--allocation "$(WARM_ALLOCATION)")

orbital-warm-check:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$(PYTHON)" -B -m unittest tests.test_orbital_warm
	$(WARM) --action verify --data $(WARM_INPUTS) --out experiments/orbital_warm/data

prepare-hop:
	"$(PYTHON)" -B scripts/prepare_hop.py --out "$(HOP_SOURCE)"

nonlinear-baseline: prepare-hop
	$(if $(NONLINEAR_CPU),taskset -c "$(NONLINEAR_CPU)") $(NONLINEAR).bench measure --hop "$(HOP_SOURCE)" --protocol experiments/nonlinear_onepass/protocol.json --out "$(NONLINEAR_OUT)" $(if $(NONLINEAR_CPU),--cpu "$(NONLINEAR_CPU)") $(if $(NONLINEAR_ALLOCATION),--allocation "$(NONLINEAR_ALLOCATION)")
	$(NONLINEAR).report --hop "$(HOP_SOURCE)" --data "$(NONLINEAR_OUT)"

nonlinear-baseline-check: prepare-hop
	HOP_TUTORIAL="$(HOP_SOURCE)" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$(PYTHON)" -B -m unittest tests.test_nonlinear_onepass
	$(NONLINEAR).report --hop "$(HOP_SOURCE)" --data experiments/nonlinear_onepass/data --out "$(NONLINEAR_AUDIT)"
	cmp "$(NONLINEAR_AUDIT)/summary.csv" experiments/nonlinear_onepass/data/summary.csv

# Run setup separately from all measured campaigns. NMPC_ENV is an isolated
# bootstrap root, and every arm uses its Python interpreter and native bridge.
fixed-nmpc-bootstrap:
	"$(PYTHON)" -B -m experiments.fixed_nmpc.bootstrap --root "$(NMPC_ENV)" --jobs "$(NMPC_BUILD_JOBS)"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.persson_ldl.native.build --out "$(NMPC_NATIVE)" $(if $(PERSSON_SOURCE),--source "$(PERSSON_SOURCE)")
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) scripts/prepare_hop.py --out "$(HOP_SOURCE)"

nonlinear-screen:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.nonlinear_screen.pipeline --hop "$(HOP_SOURCE)" --generated "$(NLSCREEN_GENERATED)" --out "$(NLSCREEN_OUT)"

refinement-frontier:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.refinement_frontier.pipeline --hop "$(HOP_SOURCE)" --generated "$(REFINE_GENERATED)" --out "$(REFINE_OUT)"

execution-tail:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.execution_tail.pipeline --hop "$(HOP_SOURCE)" --generated "$(EXECUTION_TAIL_GENERATED)" --out "$(EXECUTION_TAIL_OUT)"

first-tick:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.first_tick.pipeline --hop "$(HOP_SOURCE)" --generated "$(FIRST_TICK_GENERATED)" --out "$(FIRST_TICK_OUT)"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.first_tick.engineering.publication_metrics --data "$(FIRST_TICK_OUT)" --out "$(FIRST_TICK_OUT)/publication_metrics.json"

first-tick-check:
	$(NMPC_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest tests.test_first_tick_design tests.test_first_tick_campaign tests.test_first_tick_audit tests.test_first_tick_report tests.test_first_tick_publication $(FIRST_TICK_EXTRA_TESTS)
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.first_tick.run verify-campaign --hop "$(HOP_SOURCE)" --data "$(FIRST_TICK_DATA)" --out "$(FIRST_TICK_AUDIT)/replay"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.first_tick.audit verify --data "$(FIRST_TICK_DATA)/immediate" --out "$(FIRST_TICK_DATA)/same_input"
	set -e; $(NMPC_ACTIVATE); for cohort in confirmation immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.first_tick import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(FIRST_TICK_DATA)/$$cohort/report/all.json"; \
	  if [ "$$cohort" = confirmation ]; then \
	    $(NMPC_COMMAND) -m experiments.first_tick.report --data "$(FIRST_TICK_DATA)/$$cohort" --out "$(FIRST_TICK_AUDIT)/$$cohort/report"; \
	  else \
	    $(NMPC_COMMAND) -m experiments.first_tick.report --data "$(FIRST_TICK_DATA)/$$cohort" --out "$(FIRST_TICK_AUDIT)/$$cohort/report" --identity-audit "$(FIRST_TICK_DATA)/same_input" --identity-data "$(FIRST_TICK_DATA)/immediate"; \
	  fi; \
	  for artifact in "$(FIRST_TICK_AUDIT)/$$cohort/report/"*.csv "$(FIRST_TICK_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(FIRST_TICK_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(FIRST_TICK_DATA)/$$cohort/report/"*.csv "$(FIRST_TICK_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(FIRST_TICK_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.first_tick.engineering.publication_metrics --data "$(FIRST_TICK_DATA)" --out "$(FIRST_TICK_AUDIT)/publication_metrics.json"
	cmp "$(FIRST_TICK_DATA)/publication_metrics.json" "$(FIRST_TICK_AUDIT)/publication_metrics.json"

refinement-latency:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.refinement_latency.pipeline --hop "$(HOP_SOURCE)" --generated "$(REFINEMENT_LATENCY_GENERATED)" --out "$(REFINEMENT_LATENCY_OUT)"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.refinement_latency.engineering.publication_metrics --data "$(REFINEMENT_LATENCY_OUT)" --out "$(REFINEMENT_LATENCY_OUT)/publication_metrics.json"

refinement-latency-check:
	$(NMPC_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest tests.test_refinement_latency_design tests.test_refinement_latency_campaign tests.test_refinement_latency_audit tests.test_refinement_latency_policy tests.test_refinement_latency_report tests.test_refinement_latency_publication $(REFINEMENT_LATENCY_EXTRA_TESTS)
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.refinement_latency.run verify-campaign --hop "$(HOP_SOURCE)" --data "$(REFINEMENT_LATENCY_DATA)" --out "$(REFINEMENT_LATENCY_AUDIT)/replay"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.refinement_latency.audit verify --data "$(REFINEMENT_LATENCY_DATA)/immediate" --out "$(REFINEMENT_LATENCY_DATA)/same_input"
	set -e; $(NMPC_ACTIVATE); for cohort in confirmation immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.refinement_latency import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["inherited_reporting_source_sha256"] == run.digest(Path(report.preceding.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(REFINEMENT_LATENCY_DATA)/$$cohort/report/all.json"; \
	  if [ "$$cohort" = confirmation ]; then \
	    $(NMPC_COMMAND) -m experiments.refinement_latency.report --data "$(REFINEMENT_LATENCY_DATA)/$$cohort" --out "$(REFINEMENT_LATENCY_AUDIT)/$$cohort/report"; \
	  else \
	    $(NMPC_COMMAND) -m experiments.refinement_latency.report --data "$(REFINEMENT_LATENCY_DATA)/$$cohort" --out "$(REFINEMENT_LATENCY_AUDIT)/$$cohort/report" --identity-audit "$(REFINEMENT_LATENCY_DATA)/same_input" --identity-data "$(REFINEMENT_LATENCY_DATA)/immediate"; \
	  fi; \
	  for artifact in "$(REFINEMENT_LATENCY_AUDIT)/$$cohort/report/"*.csv "$(REFINEMENT_LATENCY_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(REFINEMENT_LATENCY_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(REFINEMENT_LATENCY_DATA)/$$cohort/report/"*.csv "$(REFINEMENT_LATENCY_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(REFINEMENT_LATENCY_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.refinement_latency.engineering.publication_metrics --data "$(REFINEMENT_LATENCY_DATA)" --out "$(REFINEMENT_LATENCY_AUDIT)/publication_metrics.json"
	cmp "$(REFINEMENT_LATENCY_DATA)/publication_metrics.json" "$(REFINEMENT_LATENCY_AUDIT)/publication_metrics.json"

dispatch-latency-bootstrap:
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.dispatch_latency.runtime --reference-root "$(abspath $(NMPC_ENV))" --output "$(DISPATCH_LATENCY_RUNTIME)" --jobs "$(NMPC_BUILD_JOBS)"

dispatch-latency:
	$(DISPATCH_LATENCY_ACTIVATE) && $(NMPC_MEASURE) -m experiments.dispatch_latency.pipeline --hop "$(HOP_SOURCE)" --generated "$(DISPATCH_LATENCY_GENERATED)" --out "$(DISPATCH_LATENCY_OUT)"
	$(DISPATCH_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.dispatch_latency.engineering.publication_metrics --data "$(DISPATCH_LATENCY_OUT)" --out "$(DISPATCH_LATENCY_OUT)/publication_metrics.json"

dispatch-latency-check:
	$(DISPATCH_LATENCY_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest $(DISPATCH_LATENCY_TESTS)
	$(DISPATCH_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.dispatch_latency.run verify-campaign --hop "$(HOP_SOURCE)" --data "$(DISPATCH_LATENCY_DATA)" --out "$(DISPATCH_LATENCY_AUDIT)/replay"
	$(DISPATCH_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.dispatch_latency.audit verify --data "$(DISPATCH_LATENCY_DATA)/immediate" --out "$(DISPATCH_LATENCY_DATA)/same_input"
	set -e; $(DISPATCH_LATENCY_ACTIVATE); for cohort in confirmation immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.dispatch_latency import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["inherited_reporting_source_sha256"] == run.digest(Path(report.preceding.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(DISPATCH_LATENCY_DATA)/$$cohort/report/all.json"; \
	  if [ "$$cohort" = confirmation ]; then \
	    $(NMPC_COMMAND) -m experiments.dispatch_latency.report --data "$(DISPATCH_LATENCY_DATA)/$$cohort" --out "$(DISPATCH_LATENCY_AUDIT)/$$cohort/report"; \
	  else \
	    $(NMPC_COMMAND) -m experiments.dispatch_latency.report --data "$(DISPATCH_LATENCY_DATA)/$$cohort" --out "$(DISPATCH_LATENCY_AUDIT)/$$cohort/report" --identity-audit "$(DISPATCH_LATENCY_DATA)/same_input" --identity-data "$(DISPATCH_LATENCY_DATA)/immediate"; \
	  fi; \
	  for artifact in "$(DISPATCH_LATENCY_AUDIT)/$$cohort/report/"*.csv "$(DISPATCH_LATENCY_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(DISPATCH_LATENCY_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(DISPATCH_LATENCY_DATA)/$$cohort/report/"*.csv "$(DISPATCH_LATENCY_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(DISPATCH_LATENCY_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done
	$(DISPATCH_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.dispatch_latency.engineering.publication_metrics --data "$(DISPATCH_LATENCY_DATA)" --out "$(DISPATCH_LATENCY_AUDIT)/publication_metrics.json"
	cmp "$(DISPATCH_LATENCY_DATA)/publication_metrics.json" "$(DISPATCH_LATENCY_AUDIT)/publication_metrics.json"

shared-face-bootstrap:
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.dispatch_latency.runtime --reference-root "$(abspath $(NMPC_ENV))" --output "$(SHARED_FACE_RUNTIME)" --jobs "$(NMPC_BUILD_JOBS)"

shared-face:
	$(SHARED_FACE_ACTIVATE) && $(NMPC_MEASURE) -m experiments.shared_face.pipeline --hop "$(HOP_SOURCE)" --generated "$(SHARED_FACE_GENERATED)" --out "$(SHARED_FACE_OUT)"
	$(SHARED_FACE_ACTIVATE) && $(NMPC_COMMAND) -m experiments.shared_face.engineering.publication_metrics --data "$(SHARED_FACE_OUT)" --out "$(SHARED_FACE_OUT)/publication_metrics.json"

shared-face-check:
	$(SHARED_FACE_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest $(SHARED_FACE_TESTS)
	$(SHARED_FACE_ACTIVATE) && $(NMPC_COMMAND) -m experiments.shared_face.run verify-campaign --hop "$(HOP_SOURCE)" --data "$(SHARED_FACE_DATA)" --out "$(SHARED_FACE_AUDIT)/replay"
	$(SHARED_FACE_ACTIVATE) && $(NMPC_COMMAND) -m experiments.shared_face.audit verify --data "$(SHARED_FACE_DATA)/immediate" --out "$(SHARED_FACE_DATA)/same_input"
	set -e; $(SHARED_FACE_ACTIVATE); for cohort in confirmation immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.shared_face import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["inherited_reporting_source_sha256"] == run.digest(Path(report.preceding.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(SHARED_FACE_DATA)/$$cohort/report/all.json"; \
	  if [ "$$cohort" = confirmation ]; then \
	    $(NMPC_COMMAND) -m experiments.shared_face.report --data "$(SHARED_FACE_DATA)/$$cohort" --out "$(SHARED_FACE_AUDIT)/$$cohort/report"; \
	  else \
	    $(NMPC_COMMAND) -m experiments.shared_face.report --data "$(SHARED_FACE_DATA)/$$cohort" --out "$(SHARED_FACE_AUDIT)/$$cohort/report" --identity-audit "$(SHARED_FACE_DATA)/same_input" --identity-data "$(SHARED_FACE_DATA)/immediate"; \
	  fi; \
	  for artifact in "$(SHARED_FACE_AUDIT)/$$cohort/report/"*.csv "$(SHARED_FACE_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(SHARED_FACE_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(SHARED_FACE_DATA)/$$cohort/report/"*.csv "$(SHARED_FACE_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(SHARED_FACE_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done
	$(SHARED_FACE_ACTIVATE) && $(NMPC_COMMAND) -m experiments.shared_face.engineering.publication_metrics --data "$(SHARED_FACE_DATA)" --out "$(SHARED_FACE_AUDIT)/publication_metrics.json"
	cmp "$(SHARED_FACE_DATA)/publication_metrics.json" "$(SHARED_FACE_AUDIT)/publication_metrics.json"

cpu-latency-plan:
	$(PYTHON) -B -m experiments.cpu_latency.run plan

cpu-latency:
	@test -n "$(CPU_LATENCY_RESERVATION_JOURNAL)" || { echo 'Set CPU_LATENCY_RESERVATION_JOURNAL to the already-applied journal; the outer owner must restore it.'; exit 2; }
	$(SHARED_FACE_ACTIVATE) && $(NMPC_MEASURE) -m experiments.cpu_latency.run measure --hop "$(HOP_SOURCE)" --generated "$(CPU_LATENCY_GENERATED)" --out "$(CPU_LATENCY_OUT)" --profile-out "$(CPU_LATENCY_PROFILE_OUT)" --reservation-journal "$(CPU_LATENCY_RESERVATION_JOURNAL)"
	$(SHARED_FACE_ACTIVATE) && $(NMPC_COMMAND) -m experiments.shared_face.engineering.publication_metrics --data "$(CPU_LATENCY_OUT)" --out "$(CPU_LATENCY_OUT)/publication_metrics.json"

cpu-latency-check:
	$(SHARED_FACE_ACTIVATE) && $(NMPC_COMMAND) -m unittest $(CPU_LATENCY_TESTS)
	$(SHARED_FACE_ACTIVATE) && $(NMPC_COMMAND) -m experiments.cpu_latency.run verify-profile --profile-out "$(CPU_LATENCY_PROFILE)" --data "$(CPU_LATENCY_DATA)" --out "$(CPU_LATENCY_AUDIT)/runtime_profile_verification.json"
	$(MAKE) shared-face-check SHARED_FACE_DATA="$(CPU_LATENCY_DATA)" SHARED_FACE_AUDIT="$(CPU_LATENCY_AUDIT)/numerical"

algorithm-latency-plan:
	$(PYTHON) -B -m experiments.algorithm_latency.run plan

algorithm-latency:
	@test -n "$(ALGORITHM_LATENCY_RESERVATION_JOURNAL)" || { echo 'Set ALGORITHM_LATENCY_RESERVATION_JOURNAL to the applied journal; the same outer owner must restore it.'; exit 2; }
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_MEASURE) -m experiments.algorithm_latency.resource measure --hop "$(HOP_SOURCE)" --generated "$(ALGORITHM_LATENCY_GENERATED)" --out "$(ALGORITHM_LATENCY_OUT)" --profile-out "$(ALGORITHM_LATENCY_PROFILE_OUT)" --reservation-journal "$(ALGORITHM_LATENCY_RESERVATION_JOURNAL)" --selection "$(ALGORITHM_LATENCY_SELECTION)"
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.algorithm_latency.engineering.publication_metrics --data "$(ALGORITHM_LATENCY_OUT)" --out "$(ALGORITHM_LATENCY_OUT)/publication_metrics.json"

algorithm-latency-check:
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m unittest $(ALGORITHM_LATENCY_TESTS)
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.algorithm_latency.selection verify --selection "$(ALGORITHM_LATENCY_SELECTION)"
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.algorithm_latency.resource verify-profile --profile-out "$(ALGORITHM_LATENCY_PROFILE)" --data "$(ALGORITHM_LATENCY_DATA)" --selection "$(ALGORITHM_LATENCY_SELECTION)" --out "$(ALGORITHM_LATENCY_AUDIT)/runtime_profile_verification.json"
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.algorithm_latency.run verify-campaign --hop "$(HOP_SOURCE)" --data "$(ALGORITHM_LATENCY_DATA)" --out "$(ALGORITHM_LATENCY_AUDIT)/replay"
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.algorithm_latency.audit verify --data "$(ALGORITHM_LATENCY_DATA)/immediate" --out "$(ALGORITHM_LATENCY_DATA)/same_input"
	set -e; $(ALGORITHM_LATENCY_ACTIVATE); for cohort in confirmation immediate measured; do \
	  if [ "$$cohort" = confirmation ]; then \
	    $(NMPC_COMMAND) -m experiments.algorithm_latency.report --data "$(ALGORITHM_LATENCY_DATA)/$$cohort" --out "$(ALGORITHM_LATENCY_AUDIT)/$$cohort/report"; \
	  else \
	    $(NMPC_COMMAND) -m experiments.algorithm_latency.report --data "$(ALGORITHM_LATENCY_DATA)/$$cohort" --out "$(ALGORITHM_LATENCY_AUDIT)/$$cohort/report" --identity-audit "$(ALGORITHM_LATENCY_DATA)/same_input" --identity-data "$(ALGORITHM_LATENCY_DATA)/immediate"; \
	  fi; \
	  for artifact in "$(ALGORITHM_LATENCY_AUDIT)/$$cohort/report/"*.csv "$(ALGORITHM_LATENCY_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(ALGORITHM_LATENCY_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(ALGORITHM_LATENCY_DATA)/$$cohort/report/"*.csv "$(ALGORITHM_LATENCY_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(ALGORITHM_LATENCY_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.algorithm_latency.engineering.publication_metrics --data "$(ALGORITHM_LATENCY_DATA)" --out "$(ALGORITHM_LATENCY_AUDIT)/publication_metrics.json"
	cmp "$(ALGORITHM_LATENCY_DATA)/publication_metrics.json" "$(ALGORITHM_LATENCY_AUDIT)/publication_metrics.json"

execution-order-confirmation:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.execution_tail.order_confirmation.run audit --data "$(EXECUTION_TAIL_DATA)/immediate" --out "$(EXECUTION_ORDER_OUT)" --generated "$(EXECUTION_TAIL_GENERATED)/order_confirmation"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.execution_tail.order_confirmation.report --data "$(EXECUTION_ORDER_OUT)" --immediate "$(EXECUTION_TAIL_DATA)/immediate" --out "$(EXECUTION_ORDER_OUT)/report" --figure-dir "$(EXECUTION_ORDER_OUT)/figures"

execution-order-check:
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m unittest tests.test_execution_order_confirmation tests.test_execution_order_report
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.execution_tail.order_confirmation.run verify --data "$(EXECUTION_TAIL_DATA)/immediate" --out "$(EXECUTION_ORDER_DATA)"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.execution_tail.order_confirmation.report --data "$(EXECUTION_ORDER_DATA)" --immediate "$(EXECUTION_TAIL_DATA)/immediate" --out "$(EXECUTION_TAIL_AUDIT)/order_report"
	set -e; for name in tails.csv paired_p95.csv all_pass_counts.csv report.json report.md; do \
	  cmp "$(EXECUTION_ORDER_DATA)/report/$$name" "$(EXECUTION_TAIL_AUDIT)/order_report/$$name"; \
	done

execution-tail-check:
	$(NMPC_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest tests.test_execution_bounds tests.test_execution_controller tests.test_execution_design tests.test_execution_campaign tests.test_execution_audit tests.test_execution_report tests.test_execution_publication tests.test_execution_diagnosis
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.execution_tail.run verify-campaign --hop "$(HOP_SOURCE)" --data "$(EXECUTION_TAIL_DATA)" --out "$(EXECUTION_TAIL_AUDIT)/replay"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.execution_tail.audit verify --data "$(EXECUTION_TAIL_DATA)/immediate" --out "$(EXECUTION_TAIL_DATA)/same_input"
	set -e; $(NMPC_ACTIVATE); for cohort in development confirmation immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.execution_tail import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(EXECUTION_TAIL_DATA)/$$cohort/report/all.json"; \
	  if [ "$$cohort" = immediate ] || [ "$$cohort" = measured ]; then \
	    $(NMPC_COMMAND) -m experiments.execution_tail.report --data "$(EXECUTION_TAIL_DATA)/$$cohort" --out "$(EXECUTION_TAIL_AUDIT)/$$cohort/report" --identity-audit "$(EXECUTION_TAIL_DATA)/same_input" --identity-data "$(EXECUTION_TAIL_DATA)/immediate"; \
	  else \
	    $(NMPC_COMMAND) -m experiments.execution_tail.report --data "$(EXECUTION_TAIL_DATA)/$$cohort" --out "$(EXECUTION_TAIL_AUDIT)/$$cohort/report"; \
	  fi; \
	  for artifact in "$(EXECUTION_TAIL_AUDIT)/$$cohort/report/"*.csv "$(EXECUTION_TAIL_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(EXECUTION_TAIL_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(EXECUTION_TAIL_DATA)/$$cohort/report/"*.csv "$(EXECUTION_TAIL_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(EXECUTION_TAIL_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.execution_tail.engineering.summarize_publication --data "$(EXECUTION_TAIL_DATA)" --out "$(EXECUTION_TAIL_AUDIT)/publication_metrics.json"
	cmp "$(EXECUTION_TAIL_DATA)/publication_metrics.json" "$(EXECUTION_TAIL_AUDIT)/publication_metrics.json"


runtime-tail:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.runtime_tail.pipeline --hop "$(HOP_SOURCE)" --generated "$(RUNTIME_TAIL_GENERATED)" --out "$(RUNTIME_TAIL_OUT)"

runtime-tail-check:
	$(NMPC_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest tests.test_runtime_native tests.test_runtime_backend tests.test_runtime_controller tests.test_runtime_design tests.test_runtime_campaign tests.test_runtime_audit tests.test_runtime_report tests.test_runtime_publication
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.runtime_tail.run verify-campaign --hop "$(HOP_SOURCE)" --data "$(RUNTIME_TAIL_DATA)" --out "$(RUNTIME_TAIL_AUDIT)/replay"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.runtime_tail.audit verify --data "$(RUNTIME_TAIL_DATA)/immediate" --out "$(RUNTIME_TAIL_DATA)/same_input"
	set -e; $(NMPC_ACTIVATE); for cohort in immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.runtime_tail import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(RUNTIME_TAIL_DATA)/$$cohort/report/all.json"; \
	  $(NMPC_COMMAND) -m experiments.runtime_tail.report --data "$(RUNTIME_TAIL_DATA)/$$cohort" --out "$(RUNTIME_TAIL_AUDIT)/$$cohort/report" --identity-audit "$(RUNTIME_TAIL_DATA)/same_input" --identity-data "$(RUNTIME_TAIL_DATA)/immediate"; \
	  for artifact in "$(RUNTIME_TAIL_AUDIT)/$$cohort/report/"*.csv "$(RUNTIME_TAIL_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(RUNTIME_TAIL_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(RUNTIME_TAIL_DATA)/$$cohort/report/"*.csv "$(RUNTIME_TAIL_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(RUNTIME_TAIL_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done


tail-latency:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.tail_latency.pipeline --hop "$(HOP_SOURCE)" --generated "$(LATENCY_GENERATED)" --out "$(LATENCY_OUT)"

tail-latency-check:
	$(NMPC_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest tests.test_tail_screen tests.test_tail_backend tests.test_tail_controller tests.test_tail_design tests.test_tail_campaign tests.test_tail_audit tests.test_tail_report
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.tail_latency.run verify-campaign --hop "$(HOP_SOURCE)" --data "$(LATENCY_DATA)" --out "$(LATENCY_AUDIT)/replay"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.tail_latency.audit verify --data "$(LATENCY_DATA)/immediate" --out "$(LATENCY_DATA)/same_input"
	set -e; $(NMPC_ACTIVATE); for cohort in immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.tail_latency import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(LATENCY_DATA)/$$cohort/report/all.json"; \
	  $(NMPC_COMMAND) -m experiments.tail_latency.report --data "$(LATENCY_DATA)/$$cohort" --out "$(LATENCY_AUDIT)/$$cohort/report" --identity-audit "$(LATENCY_DATA)/same_input" --identity-data "$(LATENCY_DATA)/immediate"; \
	  for artifact in "$(LATENCY_AUDIT)/$$cohort/report/"*.csv "$(LATENCY_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(LATENCY_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(LATENCY_DATA)/$$cohort/report/"*.csv "$(LATENCY_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(LATENCY_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done


horizon-policy:
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.horizon_policy.pipeline --hop "$(HOP_SOURCE)" --generated "$(POLICY_GENERATED)" --out "$(POLICY_OUT)"

horizon-policy-check:
	$(NMPC_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest tests.test_horizon_quality tests.test_horizon_screen tests.test_horizon_controller tests.test_horizon_design tests.test_horizon_campaign tests.test_horizon_audit tests.test_horizon_report
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.horizon_policy.run verify-campaign --hop "$(HOP_SOURCE)" --data "$(POLICY_DATA)" --out "$(POLICY_AUDIT)/replay"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.horizon_policy.audit verify --data "$(POLICY_DATA)/immediate" --out "$(POLICY_DATA)/same_input"
	set -e; $(NMPC_ACTIVATE); for cohort in immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.horizon_policy import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(POLICY_DATA)/$$cohort/report/all.json"; \
	  $(NMPC_COMMAND) -m experiments.horizon_policy.report --data "$(POLICY_DATA)/$$cohort" --out "$(POLICY_AUDIT)/$$cohort/report" --identity-audit "$(POLICY_DATA)/same_input" --identity-data "$(POLICY_DATA)/immediate"; \
	  for artifact in "$(POLICY_AUDIT)/$$cohort/report/"*.csv "$(POLICY_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(POLICY_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(POLICY_DATA)/$$cohort/report/"*.csv "$(POLICY_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(POLICY_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done

refinement-frontier-check:
	$(NMPC_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest tests.test_refinement_backend tests.test_refinement_design tests.test_refinement_campaign tests.test_refinement_audit tests.test_refinement_report
	set -e; $(NMPC_ACTIVATE); for cohort in development/anchors development/candidate_00 development/candidate_01 development/candidate_02 immediate measured; do \
	  $(NMPC_COMMAND) -m experiments.refinement_frontier.run verify --hop "$(HOP_SOURCE)" --data "$(REFINE_DATA)/$$cohort" --out "$(REFINE_AUDIT)/$$cohort/audit"; \
	done
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.refinement_frontier.run import check_selection,HERE; p=Path(sys.argv[1]); check_selection(p/"selection.json",json.loads((p/"selected_config.json").read_text()),HERE/"inputs.json")' "$(REFINE_DATA)"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.refinement_frontier.audit verify --data "$(REFINE_DATA)/immediate" --out "$(REFINE_DATA)/same_input"
	set -e; $(NMPC_ACTIVATE); for cohort in immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.refinement_frontier import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(REFINE_DATA)/$$cohort/report/all.json"; \
	  $(NMPC_COMMAND) -m experiments.refinement_frontier.report --data "$(REFINE_DATA)/$$cohort" --out "$(REFINE_AUDIT)/$$cohort/report" --identity-audit "$(REFINE_DATA)/same_input" --identity-data "$(REFINE_DATA)/immediate"; \
	  for artifact in "$(REFINE_AUDIT)/$$cohort/report/"*.csv "$(REFINE_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(REFINE_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(REFINE_DATA)/$$cohort/report/"*.csv "$(REFINE_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(REFINE_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done

nonlinear-screen-check:
	$(NMPC_ACTIVATE) && PACES_TEST_ACADOS=1 $(NMPC_COMMAND) -m unittest tests.test_nonlinear_screen_backend tests.test_nonlinear_screen_bounds tests.test_nonlinear_screen_controller tests.test_nonlinear_screen_native_bounds tests.test_nonlinear_screen_forward_bounds tests.test_nonlinear_screen_audit
	set -e; $(NMPC_ACTIVATE); for cohort in development/joint_20 development/joint_30 development/proposal_20 development/proposal_30 immediate measured; do \
	  $(NMPC_COMMAND) -m experiments.nonlinear_screen.run verify --hop "$(HOP_SOURCE)" --data "$(NLSCREEN_DATA)/$$cohort" --out "$(NLSCREEN_AUDIT)/$$cohort/audit"; \
	done
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.nonlinear_screen.run import check_selection,HERE; p=Path(sys.argv[1]); check_selection(p/"selection.json",json.loads((p/"selected_config.json").read_text()),HERE/"inputs.json")' "$(NLSCREEN_DATA)"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.nonlinear_screen.audit verify --data "$(NLSCREEN_DATA)/immediate" --out "$(NLSCREEN_DATA)/same_input"
	set -e; $(NMPC_ACTIVATE); for cohort in immediate measured; do \
	  $(NMPC_COMMAND) -c 'import json,sys; from pathlib import Path; from experiments.nonlinear_screen import report,run; d=json.loads(Path(sys.argv[1]).read_text()); assert d["report_source_sha256"] == run.digest(Path(report.__file__)); assert d["shared_reporting_source_sha256"] == run.digest(Path(report.common.__file__))' "$(NLSCREEN_DATA)/$$cohort/report/all.json"; \
	  $(NMPC_COMMAND) -m experiments.nonlinear_screen.report --data "$(NLSCREEN_DATA)/$$cohort" --out "$(NLSCREEN_AUDIT)/$$cohort/report" --identity-audit "$(NLSCREEN_DATA)/same_input" --identity-data "$(NLSCREEN_DATA)/immediate"; \
	  for artifact in "$(NLSCREEN_AUDIT)/$$cohort/report/"*.csv "$(NLSCREEN_AUDIT)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; cmp "$$artifact" "$(NLSCREEN_DATA)/$$cohort/report/$$name"; \
	  done; \
	  for artifact in "$(NLSCREEN_DATA)/$$cohort/report/"*.csv "$(NLSCREEN_DATA)/$$cohort/report/"*.tex; do \
	    name=$${artifact##*/}; test -f "$(NLSCREEN_AUDIT)/$$cohort/report/$$name"; \
	  done; \
	done

# A fresh output root is required. Development selects N without using runtime;
# selection is frozen before either synchronous or measured-delay validation.
fixed-nmpc:
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.fixed_nmpc.design --out "$(NMPC_OUT)/design.json"
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.fixed_nmpc.run measure --kind development --hop "$(HOP_SOURCE)" --generated "$(NMPC_GENERATED)" --design "$(NMPC_OUT)/design.json" --out "$(NMPC_OUT)/development"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.fixed_nmpc.run verify --hop "$(HOP_SOURCE)" --data "$(NMPC_OUT)/development" --out "$(NMPC_OUT)/development/audit"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.fixed_nmpc.run select --data "$(NMPC_OUT)/development" --out "$(NMPC_OUT)/selection.json"
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.fixed_nmpc.run measure --kind immediate --hop "$(HOP_SOURCE)" --generated "$(NMPC_GENERATED)" --design "$(NMPC_OUT)/design.json" --selection "$(NMPC_OUT)/selection.json" --out "$(NMPC_OUT)/immediate"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.fixed_nmpc.run verify --hop "$(HOP_SOURCE)" --data "$(NMPC_OUT)/immediate" --out "$(NMPC_OUT)/immediate/audit"
	$(NMPC_ACTIVATE) && $(NMPC_MEASURE) -m experiments.fixed_nmpc.run measure --kind measured --hop "$(HOP_SOURCE)" --generated "$(NMPC_GENERATED)" --design "$(NMPC_OUT)/design.json" --selection "$(NMPC_OUT)/selection.json" --out "$(NMPC_OUT)/measured"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.fixed_nmpc.run verify --hop "$(HOP_SOURCE)" --data "$(NMPC_OUT)/measured" --out "$(NMPC_OUT)/measured/audit"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.fixed_nmpc.same_input audit --data "$(NMPC_OUT)/immediate" --out "$(NMPC_OUT)/same_input"
	set -e; $(NMPC_ACTIVATE); for cohort in development immediate measured; do \
	  $(NMPC_COMMAND) -m experiments.fixed_nmpc.report --data "$(NMPC_OUT)/$$cohort" --out "$(NMPC_OUT)/$$cohort/report"; \
	done
	cp "$(abspath $(NMPC_ENV))/dependency_manifest.json" "$(NMPC_OUT)/dependency_manifest.json"

# The selection artifact binds its development data by relative path. A
# temporary copy preserves that path while keeping the published archive intact.
# Figures are regenerated but never compared bytewise (PDF metadata can vary).
# Input provenance permits only float64 RNG roundoff; replay uses saved x0 exactly.
# All CSV files are discovered in both directions, including frontier/paired CIs.
fixed-nmpc-check:
	$(NMPC_ACTIVATE) && HOP_TUTORIAL="$(HOP_SOURCE)" $(NMPC_COMMAND) -m unittest tests.test_fixed_nmpc_backend tests.test_fixed_nmpc_model tests.test_fixed_nmpc_same_input
	mkdir -p "$(NMPC_AUDIT)"
	set -e; $(NMPC_ACTIVATE); nmpc_check=$$(mktemp -d "$(NMPC_AUDIT)/selection.XXXXXX"); \
	  trap 'rm -rf "$$nmpc_check"' EXIT; \
	  cp -R "$(NMPC_DATA)/development" "$$nmpc_check/development"; \
	  $(NMPC_COMMAND) -m experiments.fixed_nmpc.run select --data "$$nmpc_check/development" --out "$$nmpc_check/selection.json"; \
	  cmp "$$nmpc_check/selection.json" "$(NMPC_DATA)/selection.json"
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -c 'import json, sys; from pathlib import Path; from experiments.fixed_nmpc.design import validate_frozen; validate_frozen(json.loads(Path(sys.argv[1]).read_text()))' "$(NMPC_DATA)/design.json"
	set -e; $(NMPC_ACTIVATE); for cohort in development immediate measured; do \
	  $(NMPC_COMMAND) -c 'import hashlib, json, sys; from pathlib import Path; from experiments.fixed_nmpc import report; expected=json.loads(Path(sys.argv[1]).read_text())["report_source_sha256"]; assert expected == hashlib.sha256(Path(report.__file__).read_bytes()).hexdigest(), "Report source differs from the published report manifest"' "$(NMPC_DATA)/$$cohort/report/report_manifest.json"; \
	  $(NMPC_COMMAND) -m experiments.fixed_nmpc.run verify --hop "$(HOP_SOURCE)" --data "$(NMPC_DATA)/$$cohort" --out "$(NMPC_AUDIT)/$$cohort/audit"; \
	  $(NMPC_COMMAND) -m experiments.fixed_nmpc.report --data "$(NMPC_DATA)/$$cohort" --out "$(NMPC_AUDIT)/$$cohort/report"; \
	  for generated in "$(NMPC_AUDIT)/$$cohort/report/"*.csv; do \
	    file=$${generated##*/}; \
	    cmp "$(NMPC_AUDIT)/$$cohort/report/$$file" "$(NMPC_DATA)/$$cohort/report/$$file"; \
	  done; \
	  for published in "$(NMPC_DATA)/$$cohort/report/"*.csv; do \
	    file=$${published##*/}; test -f "$(NMPC_AUDIT)/$$cohort/report/$$file"; \
	  done; \
	  cmp "$(NMPC_AUDIT)/$$cohort/report/report_manifest.json" "$(NMPC_DATA)/$$cohort/report/report_manifest.json"; \
	  if [ "$$cohort" != development ]; then \
	    for generated in "$(NMPC_AUDIT)/$$cohort/report/"*.tex; do \
	      file=$${generated##*/}; cmp "$$generated" "$(NMPC_DATA)/$$cohort/report/$$file"; \
	    done; \
	  fi; \
	done
	$(NMPC_ACTIVATE) && $(NMPC_COMMAND) -m experiments.fixed_nmpc.same_input verify --data "$(NMPC_DATA)/immediate" --out "$(NMPC_DATA)/same_input"

algorithm-latency-mechanism:
	@test -n "$(ALGORITHM_LATENCY_RESERVATION_JOURNAL)" || { echo 'Supply the applied reservation journal; the same outer owner must restore it.'; exit 2; }
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_COMMAND) -m experiments.cpu_latency.user_reservation verify --journal "$(ALGORITHM_LATENCY_RESERVATION_JOURNAL)"
	$(ALGORITHM_LATENCY_ACTIVATE) && $(NMPC_MEASURE) -m experiments.algorithm_latency.engineering.costate_mechanism --fixtures "$(ALGORITHM_MECHANISM_FIXTURES)" --runtimes "$(SHARED_FACE_RUNTIME)/worker_runtimes.json" --out "$(ALGORITHM_MECHANISM_OUT)" --generated "$(ALGORITHM_MECHANISM_GENERATED)"

# Selected causal/costate confirmation is separate from the rejected initial grid.
ALGORITHM_CONFIRMATION_OUT ?= rerun/algorithm_confirmation
ALGORITHM_CONFIRMATION_DATA ?= experiments/algorithm_confirmation/data
ALGORITHM_CONFIRMATION_SELECTION ?= experiments/algorithm_confirmation/selection/selection.json
ALGORITHM_CONFIRMATION_IDENTITY ?= experiments/algorithm_confirmation/same_input
ALGORITHM_CONFIRMATION_AUDIT_OUT ?= $(ALGORITHM_CONFIRMATION_OUT)/same_input
ALGORITHM_CONFIRMATION_GENERATED ?= $(abspath $(NMPC_ENV))/algorithm_confirmation
ALGORITHM_CONFIRMATION_RUNTIMES ?= $(abspath $(SHARED_FACE_RUNTIME))/worker_runtimes.json
ALGORITHM_CONFIRMATION_RESERVATION_JOURNAL ?=
ALGORITHM_CONFIRMATION_REPORT ?= build/algorithm_confirmation/report_reproduction
ALGORITHM_CONFIRMATION_FIGURE ?= build/algorithm_confirmation/figures/confirmation
ALGORITHM_CONFIRMATION_REFERENCE_REPORT ?= experiments/algorithm_confirmation/report
ALGORITHM_CONFIRMATION_TESTS = tests.test_algorithm_confirmation tests.test_algorithm_confirmation_audit tests.test_algorithm_confirmation_report tests.test_algorithm_confirmation_figure tests.test_algorithm_order_diagnose
.PHONY: algorithm-confirmation-plan algorithm-confirmation-selection-check algorithm-confirmation algorithm-confirmation-audit algorithm-confirmation-report algorithm-confirmation-figure algorithm-confirmation-check

algorithm-confirmation-plan:
	"$(PYTHON)" -B -m experiments.algorithm_confirmation.run plan

algorithm-confirmation-selection-check:
	"$(PYTHON)" -B -m experiments.algorithm_confirmation.selection verify --selection "$(ALGORITHM_CONFIRMATION_SELECTION)"

algorithm-confirmation:
	@test -n "$(ALGORITHM_CONFIRMATION_RESERVATION_JOURNAL)" || { echo 'Supply the applied affinity-reservation journal; retain the same outer session and restore after the complete run.'; exit 2; }
	$(SHARED_FACE_ACTIVATE) && $(NMPC_COMMAND) -m experiments.cpu_latency.user_reservation verify --journal "$(ALGORITHM_CONFIRMATION_RESERVATION_JOURNAL)"
	$(SHARED_FACE_ACTIVATE) && $(NMPC_MEASURE) -m experiments.algorithm_confirmation.run measure --selection "$(ALGORITHM_CONFIRMATION_SELECTION)" --runtimes "$(ALGORITHM_CONFIRMATION_RUNTIMES)" --hop "$(HOP_SOURCE)" --out "$(ALGORITHM_CONFIRMATION_OUT)" --generated "$(ALGORITHM_CONFIRMATION_GENERATED)/physical"

algorithm-confirmation-audit:
	@test -n "$(ALGORITHM_CONFIRMATION_RESERVATION_JOURNAL)" || { echo 'Supply the same applied affinity-reservation journal.'; exit 2; }
	$(SHARED_FACE_ACTIVATE) && $(NMPC_COMMAND) -m experiments.cpu_latency.user_reservation verify --journal "$(ALGORITHM_CONFIRMATION_RESERVATION_JOURNAL)"
	$(SHARED_FACE_ACTIVATE) && $(NMPC_MEASURE) -m experiments.algorithm_confirmation.audit audit --selection "$(ALGORITHM_CONFIRMATION_SELECTION)" --data "$(ALGORITHM_CONFIRMATION_OUT)/immediate" --out "$(ALGORITHM_CONFIRMATION_AUDIT_OUT)" --generated "$(ALGORITHM_CONFIRMATION_GENERATED)/same_input" --runtimes "$(ALGORITHM_CONFIRMATION_RUNTIMES)" --hop "$(HOP_SOURCE)"

algorithm-confirmation-report:
	"$(PYTHON)" -B -m experiments.algorithm_confirmation.report --data "$(ALGORITHM_CONFIRMATION_DATA)" --selection "$(ALGORITHM_CONFIRMATION_SELECTION)" --identity-audit "$(ALGORITHM_CONFIRMATION_IDENTITY)" --out "$(ALGORITHM_CONFIRMATION_REPORT)"

algorithm-confirmation-figure:
	"$(PYTHON)" -B -m experiments.algorithm_confirmation.figure --report "$(ALGORITHM_CONFIRMATION_REPORT)" --data "$(ALGORITHM_CONFIRMATION_DATA)" --selection "$(ALGORITHM_CONFIRMATION_SELECTION)" --identity-audit "$(ALGORITHM_CONFIRMATION_IDENTITY)" --out "$(ALGORITHM_CONFIRMATION_FIGURE)"

algorithm-confirmation-check:
	"$(PYTHON)" -B -m unittest $(ALGORITHM_CONFIRMATION_TESTS)
	"$(PYTHON)" -B -m experiments.algorithm_confirmation.selection verify --selection "$(ALGORITHM_CONFIRMATION_SELECTION)"
	@mkdir -p "$(AUDIT)"
	@set -e; confirmation_check_dir=$$(mktemp -d "$(AUDIT)/algorithm-confirmation.XXXXXX"); \
	  cp -R "$(ALGORITHM_CONFIRMATION_DATA)" "$$confirmation_check_dir/data"; \
	  cp -R "$(ALGORITHM_CONFIRMATION_IDENTITY)" "$$confirmation_check_dir/same_input"; \
	  "$(PYTHON)" -B -m experiments.algorithm_confirmation.run verify --selection "$(ALGORITHM_CONFIRMATION_SELECTION)" --hop "$(HOP_SOURCE)" --out "$$confirmation_check_dir/data"; \
	  "$(PYTHON)" -B -m experiments.algorithm_confirmation.audit verify --selection "$(ALGORITHM_CONFIRMATION_SELECTION)" --data "$$confirmation_check_dir/data/immediate" --out "$$confirmation_check_dir/same_input"; \
	  "$(PYTHON)" -B -m experiments.algorithm_confirmation.report --selection "$(ALGORITHM_CONFIRMATION_SELECTION)" --data "$$confirmation_check_dir/data" --identity-audit "$$confirmation_check_dir/same_input" --out "$$confirmation_check_dir/report"; \
	  cmp "$$confirmation_check_dir/report/all.json" "$(ALGORITHM_CONFIRMATION_REFERENCE_REPORT)/all.json"; \
	  cmp "$$confirmation_check_dir/report/publication_metrics.json" "$(ALGORITHM_CONFIRMATION_REFERENCE_REPORT)/publication_metrics.json"; \
	  "$(PYTHON)" -B -m experiments.algorithm_confirmation.figure --check-only --report "$$confirmation_check_dir/report" --data "$$confirmation_check_dir/data" --selection "$(ALGORITHM_CONFIRMATION_SELECTION)" --identity-audit "$$confirmation_check_dir/same_input" --out "$$confirmation_check_dir/figures/check"
