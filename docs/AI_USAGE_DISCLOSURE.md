# AI Usage Disclosure

**Official Study Title:** *Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection*  
**Repository:** `TranManhHung206/tabular-ml-robustness` (`v2.0.0`)

This project used AI coding-agent assistance alongside human engineering and scientific direction throughout planning, implementation, verification, and documentation. To support academic transparency, this document records the scope of AI assistance, human responsibilities, verification and control mechanisms, and associated limitations. This study does **not** evaluate coding-agent productivity, correctness, or effectiveness as a research outcome.

---

## 1. Scope of AI Assistance

AI coding-agent workflows were used as supporting engineering and research-drafting tools across the following activities:

- **Proposing Research & Implementation Options:** Assisting in organizing feasibility analyses, identifying protocol ambiguities or edge cases (such as split-manifest integrity, nested subset alignment, and feature-budget slicing), and structuring implementation options for human review.
- **Software Development & Debugging:** Assisting with writing and refactoring Python modules ([`src/`](../src)), CLI runners ([`run_experiment.py`](../run_experiment.py), [`run_extension.py`](../run_extension.py)), offline analyzers ([`analyze_results.py`](../analyze_results.py), [`analyze_extension.py`](../analyze_extension.py)), and X6 defect fixes (`F1` and `F2`).
- **Test Development:** Assisting with creating unit/regression suites ([`tests/`](../tests), including [`tests/test_core_x6_regressions.py`](../tests/test_core_x6_regressions.py)), dry-run checks, and clean-clone restoration smoke tests.
- **Experiment Workflow Automation:** Assisting with deterministic execution-key/resume scaffolding, freeze-manifest verification scripts, offline analysis pipelines, and SHA-256 artifact inventory tooling.
- **Documentation Drafting:** Assisting with drafting technical specifications, implementation plans, release notes, restoration guides, and structured reports based on project records.
- **Literature & Result-Analysis Support:** Assisting with summarizing background concepts and organizing verified numerical outputs from executed runs into tables and prose where supported by stored evidence. All numerical metrics, feature-selection diagnostics, and compute measurements reported in the study originate strictly from executed local CPU runs (`env_f058bef6e78e`) recorded in the immutable historical artifacts, distinct from AI-assisted prose interpretation.

---

## 2. Human Responsibilities

The three project team members (**Manh Hung Tran**, **Quang Hung Huynh**, and **Minh Huan Trinh**) retain full authority and scientific responsibility for the work, including:

- Defining the research topic, core research questions (`RQ1`–`RQ4`), and post-hoc sensitivity extensions (`E3`, `E4`).
- Deciding the experimental methodology, dataset selection and `D6` data-integrity policies, anti-leakage rules, fixed split design, noise schedule (`N0/N25/N50/N100`), hyperparameter candidates, and frozen configurations (`configs/*.yaml`).
- Approving milestone scopes, implementation changes, freeze checkpoints, batch executions, defect remediations, and release packages.
- Interpreting empirical findings (including negative results on `eye_movements`), identifying methodological confounders, and establishing final scientific conclusions and limitations.

---

## 3. Control and Verification Mechanisms

Development and execution were constrained by multiple technical and procedural controls recorded in the repository:

- **Agent Instructions & Scope Boundaries:** [`AGENTS.md`](../AGENTS.md), [`docs/EXTENSION_AGENT_RULES.md`](EXTENSION_AGENT_RULES.md), and bootstrap instructions enforced strict phase boundaries prohibiting unapproved protocol modifications, test-set tuning, fabricated metrics, or unauthorized final executions.
- **Human Approval Gates:** Planning, freeze states, batch executions, X6 defect fixes, release packaging, and documentation updates required explicit Technical Lead review and recording in [`DECISIONS.md`](../DECISIONS.md) and [`docs/EXTENSION_DECISIONS.md`](EXTENSION_DECISIONS.md).
- **Frozen Configurations & Isolation:** Immutable YAML configurations (`cfg_9a46b8673984`, `extcfg_a_98b1bcf43bca`, `extcfg_e4_997e70624a3a`, `extcfg_e3_6188a6387f22`), preserved checkpoint tags (`v1.0.0-core`, `v2.0.0`), and isolated extension output directories separated historical runs from subsequent edits.
- **Automated Regression Tests:** The test suite passed `84 passed, 0 failed, 0 skipped` (`pytest -q`) on the merged `main` baseline (`2be060a4`), verifying Core, Extended, and X6 F1/F2 contracts.
- **Artifact Inventories & SHA-256 Checksums:** Seven SHA-256 inventories (`core_baseline`, `core_v1_1`, `block_a`, `block_e4`, `block_e3`, `x5_orig`, `x5_rev1`) and [`docs/release/SHA256SUMS.txt`](release/SHA256SUMS.txt) tracked file integrity across local artifacts, external backups, and all six release archives.
- **Reproducibility & Restoration Audits:** Independent offline analyses (`X5-C1`, `X5-C2`, `FULL_MATRIX_PASS`, `FULL_INTEGRATED_PASS`) and isolated clean-clone six-archive restoration smoke tests (`core.autocrlf=true`) confirmed exact numerical agreement (`max_abs_diff = 0.0`) with archived CSV summaries.
- **Defect Review & Remediation:** Following independent code review (`CORE_CODE_REVIEW.md`), X6 remediated Findings `F1` and `F2`, added targeted regression coverage, and performed an independent historical impact audit confirming zero triggering conditions in stored splits and summaries.

---

## 4. Limitations of AI Assistance

- AI-generated code, tests, scripts, and explanatory text may contain defects, oversights, or subtle inaccuracies.
- Passing `84` automated regression tests and dry-run invariants checks encoded conditions and does not establish complete formal correctness.
- Not every individual decision, intermediate edit, or line of AI-assisted code is claimed to have undergone separate line-by-line manual inspection; verification relied on milestone reviews, automated tests, checksums, and independent offline audits.
- Specific model names, tool versions, prompt histories, and percentage estimates of AI versus human contribution are intentionally omitted because complete telemetry is not maintained across the repository lifecycle.
- AI assistance does not replace human judgment or human accountability for the validity, interpretation, and limitations of any scientific claim.
