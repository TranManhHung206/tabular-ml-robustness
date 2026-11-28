# Extension Verification Checklist — v0.1

Scope: X0–X5, companion to existing core checklist. Status vocabulary: PASS / FAIL / PARTIAL / NOT RUN / NOT VERIFIED / N/A (justify). Every PASS requires actual command, exit status and evidence path or inspection result. No simulated results as real. A test passing checks only the behaviors it exercises. This checklist is proposed, not a record of tests already run.

| ID | Gate | Required evidence |
|---|---|---|
| EV0.1 | X0 planning | Read-only repository review: branch, HEAD, core tag/main references, dirty status, approved decisions, code/module map; no source edits or training; only extension implementation plan created. |
| EV0.2 | X0 feasibility | Exact matrix enumeration proposal and reuse/fallback counts; list source dependencies and contradictions; separate scientific decisions from implementation choices. |
| EV1.1 | Isolation | Core config byte hash, core archive digest and external backup, inventory/hash of original core generated artifacts before/after; extension path resolver rejects core/unsafe paths including symlinks/junctions; test both absent and existing targets. |
| EV1.2 | Core regression | Existing test suite rerun in isolated temp/output dirs; core dry-run remains 144/36/36/180, 30 tuning; no original artifact rewritten. Compare core deterministic behavior or fixtures where relevant. |
| EV1.3 | Identity | Synthetic keys distinct across study/block, size, subset order/hash, k, noise scheme and candidate; phase/commit/environment separation; same effective request deterministic. |
| EV1.4 | Storage | Atomic writes; failed/incomplete/corrupt attempts not skipped; valid resume idempotent; no overwrite successful artifact; same/cross-env duplicate scientific cells flagged; no import of pilot/tuning into final. |
| EV1.5 | Freeze | Negative tests: missing/wrong manifest, frozen=false, wrong scope/size/k/dataset/seed/subset/snapshot/commit/env/config/reuse hash/approval, dirty tree; guard fails before training/test. Separate block approvals; post-commit manifest outside tracked tree; no authorization by core manifest. |
| EV2.1 | A preflight | Actual OpenML 44130 and 44123, binary/numeric checks, version, counts, labels, missing/nonfinite/constants, exact/conflicting duplicates, sentinel/cross-split anomalies; human-approved per-dataset policy and final split fingerprints. |
| EV2.2 | A data correctness | Original core split/transform behavior preserved; train/val/test disjoint; train-only transformer and RF; noise prefix equality and independent split streams; random selector never sees label/mask; N0 aliases exact. |
| EV2.3 | A tuning | Exactly 10 candidates/dataset under approved grid; validation only (test fields NA, test functions not called), chosen by frozen tie-break rule; effective configs and candidate identity verified. |
| EV2.4 | A coverage | 96 new unique predictors + 24 RF fits, 48 new selection JSONs, 24 aliases = 120 logical rows, 3 repeats each. Core 144 remain separate; no core dataset accidentally rerun. All requested cells present and valid. |
| EV3.1 | E3 subset nesting | Inspect original split manifests; S5 subset S10 subset Sfull by original IDs; no overlap with val/test; val/test ordered IDs exactly core; stable across repeats; counts/labels/hash and canonical order recorded. Unit test that naive cap recreation is not assumed nested. |
| EV3.2 | E3 preprocessing | Spy transformer fit inputs/size; mutation of holdout/validation cannot affect fit; each size independent train-only transform; no accidental holdout access in pilot. |
| EV3.3 | E3 noise | Reconstruct core 10k noise pool and match fingerprint; map shared-row noise by ID across S5/S10/Sfull; test shuffled order, extra domain-separated RNG, same val/test pools as core (test verification only authorized final); all model noise hashes match. |
| EV3.4 | E3 reuse & seeds | Exact 10k provenance and input contract validated (not only n_train); E2 selector seed semantics reused; identical random selection across sizes; RF refit per size; MLP seeds/hyperparams fixed; anchor links source immutable. |
| EV3.5 | E3 feasibility | Predeclared full-data validation-only MLP benchmark records wall time, memory, epochs, optimizer steps; RF benchmark optional approved. No test metrics; budget/compute approved before final. |
| EV3.6 | E3 coverage | 72 new unique fits + 12 RF fits + 24 N0 aliases, 24 selected JSONs; 48 core reference logical rows; E3 view 144 rows. Verify runtime/updates and n_train/subset identities. If anchor fails, stop and revise approved budget. |
| EV4.1 | E4 ranking provenance | For each dataset/seed verify complete source ranking permutation, importances, deterministic tie break, top-d0 indices, original source seed/data/split/config/environment/noise and artifact hash; all 9 ranking sources validated or explicit approved fallback. |
| EV4.2 | E4 feature budgets | 13/26/39, 25/50/75, 27/54/81 as appropriate; RF prefix nesting before sorting selected input order; unique valid indices; random algorithm/seed same as E2 and 50% subset equals source, no random nesting claim. Matched-k; mask/labels not used by random. |
| EV4.3 | E4 reuse and timing | Validate 18 source 50% selector records and 9 full MLP references. No new training at reused anchor. Actual RF fit count 0 if reuse verified, source cost tracked separately once; counterfactual pipeline cost defined, no double-count. If approved refit, record exactly once per affected dataset/seed. |
| EV4.4 | E4 coverage | 36 new predictors and 36 new selection JSONs, 18 reused source budget rows = 54 budget rows; full MLP references separate. k and n_params stored; diagnostics correct for general k; expected random retention/rejection verified. |
| EV5.1 | Final artifacts | Successful records exact approved cells and scope hashes; 0 missing/unresolved conflicts; metrics finite in [0,1], correct n/d/k/selection counts and timing semantics; provenance and immutable source links verified. Record failed attempts separately even if resolved. |
| EV5.2 | Analysis | Synthetic fixture plus actual cross-check: pairing by dataset/repeat and matching size/budget/condition, E3 degradation uses same-size N0, E4 delta uses correct N100 anchor; sample SD ddof=1, n=1 NA, signed deltas, no duplicate source observations or compute. |
| EV5.3 | Interpretation | Descriptive only, per-seed/per-dataset and combined cohort views; negative results, sample-size vs steps, fixed split and reused holdouts; no test-based selection of k, dataset or seeds. |
| EV5.4 | Handoff | Separate extension archive and SHA-256, approved configs/decisions/manifests, source reference map, raw/sidecar/selection logs, summaries/figures, final report, environment metadata, new and reused counts; no cache, secrets, .venv; core hashes remain unchanged. |

## Mandatory gate report format

Milestone / status / requirement IDs / files & diff / commands and exact outcomes / artifacts (path + hash where relevant) / counts expected vs observed / scientific assumptions or deviations / limitations / blockers / pending approval / next recommended batch. Include whether Git refs, config and core artifact hashes were unchanged. Stop after approved batch. No automatic progression to freeze/final/merge.

## Count reconciliation (target, not actual)

- Core E1/E2: 144 unique predictors, 36 RF fits, 36 aliases, 180 logical rows; immutable.
- A: +96 predictors, +24 RF, 24 internal aliases, 120 logical rows; +20 tuning max.
- B: +72 predictors, +12 RF, 24 new internal aliases, 48 core logical references; 144 E3 logical rows.
- C: +36 predictors, +0 RF if reuse verified (up to +9 with approved refit), 18 core selector references = 54 budget rows; 9 unpruned MLP reference rows separately.
- Total actual unique final predictor fits across all blocks = 348 if reuse succeeds (144+96+72+36). Actual RF fits = 72 if all rankings reused; tuning = max 50 across core and A. Do not sum logical views to claim more independent observations. Report actual new selector files, fit counts, references and attempts separately.

## X2b.1-R Review Remediation Gates (F1–F6, Extension-Only)

| Finding | Gate | Required evidence |
|---|---|---|
| **F1** | Frozen split & dataset integrity | `split_manifest_sha256`, `split_content_sha256`, canonical `split_id`, ordered disjoint row IDs/indices, plus actual raw & processed snapshot hashes verified against frozen dependencies before holdout evaluation. Negative tests cover index tampering with unchanged `split_id`, raw change with unchanged processed snapshot, and post-freeze split mutation. |
| **F2** | Fail-closed missing Core dependency | `collect_block_a_dependency_fingerprints` fails closed (`FileNotFoundError`) when `configs/experiment.yaml` is missing; zero fallback to expected hash. |
| **F3** | Batch authorization contract | Freeze manifest preserves full scientific scope (`96` cells); batch authorization (`--seed`/`--seeds`/`--batch-id`/`--batch-auth-ref`) restricts executed subset (`Batch 1 = seed 42` only) and is persisted to gitignored execution batch logs; operational-only contract limitation documented. |
| **F4** | Strict final artifact audit | Analyzer enforces exact cell membership, keys, `effective_model_config_hash`, metric/diagnostic/RF full ranking permutation + lexsort tie-break + Top-k consistency, shared MLP family seeds, shared noise fingerprints, and duplicate/conflict quarantine; distinguishes `PARTIAL_BATCH_VALID` from `FULL_MATRIX_PASS`. |
| **F5** | Portable references & strict resume | New selection JSON references stored as repository-relative POSIX paths inside block output root (no absolute host paths); extension resume validator verifies CSV/sidecar/provenance and full selection JSON validity before skipping. |
| **F6** | Batch completion & CLI exit status | Failed cells persist failed attempt records while continuing remaining cells; batch execution summary reports expected, new success, valid resumed, failed/incomplete, and wall-clock runtime; CLI exits non-zero when batch is incomplete. |
