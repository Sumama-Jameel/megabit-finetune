# Changelog

## Unreleased — production-grade remediation (this repo only; corpus read-only)

- CorpusAdapter reads the tiered `catalog.json` + `splits/` contract; canonical
  bare `task_id` (`megabit-` accepted as alias, never emitted); every sample
  sha256 verified against `catalog.json`, hard error on mismatch; corpus tier /
  `eligible_*` / `flags` / `rule` exposed; unknown contract refused; explicit
  legacy fallback `--corpus-contract v3` (no silent downgrade). No retired
  `training_manifest.json`.
- Corpus owns tier (single owner). Six `sft` rows visible; two supervised rows
  enter SFT with `flags.negative_example` respected; quarantined + research
  never train, even with a flag; `network_dependent`/`quarantine_test_only`
  no longer admitted; no invented annotation. `sft_exclusions.json` regenerated
  (21 briefing-ineligible + 0 schema-invalid; `generated_by` + release digest;
  kit fails on disagreement).
- Tier-aware splitting: trainable filtered before holdout; stratified by tier +
  repository; `eligible_rows`, `excluded_rows`, tier histogram, corpus release
  digest; `split_hash` + `plan_hash`; `train + val + eval == eligible`.
- DatasetGate: 4 fail-closed checks (split overlap, corpus-tier violation,
  message-level fixture leakage both directions, authored shingle collision);
  real `hidden_strings_checked`; no pass on zero checks; wired in.
- Fixtures: provenance (`origin`, `source_episode`, `source_sha256`,
  `split_hash`, schema digest); recovery regenerated eval-only; totals
  172/75/40/30; manifest digest; `fixtures verify/lint`. No data added to git.
- Serialization/template honesty; pinned protocol; `arguments` stored as JSON
  objects (docs corrected); `arguments_raw` kept; kept b37 rejection; no silent
  drop; no synthesized field; honest `not_run`.
- CPT/SFT: assistant-only masking; complete transcripts; authentic
  results/failures; `dropped_turns`; token coverage; CPT not interchangeable
  with SFT; no retraining. T4-safe dtype/attn fallback with reasons preserved.
- Benchmarks: enabled requires pinned `image_digest`; config error at `doctor`;
  ship legs disabled with reason; honest `not_run`; no fake scores; no GPU /
  no network; no paid.
- Evidence pack + release: deterministic manifest; `tools/release.py`
  `verify-release`; tampered artifact fails; no builder import; repo-only.
- Packaging: corpus bundle generated read-only under tiered contract; no
  `training_manifest.json`; versioned name; committed digest; bundle out of git;
  no personal paths.
- Docs generated; stale counts purged; `REMAINING_WORK.txt` removed; isolation
  hardened; offline CPU `make check`.
- Corpus itself + MegaBit engine: **unchanged**; dataset not degraded; no
  historical result deleted; superseded labelled; external results not local.
