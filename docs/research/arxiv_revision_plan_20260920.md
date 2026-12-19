# Manuscript revision plan

The author approved the editorial review in `arxiv_editorial_review_20260920_uk.md`.
Apply its recommendations in the existing workspace, preserving the author's
name and leaving all changes uncommitted. Do not submit or publish anything.

**Goal:** a clearer, scientifically faithful manuscript, checked PDF and portable
arXiv source archive, with any unavailable evidence explicitly documented.

**Approach:** retain empirical JSON and inferential decisions; rewrite prose and
presentation around the distinction between training variability and uncertainty
across participants. Recover scientific details from verified sources only.

- [x] Inspect accessible study metadata for HBN counts, cohort descriptions,
  dataset versions and family relationships; identify unresolved author inputs.
- [x] Revise all manuscript sections and title; add head definitions/parameter
  counts, window aggregation, calibration direction and precise bootstrap/Holm
  wording. Preserve estimates, intervals and primary/exploratory boundaries.
- [x] Add dataset citation and accurate code/data availability and ethics context.
- [x] Replace machine-specific fonts and raw bibliography formatting; consolidate
  figures and use readable table labels through the existing asset renderer.
- [x] Add minimal portable packaging/build support, including all used assets.
- [x] Update manuscript/content tests only where wording or layout changed while
  retaining their scientific assertions; test affected asset/build behavior.
- [x] Build locally and from an extracted archive, check warnings, render all PDF
  pages, and review visually.
- [ ] Complete the focused independent review. The reviewer agent supplied
  corrections that were incorporated, then stopped at a usage limit. Human
  review remains recommended before submission.
- [x] Update readiness/reproduction documentation with verified checks and genuine
  unresolved items. Report limitations without claiming submission readiness
  when required source evidence is unavailable.

Validation uses the existing manuscript, asset and documentation tests, the
article audit, clean LaTeX compilation, a source dependency check and PDF visual
inspection. No retraining, changed prediction vectors or new confirmatory claims.

Final checks: 813 tests passed; the layer-wise audit passed; all 61 retained
result files are unchanged; the 39-file source archive builds independently to
an 18-page PDF whose extracted text matches the local build. The subsequent
[`cohort recovery audit`](cohort_metadata_recovery_20260920.md) recovered the
primary HBN counts and selected ds006780 demographics with exact identity
checks. Remaining limitations are documented in
[`submission_readiness.md`](submission_readiness.md).
