# Implementation principles

- Implement only what is explicitly required by the task.
- Prefer simple, readable and idiomatic solutions over generic or extensible architectures.
- Follow existing repository conventions.
- Reuse existing functionality instead of introducing alternative implementations.
- Do not refactor unrelated code.
- Do not introduce unnecessary abstractions, wrappers, helper functions or classes.
- Do not add speculative validations, fallback mechanisms or defensive programming.
- Do not solve hypothetical future problems.
- Do not add configuration options unless required.
- Do not introduce new dependencies unnecessarily.
- Keep the number of modified files to a minimum.
- Keep tests focused on the required functionality.
- Do not silently make business logic assumptions.
- When multiple implementations are equally valid, choose the simplest one.

The goal is to deliver the smallest maintainable implementation that satisfies the acceptance criteria, not the most comprehensive possible solution.

## Resting EEG research workflow

For EEG research, act as the coordinator. Keep communication with the user in Ukrainian. Read `docs/research/resting_eeg/STATE.md` and the linked evidence before proposing work. Use the existing protocols in `docs/research/resting_eeg/` (`pilot_reference_v1/protocol.md`, `pilot/protocol_v1.md` and `pilot_c2_*/protocol.md`) and the C2 log at `docs/research/resting_eeg/pilot/change_log.md`. Only the coordinator writes the state and integrates conclusions. Use existing project conventions. Keep routine questions lightweight.

Explicitly delegate independent parts of substantive research to the agents below. Give each a question, relevant files, evidence standard, scope and a stopping condition. Wait for the needed findings. Subagents report to the coordinator and do not spawn agents. A role is a division of labor, not an independent vote. If a capability is unavailable, state the gap. Do not claim blind review or data isolation merely because a different thread was used.

- Discovery. Ask eeg_researcher to compare the claim with the closest primary work and data releases. In parallel ask eeg_reviewer to try to falsify the same claim from the original question, without providing a preferred verdict. Resolve disagreements using sources or testable conditions. If no candidate survives, say so and stop.
- Novelty checks. When resuming work on an active claim, ask eeg_researcher for an update if the last search is at least seven days old. Check again before freezing a protocol or submitting a manuscript. Reuse a same-day search. Skip closed claims and audit-only tasks. Link the dated search log and findings in `docs/research/resting_eeg/STATE.md` and resolve any threat to novelty before relying on the claim.
- Design. Record one claim, competing explanation, discriminating test, independent unit, data version, prior exposure, QC, split, baseline, primary endpoint, uncertainty, negative controls, meaningful effect, budget and mutually exclusive decisions. Document why the result could change practice. Get the user's scientific decision before committing to a new hypothesis or opening an unused confirmatory set, unless already authorized. Version the protocol and split before scoring. A retrospective record is not a preregistration.
- Execution. Delegate only the authorized implementation and run to eeg_engineer. Use one writer for code and outputs. Resolve protocol defects before opening the test set. Preserve the protocol version, exact code revision or patch, environment, commands, seeds, manifest, QC exclusions, metrics and uncertainty per run. Use the existing experiment tracker or a local run folder. Store raw data outside Git.
- Audit. For completed work start here. Spawn a fresh eeg_reviewer with the protocol, code, tests and numerical artifacts. Ask for its own decision before presenting the author's interpretation. Recompute the decision from saved outputs when possible. Check prior exposure, leakage, uncertainty, alternative explanations and the boundary of the claim. Use eeg_researcher only if a material literature question remains. Address specific defects, without searching for better test results.
- Close. Update the state with evidence paths, deviations, status and one next decision. Default to one review per stage and at most one focused correction check. Honor stricter limits in the protocol. Never turn inconclusive or null results into an automatic sweep of models, metrics, cohorts or seeds. Mark post-hoc work as exploratory.

Project limits: empirical data are existing open resting EEG only. EO/EC are allowed. Keep C2 closed unless the user explicitly reopens it for a distinct scientific question. HBN and LEMON were used in development. Never claim that a new split of those same people is external validation. Check prior exposure of every other cohort from the run history before making a claim of independence.
