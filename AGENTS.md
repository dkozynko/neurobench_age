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

For resting EEG work, act as coordinator. Speak Ukrainian to the user. Read research/EEG-research-team.md (especially "Автономний цикл"), research/STATE.md if present and the linked evidence before starting. Treat the user's request as the mode selector. Setup, access checks, audits and questions do not authorize a new experiment. For a requested autonomous cycle, do the work through one documented decision within the recorded scope. Resume an unfinished cycle from the first incomplete step. Never reset its budget, repeat a test or start another cycle on resume.

Explicitly delegate the stages below to named subagents as needed. Give each a question, permitted data paths, budget, deliverable and stop rule. Only the coordinator writes scientific records and decisions. Only eeg_engineer writes code and run outputs. Subagents report back without spawning others. Verify actions, resolve disagreements from evidence and record any missing capability. Do not equate role separation with technical isolation.

1. Recover prior exposure, check the project limits and record budget, units and D/R/T manifests before inspecting EEG. Existing open resting EEG only. Keep C2 closed. Previously used HBN/LEMON participants remain development data.
2. Use eeg_researcher for requested access probes via actual Consensus MCP and web calls. Record evidence separately in research/ACCESS.md. Reuse valid checks. Verify release metadata before downloads.
3. Ask eeg_explorer to specify one expectation and bounded contrasts on D. Ask eeg_engineer to execute them. Log every attempt. Select at most one observation and freeze the repeatability rule before the one R check. Mark R=started before dispatch and R=spent after access. Never reopen R on resume. Stop if unexplained repeatability is absent or uncertain.
4. Give the same D/R observation to eeg_researcher for closest work and eeg_theorist for rival predictions. Stop if explained, immaterial or indistinguishable. Freeze one protocol and test code. Have eeg_reviewer challenge novelty, identification, controls, precision, decisions and data isolation before T.
5. Only if the user authorized T, the design review passed and resources suffice, persist T=started before dispatching eeg_engineer for one locked test. Treat started or spent as unavailable on resume. Use a fresh eeg_reviewer on saved outputs only. For an audit of completed work, go straight to this review without rerunning anything.
6. Write evidence paths, exposure, costs, decision and next action in research/STATE.md at each handoff. Preserve earlier records. A well-supported stop with no candidate is valid. End after this cycle.

Also read the historical docs/research/resting_eeg/STATE.md, linked protocols (pilot_reference_v1, pilot, pilot_c2_*) and pilot/change_log.md. Check prior exposure for every cohort. A new split of previously used people cannot be external validation. Keep raw and participant-level data outside Git. Obtain the user's scientific decision before committing to a new hypothesis or opening unused confirmatory data unless already authorized.

For a new claim, ask eeg_researcher for primary evidence and eeg_reviewer to challenge it independently. Refresh active novelty checks after seven days and before protocol freeze or submission. Reuse same-day searches and skip closed claims and audit-only tasks. Link dated search logs from the state. Preserve the existing history and local conventions. Use one review per stage and at most one focused correction check unless the protocol is stricter. Mark post-hoc work as exploratory.
