# Supervisor decisions — PROVISIONAL

Recorded 2026-10-19. My supervisor is abroad and will review later. Until
then the decisions below are mine, made so the work can continue. **Every
decision here is provisional — pending supervisor review.** None of them is
a supervisor approval, and nothing in the repository may describe one as
"approved by the supervisor" until the review has happened.

Item IDs refer to `docs/baseline/issues.md` (A*, C*) and
`docs/baseline/improvement_plan.md` (Tiers, T*, D-*, H*).

## Rule for all decisions

**No change replaces v46 behaviour by default.** Every new behaviour sits
behind a flag or a separate arm whose default is off, and every result table
reports the v46 baseline (Tier 0) alongside.

- *Status:* provisional — pending supervisor review.
- *Reason:* if the supervisor rejects any item, the rejected arm is dropped
  and every other result still stands, because nothing was measured against a
  moved default.
- *How to revert:* nothing to revert in the code. Delete the rejected arm's
  flag, arm entry and rows from the result tables.

This rule refines improvement plan §0 and "Each tier's adopted change becomes
part of the reference". A change that wins on validation may serve as the
*comparison* reference for a later tier (Tier 0′, stacked arms). It never
becomes the code default, and the v46 baseline row stays in every table.

## Decisions

| # | Item | Provisional decision | Plan decisions covered |
|---|---|---|---|
| PD-1 | Tier 0: all fixes, the ARC-Easy cache build, the baseline runs | Proceed; no approval needed | D-1 |
| PD-2 | A7 soundness-gated validator target | Implement only as an extra arm behind a flag. The v46 target stays the default and the main baseline | D-5 (A7 part) |
| PD-3 | Tier 1: larger generator, contrastive prompts, attack verification, multiple samples | Proceed behind flags, each as a separate arm. v46 generation stays the default cache | D-4 |
| PD-4 | Tier 2: training budget, separate LR group for phase/temperature scalars | Proceed behind flags as separate arms | D-6 (T2b budget arms) |
| PD-5 | Tier 3: C1 signed readout, C2 ρ = π/2 arm, C3 abstention; path Hamiltonian arms H0/H1/H2 | Proceed as separate pre-registered arms. The v46 readout stays the default | D-7, D-8, D-9 (C3 part), D-12, D-13, D-15 |
| PD-6 | C4/C5 (Tier 4) | Deferred | D-9 (C4/C5 part) |
| PD-7 | Tier 0 epoch count | At most 20 epochs, early stopping patience 5 | D-2 |
| PD-8 | Which arm is "qAIR" | Primary F0 (full pipeline with LLM prior, the capstone's reported configuration); secondary A3 (no LLM prior) | D-3 |
| PD-9 | `amp_entropy` | Logged as a diagnostic only | D-5 (`amp_entropy` part) |
| PD-10 | Stopping rule for training | Early stopping on validation accuracy, patience 5, at most 20 epochs; pre-registered, never chosen after seeing results | D-10 (training part) |
| PD-11 | Primary success criterion | Primary qAIR arm beats both direct LLM baselines on full ARC-Easy test, 3 seeds, paired bootstrap with Holm correction, p < 0.05; the win has the same direction in all 3 seeds; per-seed exact McNemar p-values reported; v46 baseline reported alongside | D-11 |
| PD-12 | Path Hamiltonian pair head | Directed pair terms per `path_hamiltonian_design.md`, with a symmetric-only head as an ablation | D-14 |
| PD-13 | Research stopping rule | If no Tier 1 cache passes the evidence gate: report "no signal", stop architecture work, write up the negative result | D-10 (research part) |
| PD-14 | Statistics (B6): comparison families | Two Holm families. Primary (PD-11): F0 vs {LLM option likelihood, LLM letter pick}, Holm over 2. Secondary: {A3 (v46), P0, P1} × the same two baselines, Holm over 6, reported but not used for the main claim. Per-seed exact McNemar; item-level paired bootstrap averaging the 3 seeds; PD-11's 3-seed rule alongside | D-11 (statistics part) |
| PD-15 | Tier 1 staging order | T1c (attack verification) first: T1c → T1a → T1b → T1d. A deviation from the pre-registered order under PD-3, justified by the train/validation gate finding (implied η ≈ 0.9) | D-4 (order) |
| PD-16 | T1c steps 2–3: verifier and regeneration | Approved as in `t1c_verifier_proposal.md`, conditional on train-audit η̂ ≥ 0.05; threshold log p(Yes) − log p(No) > 0 by default, Youden's J only with ≥ 20 labels per class (else stop and label 100 more train attacks); verifier stop rule; `stance_failed` baseline reported, flag never fed to the model outside the masking arm; blinded second audit (100 verified + 50 unverified) | D-4 (T1c) |
| PD-17 | U1 pre-registered rule details | F0 decides, A3 reported; an AUROC CI wholly below 0.5 counts as not met. Recorded before the input-ablation result (Step 7 cell 9) is read | — (new item U1) |
| PD-18 | E15: accepting the rebuilt train/test cache | Each rebuilt split is accepted as a content-equivalent restoration only if its text hash (`hypotheses_sha256`) equals the canonical manifest's; otherwise stop, copy nothing into the canonical folder, report. Canonical manifest stays the reference; a new manifest is written alongside. Recorded before train/test are rebuilt | — (incident E15) |

Every D-item in `improvement_plan.md` §2 now has a provisional decision.
PD-7 to PD-12 were recorded 2026-10-19, after PD-1 to PD-6; PD-13 and the
PD-7 / PD-11 amendments later the same day.

### PD-1 — Tier 0: proceed

- *Status:* provisional — pending supervisor review.
- *Reason:* Tier 0 fixes bookkeeping, reproducibility and statistics. It
  does not change what v46 computes, so it is the measurement every other
  decision depends on.
- *How to revert:* the Tier 0 fixes are separate commits on `baseline`. Revert
  them one by one with `git revert <hash>` (hashes in `issues.md` §1). The
  cache and run outputs are untracked files and can be set aside.
- CLAUDE.md still applies: any T4 run over about 1 hour needs my go-ahead
  first.

### PD-2 — A7: extra arm behind a flag

- *Status:* provisional — pending supervisor review.
- *Reason:* A7 changes the training objective. As an extra arm it can be
  measured against the unchanged v46 target, which stays the default and the
  main baseline.
- *How to revert:* remove the flag and the arm. The default path is the v46
  target, so no other result changes.
- CLAUDE.md's rule "never apply the v47 patch without supervisor approval" is
  **not** changed by this record. The arm is written against the current code;
  the v47 patch may be read for reference but not applied.

### PD-3 — Tier 1: flags, separate arms, v46 cache stays the default

- *Status:* provisional — pending supervisor review.
- *Reason:* each option (T1a generator, T1b contrastive prompts, T1c attack
  verification, T1d M samples) changes the evidence the model sees. As
  separate flagged arms each is a single-variable comparison against the v46
  cache.
- *How to revert:* drop the flag and its cache folder. Tier 1 caches are
  written to new folders; the v46-generation cache is never overwritten.

### PD-4 — Tier 2: flags, separate arms

- *Status:* provisional — pending supervisor review.
- *Reason:* a longer budget (T2b) and a separate LR group (T2c) change
  training dynamics, not the architecture. As separate arms they are compared
  with the v46 recipe.
- *How to revert:* remove the flags. The defaults are the v46 epoch count and
  the v46 optimizer groups.
- Runs over 1 hour (e.g. the 30-epoch arms) still need my go-ahead
  (CLAUDE.md).

### PD-5 — Tier 3 and the path Hamiltonian: pre-registered arms

- *Status:* provisional — pending supervisor review.
- *Reason:* C1, C2, C3 and H0/H1/H2 change the readout, the central claimed
  mechanism. Pre-registered separate arms keep the v46 Born readout as the
  default and the reference, so each result is a falsifiable test, not a
  redefinition of qAIR.
- *How to revert:* remove the arms and the default-off flags (`readout="path"`
  for H0/H1/H2; the C1/C2/C3 flags). `models/path_hamiltonian.py` is a new file
  and can be deleted. C3 risk–coverage curves are measurement only; C3 pruning
  is not part of this decision.
- The prediction for each arm is written into the plan before the run (plan
  §0 rule 6); H2 requires its H2s capacity control (plan D-13).
- CLAUDE.md rule 7 ("Category C issues need supervisor approval before any
  change") is **not** changed by this record. Under it, the C1–C3 arms are
  proposed and implemented only after I explicitly confirm each one in the
  session, as with any other change.

### PD-6 — C4/C5: deferred

- *Status:* provisional — pending supervisor review.
- *Reason:* C4 (encoder) and C5 (cleanup) change the pipeline and parameter
  counts. They come after the Tier 1 to Tier 3 results.
- *How to revert:* nothing to revert; take them up when the supervisor
  approves.

### PD-7 — Tier 0 epoch count: at most 20, patience 5

- *Status:* provisional — pending supervisor review.
- *Reason:* the v46 run trained for 8 epochs on 80 questions (about 40
  optimizer steps, dossier B8); a fixed cap with early stopping on validation
  gives every arm the same, pre-stated budget on full data.
- *How to revert:* set the cap and patience back to the supervisor's choice
  in `config.py` (`EPOCHS`, `PATIENCE`; today 30 and 5) and rerun Tier 0.
  Checkpoints record both values in their provenance, so runs under either
  budget stay distinguishable.
- **Tier 0 definition (amendment 2026-10-19):** Tier 0 is "the v46
  architecture trained under the pre-registered protocol (PD-7 / PD-10: at
  most 20 epochs, patience 5)". The capstone's 8 epochs on 80 training
  items is an explained deviation, recorded in plan Tier 0 "Recipe": it was
  a 20-question development budget (about 40 optimizer steps, dossier B8),
  not a protocol, and it is reported as the capstone's number, never as
  Tier 0.
- T2b's budget arms are re-specified relative to 20 epochs in the plan (a
  30-epoch-cap arm, same patience).
- At the assumed 2.4–7 min per epoch [ASSUMPTION, plan §0.2] a 20-epoch run
  takes 48–140 min on T4. Runs over 1 hour are expected; I run them myself
  on Colab.

### PD-8 — qAIR arm: F0 primary, A3 secondary

- *Status:* provisional — pending supervisor review.
- *Reason:* F0 is the configuration the capstone reported. A3 is always
  reported next to it, because F0 contains the cloze score as a feature and
  A3 shows whether the reasoning adds anything without it.
- *How to revert:* swap the arm named in plan §3 item 1. Both arms are run
  in every comparison, so no rerun is needed.

### PD-9 — `amp_entropy`: diagnostic only

- *Status:* provisional — pending supervisor review.
- *Reason:* it is a measurement of the collapse, useful as a reference value
  for later tiers; it never enters the loss or model selection.
- *How to revert:* remove the metric from the logging. No result depends on
  it.
- It is written against the current code; the v47 patch is reference only
  (CLAUDE.md, PD-2).

### PD-10 — Training stopping rule: pre-registered early stopping

- *Status:* provisional — pending supervisor review.
- *Reason:* the stopping rule is fixed before any run so it cannot be chosen
  after seeing results (plan §0 rules 4 and 6): validation accuracy, patience
  5, at most 20 epochs, the same for every arm and seed.
- *How to revert:* change the rule in the plan and rerun; the history in
  every checkpoint records the epoch each run stopped at.
- **Note:** plan D-10 also asks the *research* stopping rule; that is PD-13.
  PD-10 is the training stopping rule only.

### PD-11 — Primary success criterion

- *Status:* provisional — pending supervisor review.
- *Reason:* fixed before any test-set evaluation (plan §0 rule 4), so the
  test is evaluated once and the claim cannot move after the result.
- *How to revert:* edit plan §3 before any test evaluation. After a test
  evaluation, a changed criterion is reported as a post-hoc change.
- **Amendment 2026-10-19:** both stricter conditions of plan §3 item 4 are
  part of PD-11: qAIR's accuracy exceeds each baseline's in all 3 seeds, and
  per-seed exact McNemar p-values are reported. All conditions must hold.

### PD-12 — Directed pair head, symmetric-only ablation

- *Status:* provisional — pending supervisor review.
- *Reason:* the directed (a, b, r) pair terms are the design in
  `path_hamiltonian_design.md`; the symmetric-only head (arm H1-sym) tests
  whether the direction matters.
- *How to revert:* make the symmetric head the default and keep the directed
  one as the ablation; both are built behind the default-off `readout="path"`
  flag (PD-5).

### PD-13 — Research stopping rule: no signal, stop, write it up

- *Status:* provisional — pending supervisor review.
- *Reason:* by the data-processing argument (dossier D1), if the hypotheses
  carry no information about the answer beyond the question and options, no
  aggregator can extract any, so architecture work on such a cache cannot be
  interpreted. The rule is fixed before Tier 1 so it cannot be chosen after
  the gate result.
- *Rule (plan D-10, as written):* if no Tier 1 cache passes the evidence gate
  (plan Tier 1 "pre-training gate"), report "no signal" as the finding,
  stop architecture work (Tiers 2–4 at most as mechanism checks with the
  pre-stated expectation of no accuracy change), and write up the negative
  result.
- *How to revert:* if the supervisor rejects it, continue Tiers 2–4 on the
  best available cache and state in every result that the cache failed the
  gate.

### PD-14 — Statistics: two Holm families (B6)

- *Status:* provisional — pending supervisor review. Decided by the user
  2026-10-28, before any test-split result exists.
- *Rule:*
  - **Primary family (the PD-11 success criterion):** F0 vs LLM option
    likelihood and F0 vs LLM letter pick; Holm over these 2.
  - **Secondary family:** A3 (v46), P0 and P1 vs the same two baselines;
    Holm over these 6. Reported, never used for the main claim.
  - Each comparison: an item-level paired bootstrap (10,000 resamples,
    seed 0; each resampled item keeps all 3 seeds, which are averaged), the
    two-sided p of the centred bootstrap, and exact McNemar per seed.
    Records are never pooled across seeds (dossier B6).
  - PD-11 is met only if both primary comparisons have Holm-adjusted p < 0.05,
    a positive difference, and higher accuracy in every seed.
- *Reason:* one pre-registered primary claim keeps its error rate at 5 %
  instead of spending the correction on comparisons that do not decide it.
- *How to revert:* edit `evaluation/stats.py` (`PRIMARY_FAMILY`,
  `SECONDARY_FAMILY`) before any test evaluation; afterwards a change is
  reported as post hoc.

### PD-15 — Tier 1: attack verification (T1c) first

- *Status:* provisional — pending supervisor review. Decided by the user
  2026-10-28. **A deviation from the pre-registered staging order** under
  PD-3 (T1a → T1b → T1c → T1d).
- *Reason:* the full Tier 0 cache's gate (train and validation only; test
  never seen) shows support above chance (0.335 / 0.330), attack
  disagreement below chance (0.180 / 0.172) and the support − attack margin
  at chance; the first-order implied η is ≈ 0.9 (dossier D1, D5). The attack
  channel cancels the support signal, so verifying attacks is the change
  most likely to make the gate statistic informative.
- *New order:* T1c → T1a → T1b → T1d, each still judged on validation only,
  each a single-variable step behind its own flag; v46 generation stays
  the default cache.
- *How to revert:* restore the PD-3 order before any Tier 1 cache is built.

### PD-16 — T1c steps 2–3: verifier and regeneration, with conditions

- *Status:* provisional — pending supervisor review. Decided by the user
  2026-12-05, before the train audit was scored and before any verifier
  code was written.
- *Scope:* `docs/baseline/t1c_verifier_proposal.md` as written, with:
  1. **Condition:** proceeds only if the train audit gives η̂ ≥ 0.05
     (otherwise T1c is dropped, as pre-registered).
  2. **Threshold (pre-registered default):** an attack passes iff
     log p(Yes) − log p(No) > 0. Youden's J replaces it only if the 100
     train labels have ≥ 20 rows in each class (`ARGUES_WRONG` and not);
     otherwise **stop** and the user labels 100 more train attacks first.
  3. **Verifier stop rule:** if the verifier's AUROC CI on the train labels
     includes 0.5, T1c stops there; that is the finding.
  4. **`stance_failed` leakage guard:** attacks on the correct option may
     keep failing, so the flag may itself predict the answer. Report on
     validation the baseline "pick the option whose attack is
     `stance_failed`" with its accuracy against chance. The flag is never
     fed to the model except in the separate masking arm.
  5. **Second audit, blinded:** 100 verified + 50 unverified validation
     attacks, shuffled together; the labeller does not know which are which.
  6. `attack_audit.py score` reports the signed attack signal
     p(`ARGUES_WRONG`) − p(`SUPPORTS`) with a 95% CI (implemented `66c554a`).
- *Reason:* a data-driven threshold on fewer than 20 rows per class is
  unstable; a fixed default avoids tuning on a handful of labels.
- *How to revert:* before the verifier is run, edit this entry and the
  proposal; afterwards any change is reported as post hoc.

### PD-17 — U1 rule: F0 decides; CI below 0.5 is not met

- *Status:* provisional — pending supervisor review. Decided by the user
  2026-12-05, **recorded before the Step 7 cell 9 (input ablation) result is
  read**.
- *Rule (improvement_plan.md, U1):* U1 is dropped if, **for F0**, the AUROC
  95% CI includes 0.5 for both collapse entropy and answer entropy. A CI
  wholly below 0.5 (entropy higher on correct items) counts as **not met**.
  So U1 proceeds only if at least one entropy has an F0 AUROC CI wholly
  above 0.5. A3's numbers are reported and do not decide.
- *How to revert:* only before the cell 9 output is read.

### PD-18 — E15: rule for accepting the rebuilt train and test cache

- *Status:* decided by the user 2026-12-06, **recorded (this commit) before
  train and test are rebuilt** (Step 7 cell 11b).
- *Evidence it rests on:* the validation probe (cell 11, `89975f8`) gave
  `CONTENT_EQUIVALENT`: 570/570 identical texts and labels; max abs
  difference 0 for H, O, Q and llm_logprob (bit-identical); margin
  correctness identical on 570/570; text hash `e6dc51ac…` equals the
  manifest's. The file hash differs only by the build metadata (torch
  2.14.1 vs 2.11.0).
- *Rule:* the canonical train and test files are gone, so only the text
  hash can be compared. Each rebuilt split is accepted as a content-
  equivalent restoration **only if** its `hypotheses_sha256` equals the
  canonical manifest's. Otherwise stop, copy nothing into the canonical
  folder (no split, not even one that matched), and report.
- *On acceptance:* copy train and test into `cache/arc_easy/` (never over a
  file); write a new manifest alongside the canonical one, which stays the
  reference; re-check all three splits on content (validation: canonical
  file hash; train/test: restored file hash and the canonical text hash);
  back up all three splits; cell 10 (train audit) re-enabled.
- *How to revert:* only before cell 11b runs; afterwards a change is
  reported as post hoc.

## After the supervisor's review

For each row: change "provisional — pending supervisor review" to the
supervisor's decision and its date. If the decision differs, record the
difference and the action taken (arm removed, flag default kept, etc.). Then
update `improvement_plan.md` §2 and the Step 8–10 prompts.
