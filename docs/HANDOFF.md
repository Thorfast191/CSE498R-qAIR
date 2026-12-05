# HANDOFF

Builder: Claude Code · Reviewer: Claude on claude.ai (reads GitHub) · Runs
and decisions: the user. Updated at the end of every session (CLAUDE.md).

**Last updated:** 2026-12-05 · Tier 1 started (PD-3, PD-15, T1c first) ·
**PINNED_COMMIT = `66c554a`** (`bb7adc8` also works: cells 9 and 10 are the
same) · waiting for your audit score

## Done this session
| Item | Commit |
|---|---|
| Input ablation on validation + entropy error-prediction diagnostic; notebook cell 9 | `b819ddc` |
| U1 proposed item in `improvement_plan.md` | `911ded7` |
| T1c step 1: `attack_audit.py` sample / score, rubric, notebook cell 10 | `bb7adc8` |
| T1c steps 2–3 proposal (`t1c_verifier_proposal.md`); issues D5, research log | `4d29bc0` |
| `score` also reports the signed attack signal p(ARGUES_WRONG) − p(SUPPORTS) with a 95% CI (decision 1c) | `66c554a` |
| Decisions recorded: **PD-16** (T1c steps 2–3 approved with conditions), **PD-17** (U1 rule), before cell 9 is read | `23f7c8f` |

Tests: 391 passed, 2 skipped. No model or forward-pass change. No verifier code.

## Decisions recorded (2026-12-05, `supervisor_decisions.md`)
- **PD-16:** T1c steps 2–3 go ahead only if η̂ ≥ 0.05. Threshold s > 0 by
  default; Youden's J only with ≥ 20 labels per class, else I stop and you
  label 100 more train attacks. Stop T1c if the verifier's AUROC CI includes
  0.5. Report a "pick the `stance_failed` option" baseline; the flag reaches
  the model only in the masking arm. Second audit blinded (100 verified +
  50 unverified).
- **PD-17:** U1 is decided on F0, with A3 reported; an AUROC CI wholly below
  0.5 counts as not met.

## Decisions needed
None now. Next input: your train-audit score.

## Next step
1. You run cells 9 and 10, label the CSV and score it.
2. If η̂ ≥ 0.05 and each class has ≥ 20 labels, or the default threshold
   applies: I implement PD-16 (verifier, regeneration, staging build, gate,
   `stance_failed` baseline, blinded second-audit sampler), test on CPU and
   give a new PINNED_COMMIT. If η̂ < 0.05: T1c is dropped and T1a is next
   (PD-15).

## Colab (Step 7 notebook, T4; any `SESSION_NUMBER`)
1. Cell 0: `PINNED_COMMIT = "66c554a"`. Run cells 0–3.
2. Cell 9: input ablation (≈ 15 min [ASSUMPTION]); reads `step7_2966775/ckpt`.
   Paste the table.
3. Cell 10: draws the audit sample to
   `t1c_attack_audit/attack_audit_train_s20261205.csv`.
4. Label all 100 rows by `docs/baseline/attack_audit_rubric.md`; do not open
   the `.meta.json` first. Then locally, at `66c554a` or later:
   `python scripts/attack_audit.py score --labels <labelled.csv>`; paste the
   output.
