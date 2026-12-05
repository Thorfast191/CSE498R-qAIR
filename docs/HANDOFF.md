# HANDOFF

Builder: Claude Code · Reviewer: Claude on claude.ai (reads GitHub) · Runs
and decisions: the user. Updated at the end of every session (CLAUDE.md).

**Last updated:** 2026-12-05 · Tier 1 started (PD-3, PD-15, T1c first) ·
**PINNED_COMMIT = `bb7adc8`** · two Colab cells ready, nothing run yet

## Done this session
| Item | Commit |
|---|---|
| Input ablation (approved): A3/F0 × seeds 0/1/2 on validation, test refused in code, + Q := zeros, paired item bootstrap; collapse/answer entropy vs errors (mean correct vs wrong, AUROC + CI, risk-coverage, AURC). Notebook cell 9 | `b819ddc` |
| U1 uncertainty-triggered evidence: proposed item in `improvement_plan.md` (docs only) | `911ded7` |
| T1c step 1: `attack_audit.py` sample / score, `attack_audit_rubric.md`, notebook cell 10 | `bb7adc8` |
| T1c steps 2–3 proposal `docs/baseline/t1c_verifier_proposal.md`; issues D5, research log | `4d29bc0` |

Tests: 390 passed, 2 skipped (was 365; +25). No model or forward-pass change.

## Decisions needed
1. **T1c verifier + regeneration** (proposal doc): same Qwen2.5-0.5B, Yes/No
   log-prob, τ by Youden's J on the 100 train labels; R = 3, keep the
   original on failure plus `stance_failed`; flag off by default; staging
   cache copied from the Tier 0 validation cache (attacks are the only
   change); gate 164/570 and McNemar p < 0.05; ≈ 15–45 min T4.
   Recommendation: approve after the train audit, if η̂ ≥ 0.05.
2. Blinded second audit (100 verified + 50 unverified validation attacks,
   shuffled). Recommendation: yes.
3. Verifier stop rule: stop T1c if its AUROC CI on the train labels includes
   0.5. Recommendation: yes.
4. U1 rule details (before the cell 9 result is read): which arm decides
   (recommendation: F0, with A3 reported); a CI wholly below 0.5 counts as
   not met (recommendation: yes).

## Next step
You run cells 9 and 10, then label the CSV. I wait for Part 2 approval and
the audit score before writing any verifier code.

## Colab (Step 7 notebook, T4; any `SESSION_NUMBER`)
1. Cell 0: `PINNED_COMMIT = "bb7adc8"`. Run cells 0–3.
2. Cell 9: input ablation (≈ 15 min [ASSUMPTION]); reads `step7_2966775/ckpt`.
   Paste the table.
3. Cell 10: draws the audit sample (seconds) to
   `t1c_attack_audit/attack_audit_train_s20261205.csv`.
4. Label all 100 rows by `docs/baseline/attack_audit_rubric.md`. Do not open
   the `.meta.json` first. Then, locally:
   `python scripts/attack_audit.py score --labels <labelled.csv>` and paste
   the output.
