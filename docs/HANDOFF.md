# HANDOFF

Builder: Claude Code · Reviewer: Claude on claude.ai (reads GitHub) · Runs
and decisions: the user. Updated at the end of every session (CLAUDE.md).

**Last updated:** 2026-12-05 · Tier 1 started (T1c first) ·
**PINNED_COMMIT = `75c21cd`** · waiting for cell 9's table and your audit score

## Done this session
| Item | Commit |
|---|---|
| Input ablation on validation + entropy error-prediction diagnostic (cell 9) | `b819ddc` |
| U1 proposed item | `911ded7` |
| T1c step 1: audit sampler / scorer / rubric (cell 10) | `bb7adc8` |
| T1c steps 2–3 proposal | `4d29bc0` |
| `score`: signed attack signal with a 95% CI (decision 1c) | `66c554a` |
| PD-16 (T1c steps 2–3, conditions), PD-17 (U1 rule), before cell 9 is read | `23f7c8f` |
| **E14:** Colab torch 2.14.1+cu130 vs pin 2.11.0+cu130. Explicit eval-only override; `[ENV CHANGE]` recorded; cell 9 stops on MISMATCH; training and baseline cells refuse | `75c21cd` |

Tests: 399 passed, 2 skipped. No model or forward-pass change.

## Environment rule (E14)
- The torch pin stays **2.11.0+cu130** (Tier 0). Cells 9 and 10 may run on
  Colab's 2.14.1 with `EVAL_ONLY_TORCH_OVERRIDE = True`. The change is
  printed and recorded (`env_change.json`, the report's `environment`
  block, the audit `.meta.json`).
- **Training stays blocked** on a torch mismatch unless you approve. Any
  Tier 1 training on a new torch is compared against a **Tier 0′ control run
  in the same environment**, never against the 2.11.0 Tier 0 numbers.

## Decisions needed
None now.

## Next step
Your cell 9 table and audit score. Then PD-16 if η̂ ≥ 0.05 (verifier code;
its Colab build is evaluation and generation only, so it would also run
under the override, recorded).

## Colab (Step 7 notebook, T4; any `SESSION_NUMBER`)
1. Cell 0: `PINNED_COMMIT = "75c21cd"`, `EVAL_ONLY_TORCH_OVERRIDE = True`.
   Run cells 0–3; cell 3 should print `[ENV CHANGE] torch 2.14.1+cu130 …`.
2. Cell 9: input ablation (≈ 15 min [ASSUMPTION]). If it stops with "do not
   reproduce", paste it and do not use the numbers. Otherwise paste the
   table.
3. Cell 10: audit sample → `t1c_attack_audit/attack_audit_train_s20261205.csv`.
4. Label the 100 rows by the rubric (do not open the `.meta.json`), then
   locally: `python scripts/attack_audit.py score --labels <labelled.csv>`.
