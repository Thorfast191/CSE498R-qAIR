# HANDOFF

Builder: Claude Code · Reviewer: Claude on claude.ai (reads GitHub) · Runs
and decisions: the user. Updated at the end of every session (CLAUDE.md).

**Last updated:** 2026-12-05 · Tier 1 started (T1c first) ·
**PINNED_COMMIT = `055c77f`** · **incident E15 open** (train/test cache missing)

## Done this session (all 2026-12-05)
| Item | Commit |
|---|---|
| Input ablation + entropy diagnostic (cell 9); U1 proposed; T1c audit tooling (cell 10); T1c proposal | `b819ddc` `911ded7` `bb7adc8` `4d29bc0` |
| Signed attack signal CI; PD-16 / PD-17 recorded | `66c554a` `23f7c8f` |
| E14: eval-only torch override (Colab 2.14.1), training blocked | `75c21cd` |
| **E15:** validation-only cache check for cell 9; cell 10 blocked on train; recovery cell 11 (gated) and backup cell 12; `cache_recovery.py` | `055c77f` |
| E15 incident record, recovery plan, backup rule (CLAUDE.md) | `62bbf01` |

Tests: 414 passed, 2 skipped. No model or forward-pass change.

## Incident E15 (issues.md)
`arc_easy_train.pt` and `arc_easy_test.pt` are missing on Drive (headers
remain, validation intact, not in trash). Tier 0 results are unaffected.
Root cause unknown; no repo code deletes cache files. Please check Drive's
Activity panel for `cache/arc_easy/`.

## Rules in force
- **E14:** torch pin 2.11.0+cu130; eval and sampling only on Colab's 2.14.1
  (`EVAL_ONLY_TORCH_OVERRIDE`), recorded. Training is blocked unless you
  approve; any Tier 1 training on a new torch is compared against a Tier 0′
  control in the same environment, never against the 2.11.0 Tier 0 numbers.
- **Backup (E15):** after any canonical cache build or restore, copy to a
  second location and record the sha256s (cell 12).

## Decisions needed
1. **Run the E15 recovery (cell 11)?** About 1–1.5 h on a T4 [DERIVED]; about
   10 min if the validation control fails first. **Expected result under
   torch 2.14.1: not EXACT**, because the cache file stores the torch version
   it was built with. It would then stop, and you decide between (a) the
   rebuild becomes a new canonical cache, with a Tier 0′ control, or (b) a
   rebuild under torch 2.11.0+cu130 in a separate environment on Colab.
   Recommendation: approve. The validation control alone settles which case
   applies, for about 10 min.

## Next step
Cell 9, cell 12 (backup of what survives), and your decision on cell 11.
Cell 10 and the audit wait for train.

## Colab (Step 7 notebook, T4; any `SESSION_NUMBER`)
1. Cell 0: `PINNED_COMMIT = "055c77f"`, `EVAL_ONLY_TORCH_OVERRIDE = True`; run cells 0–3.
2. Cell 9: input ablation (validation only; ≈ 15 min [ASSUMPTION]). If it stops
   with "do not reproduce", paste it. Otherwise paste the table.
3. Cell 12: back up the surviving cache files. Paste the output.
4. Cell 10: do not run (it stops until train is restored).
5. Cell 11: only after you approve, set `CACHE_RECOVERY_APPROVED = True`.
