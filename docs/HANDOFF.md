# HANDOFF

Builder: Claude Code · Reviewer: Claude on claude.ai (reads GitHub) · Runs
and decisions: the user. Updated at the end of every session (CLAUDE.md).

**Last updated:** 2026-12-05 · Tier 1 started (T1c first) ·
**PINNED_COMMIT = `89975f8`** · **incident E15 open** (train/test cache missing)

## Done this session (all 2026-12-05)
| Item | Commit |
|---|---|
| Input ablation + entropy diagnostic (cell 9); U1 proposed; T1c audit tooling (cell 10); T1c proposal | `b819ddc` `911ded7` `bb7adc8` `4d29bc0` |
| Signed attack signal CI; PD-16 / PD-17 recorded | `66c554a` `23f7c8f` |
| E14: eval-only torch override (Colab 2.14.1), training blocked | `75c21cd` |
| **E15:** validation-only cache check for cell 9; cell 10 blocked on train; recovery cell 11 (gated) and backup cell 12; `cache_recovery.py` | `055c77f` |
| E15 incident record, recovery plan, backup rule (CLAUDE.md) | `62bbf01` |
| **E15 update:** stale locks moved aside (`locks`); cell 11 = validation probe only, decided on content; option (c) `CONTENT_EQUIVALENT` restore with a new manifest | `89975f8` |

Tests: 427 passed, 2 skipped. No model or forward-pass change.

## Incident E15 (issues.md)
`arc_easy_train.pt` and `arc_easy_test.pt` are missing on Drive (headers
remain, validation intact, not in trash). Tier 0 results are unaffected.
Root cause unknown; no repo code deletes cache files. Drive recovery
restored three stale Oct-28 `.lock` files (not the `.pt` files); they never
affect a reader, and cells 9 and 11 move them to `_stale_locks/` (never
deleted; a live lock stops).

## Rules in force
- **E14:** torch pin 2.11.0+cu130; eval and sampling only on Colab's 2.14.1
  (`EVAL_ONLY_TORCH_OVERRIDE`), recorded. Training is blocked unless you
  approve; any Tier 1 training on a new torch is compared against a Tier 0′
  control in the same environment, never against the 2.11.0 Tier 0 numbers.
- **Backup (E15):** after any canonical cache build or restore, copy to a
  second location and record the sha256s (cell 12).

## Decisions needed
1. **After the validation probe (cell 11):** if `CONTENT_EQUIVALENT`,
   whether to rebuild train and test (≈ 1 h T4 [DERIVED]) and restore them
   under option (c). Note: for train/test only the text hash can be checked
   against the manifest (their canonical files are gone), so `restore`
   refuses them as `SAME_TEXT` until you decide that a content-equivalent
   validation probe plus matching train/test text hashes is enough.
   Recommendation: accept that, if the probe shows 570/570 texts, tensors
   ≤ 1e-5 and identical margin correctness.

## Next step
Cell 9, cell 12 (backup of what survives), cell 11 (validation probe). Cell
10 and the audit wait for train.

## Colab (Step 7 notebook, T4; any `SESSION_NUMBER`)
1. Cell 0: `PINNED_COMMIT = "89975f8"`, `EVAL_ONLY_TORCH_OVERRIDE = True`; run cells 0–3.
2. Cell 9: moves the stale locks aside (prints `[LOCK STALE] … -> moved to`),
   then the input ablation (validation only; ≈ 15 min [ASSUMPTION]). If it
   stops with "do not reproduce" or "live build lock", paste it. Otherwise
   paste the table.
3. Cell 12: back up the surviving cache files. Paste the output.
4. Cell 11: validation probe (≈ 6–10 min). It stops after the comparison
   whatever the verdict. Paste the output: verdict, (1) texts n/570,
   (2) max abs diffs, (3) margin correctness.
5. Cell 10: do not run (it stops until train is restored).
