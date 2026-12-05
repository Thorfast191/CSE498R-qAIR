# HANDOFF

Builder: Claude Code · Reviewer: Claude on claude.ai (reads GitHub) · Runs
and decisions: the user. Updated at the end of every session (CLAUDE.md).

**Last updated:** 2026-12-06 · Tier 1 started (T1c first) ·
**PINNED_COMMIT = `b1c1349`** · **incident E15 open** (train/test cache missing)

## Done this session (all 2026-12-05)
| Item | Commit |
|---|---|
| Input ablation + entropy diagnostic (cell 9); U1 proposed; T1c audit tooling (cell 10); T1c proposal | `b819ddc` `911ded7` `bb7adc8` `4d29bc0` |
| Signed attack signal CI; PD-16 / PD-17 recorded | `66c554a` `23f7c8f` |
| E14: eval-only torch override (Colab 2.14.1), training blocked | `75c21cd` |
| **E15:** validation-only cache check for cell 9; cell 10 blocked on train; recovery cell 11 (gated) and backup cell 12; `cache_recovery.py` | `055c77f` |
| E15 incident record, recovery plan, backup rule (CLAUDE.md) | `62bbf01` |
| **E15 update:** stale locks moved aside (`locks`); cell 11 = validation probe only, decided on content; option (c) `CONTENT_EQUIVALENT` restore with a new manifest | `89975f8` |
| Probe result (`CONTENT_EQUIVALENT`, bit-identical) recorded; **PD-18** acceptance rule committed before the rebuild | `d0c7c7e` |
| **PD-18 restore:** cell 11b (train/test rebuild, text-hash acceptance, new manifest, content check, backup); cell 10 re-enabled | `b1c1349` |

Tests: 436 passed, 2 skipped. No model or forward-pass change.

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
None now. Later: training on the restored cache (Tier 0′, E14) is refused by
`step7_runs.py train` until you decide how it is checked.

## Next step
Cell 11b (restore), then cell 10 (train audit sample) and the labelling.

## Colab (Step 7 notebook, T4; any `SESSION_NUMBER`)
1. Cell 0: `PINNED_COMMIT = "b1c1349"`, `EVAL_ONLY_TORCH_OVERRIDE = True`; run cells 0–3.
2. **Cell 11b** (≈ 45–60 min [DERIVED]): rebuild train and test, restore
   under PD-18, check, back up. It stops with "refusing to restore …
   nothing copied" if a text hash differs: paste that. Otherwise paste the
   compare, `[RESTORED]`, `[CACHE OK]` and `[BACKUP]` lines. Do not rerun
   cell 11; 11b reads its `compare_validation.json`.
3. **Cell 10**: draws the 100-row train audit sample. Label it by the rubric,
   then `python scripts/attack_audit.py score --labels <csv>`; send the score.
4. Cell 9 (input ablation), if not yet run: paste the table.
