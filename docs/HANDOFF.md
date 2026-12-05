# HANDOFF

Builder: Claude Code · Reviewer: Claude on claude.ai (reads GitHub) · Runs
and decisions: the user. Updated at the end of every session (CLAUDE.md).

**Last updated:** 2026-12-06 · Tier 1 started (T1c first) ·
**PINNED_COMMIT = `907d670`** · E15 closed (train/test restored under PD-18)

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
| E15 closed; compare/restore log made consistent (`[DECISION]`); `scan-log` for build fallbacks, run by cell 10; OOM warnings documented | `907d670` |

Tests: 442 passed, 2 skipped. No model or forward-pass change.

## Incident E15 (issues.md): closed
Train and test restored as content-equivalent under PD-18 (text hashes =
manifest), all three splits verified, backed up. The cache is now described
by `cache_manifest_e15_restored.json` (reference: the 44fc12a manifest).
The CUDA OOM warnings: the hashes rule out generation fallbacks and skips;
cell 10 checks the log for any fallback marker and stops if one is found.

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
Cell 10 (train audit sample), labelling, `score`. Then PD-16 if η̂ ≥ 0.05.

## Colab (Step 7 notebook, T4; any `SESSION_NUMBER`)
1. Cell 0: `PINNED_COMMIT = "907d670"`, `EVAL_ONLY_TORCH_OVERRIDE = True`; run cells 0–3.
2. **Cell 10** (seconds): scans the restore log (prints the memory warnings,
   then "No fallback path ran"; any `[FALLBACK]` line stops it: paste that),
   checks train on content (`[CACHE OK] train`), draws the sample
   `t1c_attack_audit/attack_audit_train_s20261205.csv`.
3. Download the CSV. Label all 100 rows by `docs/baseline/attack_audit_rubric.md`.
   Do not open the `.meta.json` until you have finished.
4. Score it: `python scripts/attack_audit.py score --labels <labelled.csv>`;
   paste the output (η̂ with CI, SUPPORTS rate, signed signal, per-class counts).
5. Cell 9 (input ablation), if not yet run: paste the table.
