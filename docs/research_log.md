# qAIR CSE498R — research log

One entry per fix or run: date, item, commit, environment, what was run and
what came out. Commit hashes are filled in by the follow-up entry when the
fix commit cannot name itself.

---

## 2026-10-18 — E3: seeded, reproducible hypothesis generation

- **Commit:** `b5c0ae8` (branch `baseline`, on top of `d0a074a`).
- **Change:** per-batch seeded sampling (`batch_seed(gen_seed, raw_idx)`,
  sha256), autosave only at batch boundaries, `CACHE_VERSION` 46 with a
  provenance header, resume guard, `config.GEN_SEED = 0`,
  `scripts/build_cache.py --gen-seed`. Files: `models/generator.py`,
  `training/dataset.py`, `config.py`, `scripts/build_cache.py`,
  `tests/test_cache_determinism.py` (new).
- **Environment:** scratch venv outside the repo; Python 3.12.12, torch
  2.14.1 (CPU), transformers 4.52.4, datasets 3.6.0, huggingface_hub 0.33.4,
  pytest 9.1.1; Apple M4. The local HF token had expired; the real-model test
  ran with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` (public model, cached weights).
- **Commands and results:**
  - `python -m pytest tests/test_cache_determinism.py -q` → 8 passed,
    1 skipped (slow) in 2.75 s.
  - Mutation check on scratch copies: old mid-batch autosave → 1 failed
    (resume test); unseeded batches → 2 failed (same-seed, resume).
  - `QAIR_SLOW=1 python -m pytest tests/test_cache_determinism.py::test_real_qwen_same_seed_same_hash -s`
    → 1 passed in 70 s; both 5-question ARC-Easy CPU builds:
    `hypotheses_sha256 = 5b4f840469306962c4f5d6379befd5827b7c91f70fb35dbe988f9d41cd23f51d`;
    Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`;
    `prompt_sha256 = 787016449994f6391a2356b0e13e490851ddd1f90bf6f186b59c5506b661191f`.
- **Not done:** no ARC-Easy cache built (smoke caches lived in pytest temp
  dirs); no training.
- **New issue logged:** A9 (any cache-load error moves the cache aside and
  rebuilds it), found when a `TorchVersion` header value failed
  `torch.load(weights_only=True)` in the first test run.

---

## 2026-10-18 — E7: reading a cache never builds one

- **Commit:** `6aa20a5`.
- **Change:** `QAIRDataset(..., allow_build=False)`; a read that the stored
  cache cannot satisfy raises with path, state, request and the build command,
  before any lock or model is touched. `scripts/build_cache.py` passes
  `allow_build=True`. Files: `training/dataset.py`, `scripts/build_cache.py`,
  `tests/test_cache_determinism.py` (helper builds with `allow_build=True`),
  `tests/test_cache_build_guard.py` (new).
- **Environment:** same scratch venv as E3.
- **Results:** `python -m pytest tests -q` → 13 passed, 1 skipped in 3.83 s.
  Mutation (`allow_build` default True) → 3 failed (the three refusal tests),
  2 passed.
- **Not done:** no ARC-Easy cache, no training.

---

## 2026-10-18 — A9: a cache that fails to load is never touched

- **Commit:** `0313a15`.
- **Change:** `safe_load_cache` (`weights_only=True`, `TorchVersion`
  allow-listed via `torch.serialization.safe_globals`); load failures raise
  `CacheLoadError` with path, exception and the JSON sidecar header; `_save`
  writes `<cache>.header.json`. Files: `training/dataset.py`,
  `tests/test_cache_load_errors.py` (new).
- **Results:** `python -m pytest tests -q` → 18 passed, 1 skipped in 3.2 s.
  Mutations: rename handler restored → 3 failed; `weights_only=False` → the
  unsafe-pickle test failed (its marker file was created).
- **Scope note:** the checkpoint `torch.load` calls (checkpoint.py, runner.py,
  ablations.py, input_ablation.py, sample_inference.py) were added to A3's
  scope in issues.md.
- **Not done:** no ARC-Easy cache, no training.

---

## 2026-10-18 — A6: cache edge cases

- **Commit:** `0a4f464`.
- **Change:** complete caches are final; a missing split raises; batch
  scoring failures retried per question, with per-sample `score_failed`
  reported by `report_quality`; cache version kept at 46 with a loader
  default. Files: `training/dataset.py`, `tests/test_cache_edge_cases.py` (new).
- **Results:** `python -m pytest tests -q` → 23 passed, 1 skipped in 4.2 s.
  Mutations: old early return → 2 failed; split substitution → 1 failed;
  batch zeros → 1 failed.
- **Not done:** no ARC-Easy cache, no training.


---

## 2026-10-19 — A3 + A8: provenance-checked checkpoints

- **Commit:** `f605c55`.
- **Change:** run key `f"{arm}_{arc_config}_s{seed}"`; checkpoint format 2
  with `provenance` (config, seed, data hashes, code fingerprint; commit,
  torch version, device informational); resume and best-checkpoint loads
  raise `CheckpointMismatchError` on any mismatch, on a format-1 file and on
  a stale best; every checkpoint/history/results load uses
  `load_checkpoint_file` (`weights_only=True`). Files: `training/checkpoint.py`,
  `training/train.py`, `training/runner.py`, `training/ablations.py`,
  `evaluation/input_ablation.py`, `evaluation/sample_inference.py`,
  `evaluation/stats.py`, `visualization/generate_report.py`,
  `tests/test_checkpoint_provenance.py` (new). `notebooks/qAIR_v46.ipynb`
  untouched; its Trainer cells no longer run (approved).
- **Environment:** `qenv` scratch venv outside the repo; Python 3.12.12,
  torch 2.14.1 (CPU), pennylane 0.42.3 and pennylane-lightning 0.42.0
  installed for this item (requirements.txt pins), pytest 9.1.1; Apple M4.
- **Results:** `python -m pytest tests/test_checkpoint_provenance.py -q` →
  28 passed in 6.99 s; `python -m pytest tests -q` → 51 passed, 1 skipped in
  7.71 s. Smoke runs (fake 29-question cache, 16 train / 8 val, 1 epoch, CPU,
  `deterministic=False`): seed 42 epoch-1 train loss 1.8829, seed 43 2.6331,
  two checkpoint files. Mutations (seed-free key → 3 failed; no-op check → 14;
  `weights_only=False` → 1; commit compared → 2; no stale-best check → 1;
  `requirements.txt` not fingerprinted → 2).
- **Not done:** no ARC-Easy cache, no real training.

---

## 2026-10-19 — A4 + A10: resume keeps history and early-stopping state

- **Commit:** `4083ecf`.
- **Change:** checkpoints store `history`, `epochs_no_improve`,
  `stopped_early`; `load_or_resume` returns the full state from the
  checkpoint (no `_history.pt` read, no catch-all warning); `Trainer.train`
  continues history and count; `Trainer.train_from` skips finished runs
  (all epochs, or stopped early) in `runner.py` and the grid;
  `run_training(patience=…)`. Files: `training/train.py`,
  `training/checkpoint.py`, `training/runner.py`, `training/ablations.py`,
  `tests/test_resume_state.py` (new), `tests/test_checkpoint_provenance.py`
  (new signatures), CLAUDE.md (commit-before-training note).
- **Environment:** `qenv` scratch venv as for A3.
- **Results:** `python -m pytest tests/test_resume_state.py -q` → 5 passed
  in 18.24 s; `python -m pytest tests -q` → 56 passed, 1 skipped in 23.74 s.
  Mutations: history dropped → 2 failed; count reset → 1; `stopped_early`
  ignored → 2; never saved → 3; missing state accepted → 1.
- **New issue logged:** A11. Probe (scratch test outside the repo; fake cache,
  16/8, seed 42, CPU, `deterministic=False`, scripted validation): 4-epoch
  losses uninterrupted `[1.8829, 1.3686, 1.0157, 0.8861]`, interrupted after
  epoch 2 and resumed `[1.8829, 1.3686, 0.9016, 0.8123]`.
- **Note:** **Always commit before starting a training run; the code fingerprint ignores untracked .py files.**
- **Not done:** no ARC-Easy cache, no real training.

---

## 2026-10-19 — Untracked three files committed by mistake

- **What happened:** `git add docs` in the A4 docs commit `2dedcd8` (pushed)
  also added three untracked local files:
  `docs/baseline/qAIR_baseline_issues.docx` (28,458 bytes),
  `docs/prompts/PROMPTS_steps_3_to_11.md` (12,199 bytes),
  `docs/prompts/PROMPT_issue_dossier.md` (10,991 bytes).
- **Check:** pattern scan for tokens, API keys, passwords and private keys
  (`.md` files and the docx's XML): no secrets; the only hits were "tokens"
  in the NLP sense. `notebooks/qAIR_v46.ipynb` was not among them.
- **Action (approved option a, no force-push):** `7abc115` untracks them
  (still on disk) and adds them to `.gitignore`. They remain in the history
  of `2dedcd8`. Docs commits now stage files by name only.

---

## 2026-10-19 — A5: input_ablation rebuilds the trained architecture or refuses

- **Commit:** `b00595a` (docs first went in as `9c5f550` naming `7abc115` by mistake; corrected in the next commit).
- **Change:** config from checkpoint provenance (explicit `--config` must
  agree); format-1 checkpoints need `--config` or `_config.pt`; no default
  config and no per-key defaults; validation data must match the run's size
  and hash; grid provenance gains `model_dim`. Files:
  `evaluation/input_ablation.py`, `training/ablations.py`,
  `tests/test_input_ablation_config.py` (new).
- **Environment:** `qenv` scratch venv as for A3.
- **Results:** `python -m pytest tests/test_input_ablation_config.py -q` →
  10 passed in 11.12 s; `python -m pytest tests -q` → 66 passed, 1 skipped in
  31.64 s. Intact vs logged validation accuracy (fake cache, 8 val, 2 epochs,
  seed 42, CPU): qair 0.875/0.875, A1_baseline 0.75/0.75,
  A3c_classical_control_persistent 0.625/0.625. Mutations: default fallback
  → 1 failed; no contradiction check → 1; no data check → 1; altered stored
  config → 3.
- **Not done:** no ARC-Easy cache, no real training.

---

## 2026-10-19 — E10 + A11: deterministic training; resume restores every RNG stream

- **Commit:** `bbea237`.
- **Change:** `config.DETERMINISTIC = True` / `DETERMINISTIC_WARN_ONLY =
  False`; `set_seed(…, deterministic, warn_only)` sets
  `CUBLAS_WORKSPACE_CONFIG` if unset and the torch determinism flags both
  ways; `--deterministic-warn-only` in `main.py`; both flags in the
  provenance training config. Checkpoints store `rng` (python, numpy, torch,
  CUDA, train-loader generator), restored on resume and required. The grid
  re-seeds the shared loader generator per arm. Files: `config.py`,
  `main.py`, `training/seed.py`, `training/checkpoint.py`,
  `training/train.py`, `training/runner.py`, `training/ablations.py`,
  `tests/test_determinism_resume.py` (new).
- **Environment:** `qenv` scratch venv as for A3 (CPU only).
- **Results:** `python -m pytest tests/test_determinism_resume.py -q` →
  8 passed in 21.04 s; `python -m pytest tests -q` → 74 passed, 1 skipped in
  49.63 s. The A11 probe (4 epochs, interrupted at the third validation)
  now matches the uninterrupted run in every history value and in the
  final weights. Seven mutations each fail ≥ 1 test.
- **Pending (Step 6 notebook, T4):** two same-seed 1-epoch runs + per-example
  prediction diff; print any op that raises under strict mode; check
  `lightning.gpu` for its own nondeterminism.
- **Not done:** no ARC-Easy cache, no real training.

---

## 2026-10-19 — E11: environment checked at startup and recorded

- **Commit:** `4c4a766`.
- **Change:** `training/environment.py` (pin check for runtime packages,
  environment record, package list, `describe`); provenance `environment`
  (compared) / `environment_info` and `pin_check` (recorded);
  `--ignore-pin-mismatch`; `{run}_env.txt`; environment line printed and
  stored with every result; `requirements.txt` comment (torch pin deferred
  to Step 6). Files: `training/environment.py` (new),
  `training/checkpoint.py`, `training/runner.py`, `training/ablations.py`,
  `main.py`, `requirements.txt`, `tests/test_environment.py` (new),
  `tests/test_checkpoint_provenance.py`.
- **Environment:** `qenv` scratch venv (torch 2.14.1 CPU, cuda None,
  pennylane 0.42.3, pennylane-lightning 0.42.0; transformers 4.52.4,
  accelerate 1.7.0, datasets 3.6.0, huggingface_hub 0.33.4 match their
  pins).
- **Results:** `python -m pytest tests/test_environment.py -q` → 7 passed;
  `python -m pytest tests -q` → 85 passed, 1 skipped in 52.03 s. Five
  mutations each fail ≥ 1 test (the grid-summary one only after the test
  was tightened to read the summary section).
- **Pending (Step 6):** T4 torch/CUDA/pip freeze, `pip check`, uninstall
  diffusers/gradio/jax, then pin torch.
- **Not done:** no ARC-Easy cache, no real training.

---

## 2026-10-19 — A1 + A2: parameters that never receive gradient

- **Commit:** `4309bde`.
- **Diagnosis first (scratch probes outside the repo):** dead parameters per
  arm (one forward/backward on a fake batch); `selector.energy_net.6.bias`
  gradient 7e-9..9e-8 vs weights 0.31..1.44, +5 shift changes scores
  ≤ 4.3e-6: cancelled by `_masked_standardize` in every arm.
- **Change:** removed `hypothesis_temp` and the `confidence` head; built
  `phase_head`, `llm_prior_weight`, validator-only weights and
  `fusion.energy_alpha` only when used; `no_gradient_parameters()` allowance;
  `parameter_counts()` in provenance and printed results; checkpoint format 3
  with `load_model_state`. Files: `models/collapse.py`, `models/interference.py`,
  `models/energy_fusion.py`, `models/persistent_reasoner.py`,
  `models/full_model.py`, `training/checkpoint.py`, `training/train.py`,
  `training/runner.py`, `training/ablations.py`, `training/environment.py`,
  `evaluation/input_ablation.py`, `evaluation/sample_inference.py`,
  `tests/test_gradient_coverage.py` (new), `tests/test_forward_unchanged.py`
  (new), `tests/test_checkpoint_provenance.py`, `tests/test_input_ablation_config.py`.
- **Environment:** `qenv` scratch venv as for A3.
- **Results:** `python -m pytest tests/test_gradient_coverage.py
  tests/test_forward_unchanged.py -q` → 74 passed; `python -m pytest tests -q`
  → 159 passed, 1 skipped in 82.63 s. Bit-identical scores vs `35243a1` for
  14 arms and `qair_v46_best.pt`. Init change for seed 0 only in `phase_head`
  of A0, A1, A2, PS. Six mutations each fail ≥ 1 test.
- **Not done:** no ARC-Easy cache, no real training.

## 2026-10-19 — A0: circuit input-dependence regression test

- **Commit:** `8bfc7bb`. Test only, no code change.
- **Test:** `tests/test_circuit_input_dependence.py` (new). Real
  `QuantumEvolutionLayer`, `lightning.qubit`, `N_QUBITS = 6`, 64 random inputs
  in (−π, π), weight seeds 0/1/2; threshold std > 1e-3 per observable (DoD §2.1).
- **Environment:** `qenv` scratch venv as for A3.
- **Results:** minimum per-observable std 5.701e-02 / 5.374e-02 / 3.923e-02;
  layer phase std over 64 hypotheses 1.347e-02. With `rotation="X"` forced
  (v40 bug) both are < 1e-12. Source mutations (`rotation="X"`, `inputs * 0`,
  `self.quantum(z * 0)`) fail 4 / 4 / 1 tests. `python -m pytest tests -q` →
  167 passed, 1 skipped in 85.96 s.
- **Not done:** `lightning.gpu` is checked in the Step 6 T4 notebook.

## 2026-10-19 — DoD §2.5, §2.6: label-leakage and option-shuffle tests

- **Commit:** `0997a99`. Tests only, no code change.
- **Tests:** `tests/test_no_label_leakage.py`, `tests/test_option_shuffle_alignment.py`
  (new). Details and mutations in issues.md §10.
- **Environment:** `qenv` scratch venv as for A3.
- **Results:** 32 passed for the two files; `python -m pytest tests -q` →
  199 passed, 1 skipped in 122.09 s. 7 of 8 mutations fail ≥ 1 test; the
  surviving one (`polarity` not permuted) is equivalent.
- **Finding:** A12, latent misalignment in `collate_fn` when K is not a
  multiple of N; unreachable from caches built by this code. Proposed, not
  fixed.

## 2026-10-19 — Phase 1 close-out

- **State:** Phase 1 closed on CPU. Fixed: E3, E7, A9, A6, A3 + A8, A4 + A10,
  A5, E10 + A11, E11 (except the torch pin), A1 + A2. Regression tests: A0,
  gradient coverage, forward unchanged, DoD §2.5, §2.6. Table with commits in
  issues.md §1 "Phase 1 close-out".
- **Suite:** 199 passed, 1 skipped in 122.09 s (`qenv`, torch 2.14.1 CPU).
- **Not done:** no T4 run, no ARC-Easy cache, no real training. A7 moves to
  Tier 2 under provisional decision PD-2. A12 open (proposed).
- **Next:** proposal for DoD §2.3, §2.7 and §2.2 logging (before any baseline
  run), then the Step 6 T4 notebook and Phase 2.

## 2026-10-19 — DoD §2.3: collapse correctness test

- **Commit:** `f355965`. Test only, no code change.
- **Test:** `tests/test_collapse_correctness.py` (new); hand-computed tiny
  example, details in issues.md §10.
- **Environment:** `qenv` scratch venv as for A3.
- **Results:** 22 passed; `python -m pytest tests -q` → 221 passed, 1 skipped
  in 122.99 s. 7 mutations fail ≥ 1 test; 3 single-mask removals are
  equivalent (redundant masking).

## 2026-10-27 — DoD §2.2, §2.7: per-epoch gradient norms and parameter drift

- **Commit:** `402808e`. Files: `training/diagnostics.py` (new),
  `training/train.py`, `training/ablations.py`,
  `tests/test_training_diagnostics.py` (new), `tests/test_determinism_resume.py`.
- **Environment:** the scratch venv had been partly deleted by the temp
  cleaner (`pyvenv.cfg` gone); rebuilt in this session's scratchpad with
  Python 3.12, torch 2.14.1 CPU, `requirements.txt` pins (PennyLane 0.42.3,
  lightning 0.42.0, transformers 4.52.4); `pip check` clean.
- **Results:** 8 new tests pass; 10 mutations each fail ≥ 1 test;
  `python -m pytest tests -q` → 229 passed, 1 skipped in 141.59 s.
- **Not done:** no T4 run; AMP skip counting is exercised only by the unit
  test (the scaler is disabled on CPU).

## 2026-10-27 — A12: refuse to shuffle a non-mode-major sample

- **Commit:** `59f4974`. Files: `training/dataset.py`,
  `tests/test_option_shuffle_alignment.py`.
- **Results:** shuffle test file 8 passed; pre-fix code fails 2 of the new
  tests; `python -m pytest tests -q` → 234 passed, 1 skipped in 137.14 s.
- **Effect on runs:** none for caches built by this code (always mode-major);
  valid batches draw the same permutations as before.

## 2026-10-27 — E6: run manifest

- **Commit:** `eb855a2`. Files: `training/manifest.py` (new),
  `training/runner.py`, `training/ablations.py`, `training/dataset.py`
  (keeps `cache_path`), `tests/test_manifest.py` (new).
- **Environment:** `qenv` rebuilt 2026-10-27 (torch 2.14.1 CPU, pins).
- **Results:** 5 new tests; 6 mutations each fail ≥ 1 test;
  `python -m pytest tests -q` → 239 passed, 1 skipped in 143.10 s.
- **Process:** an unpushed first commit had 3 failures hidden by
  `pytest | tail`; fixed and amended before pushing.

## 2026-10-27 — E5: per-run result files, refused mixing

- **Commit:** `fa24deb`. Files: `training/results.py` (new),
  `training/ablations.py`, `main.py` (`--allow-mixed`), `evaluation/stats.py`,
  `tests/test_results_files.py` (new).
- **Results:** 8 new tests; 8 mutations each fail ≥ 1 test;
  `python -m pytest tests -q` → 247 passed, 1 skipped in 142.45 s.
- **Format change:** `ablation_results.pt` is now format 2 (dict with
  `results`); the v46 file still reads as format 1.

## 2026-10-27 — E8: timed smoke run script

- **Commit:** `6f99a49`. Files: `scripts/smoke_timing.py` (new),
  `tests/test_smoke_timing.py` (new).
- **Results:** 4 tests; 5 of 6 mutations fail ≥ 1 test (1 equivalent);
  `python -m pytest tests -q` → 251 passed, 1 skipped in 143.26 s.
- **Not done:** no real timing yet. The script has only run with fakes on
  CPU; the T4 run is in the Step 6 notebook.

## 2026-10-27 — E9: stale names; ARC-Easy and 20 epochs as defaults

- **Commit:** `6802e75`. Files: `config.py`, `main.py` (`--epochs`),
  `training/runner.py`, `training/ablations.py`, `models/full_model.py`,
  `evaluation/stats.py`, `evaluation/input_ablation.py`,
  `scripts/build_cache.py`, `README.md`, `CLAUDE.md`, `tests/test_defaults.py`.
- **Results:** 5 tests; 5 mutations each fail ≥ 1 test;
  `python -m pytest tests -q` → 256 passed, 1 skipped in 144.45 s.
- **Capstone configuration:** `python main.py --arc-config ARC-Challenge
  --epochs 8` (the capstone also capped data at 80 / 20 in its notebook).

## 2026-10-27 — Phase 2 close-out

- **State:** E6, E5, E8 (script) and E9 fixed and tested on CPU; table of
  commits in issues.md §1 "Phase 2 close-out". 256 passed, 1 skipped.
- **Not done:** every T4 item (smoke timing, determinism pair,
  `lightning.gpu` check, torch pin, ARC-Easy cache build) is for the Step 6
  notebook. No real training has run.

## 2026-10-28 — Working arrangement; capstone data caps on the CLI

- **Commit `ff290dc`:** CLAUDE.md gains the builder / reviewer / user
  arrangement and the standing approval policy; new `docs/HANDOFF.md`.
- **`main.py --train-samples N --val-samples N`** (both modes, default all),
  so the capstone configuration is one command:
  `python main.py --arc-config ARC-Challenge --epochs 8 --train-samples 80
  --val-samples 20`. `tests/test_defaults.py` covers both flags in both
  modes; 3 mutations (one per pass-through dropped) each fail 1 test.
  `python -m pytest tests -q` → 256 passed, 1 skipped in 151.24 s.

## 2026-10-28 — Step 6 notebook prepared (not run)

- **Files:** `notebooks/cse498r_baseline.ipynb` (new), `scripts/t4_checks.py`
  (new, E10), `scripts/cache_manifest.py` (new, E6),
  `training/manifest.py` (`build_cache_manifest`), `tests/test_t4_checks.py`
  (new, 10 tests), `tests/test_manifest.py` (+2 tests).
- **Decisions applied (user, 2026-10-28):** cell list approved; torch pin
  committed after cells 0–3 report Colab's version; the cache-quality gate
  runs on train and validation only (test built, never gated); strict
  determinism raising stops the notebook, no automatic retry; a
  non-reproducible `lightning.gpu`, or one beyond float rounding of
  `lightning.qubit`, is reported and decided then.
- **Found while writing it:** `QAIRDataset` prints the `[CACHE QUALITY]`
  block every time a split is loaded (`training/dataset.py:228,244,565`),
  including the test split, so `build_cache.py --splits test` and every
  `run_training` with a test cache show zero-shot test numbers. The notebook
  hides the test block from the cell output (kept in `build_test.log`) and
  `cache_manifest.py` suppresses it. Whether to stop printing it for the
  test split in the code is an open decision (HANDOFF.md).
- **Nothing ran on a GPU.** Notebook code cells were parsed and the output
  helper exercised locally; the scripts are tested on CPU with fakes.
- **Tests:** `python -m pytest tests -q` → 268 passed, 1 skipped in 161.41 s (exit 0).

## 2026-10-28 — Torch pin, review changes, Colab conflicts

- **Colab (user, cell 2):** torch 2.11.0+cu130, CUDA 13.0, Tesla T4;
  transformers 5.20.2, huggingface_hub 1.33.0, accelerate 1.15.0, datasets
  4.8.5, sentence-transformers 5.7.0 preinstalled. Cell 3's real output was
  not pasted.
- **Changes:** `torch==2.11.0+cu130` with a CPU-build rule; `[CACHE QUALITY]`
  not printed for the test split (`tests/test_test_split_quality.py`);
  `lightning.gpu` probed before use, fallback reason in the manifest; cell 3
  classifies every `pip check` complaint; cell 7 prints one verdict line per
  check.
- **Expected conflicts [DERIVED]:** see issues.md E11 (simulated; to confirm).
- **Tests:** a new venv with torch 2.11.0 (CPU, macOS arm64) and the other
  pins: `python -m pytest tests -q` → 283 passed, 1 skipped in 164.98 s.

## 2026-10-28 — Section A on the T4; training-speed profile (E12)

- **Section A (user, T4, `44fc12a`):** determinism pair IDENTICAL (0
  differences, max 0.0); `lightning.gpu` repeatable, max difference from
  `lightning.qubit` 0.0 for outputs and both gradients; generation 0.58
  s/question (full cache ≈ 0.89 h [DERIVED]); train step 69.9 s → 20 epochs
  ≈ 58.5 h per run [DERIVED]. Section B (cache build) started.
- **The 0.0 difference:** the reference is built with
  `quantum_device="lightning.qubit"`, which `_build_device` tries alone (no
  fallback); `TorchLayer` returns float32 [VERIFIED locally], so
  float64-level differences between the simulators round away. The quantum
  check now records both QNode device names and seconds per pass.
- **Profile (E12):** CPU step 0.86 s, 98 % in the circuit (512 per-row
  tapes per step, adjoint). Torch statevector prototype: same outputs and
  gradients within 1.5e-8 / 1.9e-6, 8 ms per 128 rows. Proposed; awaiting
  approval.
- **Weight-change metric:** denominator floored at 1e-3 (fusion read
  7.07e+08 on the T4).
- **Tests:** 284 passed, 1 skipped (torch 2.11.0 CPU).

## 2026-10-28 — Step 7 code: B4, B5, B7, B3 (CPU)

- **B5** evidence-weighted vote (pre-registered weighting, dossier B5);
  **B4** letter pick (prompt fixed in `LETTER_PROMPT`, same generator, revision
  checked); **B7** probe epochs chosen on a train holdout; **B3** test from
  the selected checkpoint only, with `test_from`. `--out-dir` writes per-item
  records.
- **Real-model check (CPU, QAIR_SLOW=1):** Qwen2.5-0.5B-Instruct letters A–H
  are single tokens; 20 ARC-Easy validation items scored twice, bit-identical.
  No accuracy computed.
- **Tests:** 304 passed, 2 skipped (torch 2.11.0 CPU). Not run on the
  ARC-Easy cache yet (Section B is building it).

## 2026-10-28 — Full ARC-Easy cache and its gate (finding; train/validation only)

- **Cache (Section B, user, commit `44fc12a`, session
  `20261028_135552_44fc12a`):** train 2251, validation 570, test 2376, all
  `complete=True`, gen_seed 0; sha256 train `4bc0031289a03e4f…`, validation
  `0760535c445ad6dc…`, test `5faa6d62c82612d6…`; manifest
  `runs/20261028_135552_44fc12a/cache_manifest.json`. Canonical Tier 0 cache.
- **Gate (train / validation), with binomial SE and exact two-sided p against
  per-item chance 0.2501 / 0.2500 (`scripts/gate_significance.py`):**
  support 0.3350 ± 0.0099 (p 2.8e-19) / 0.3298 ± 0.0197 (p 2.3e-5);
  attack 0.1804 ± 0.0081 (p 3.0e-15, below) / 0.1719 ± 0.0158 (p 9.9e-6, below);
  margin 0.2554 ± 0.0092 (p 0.58) / 0.2509 ± 0.0182 (p 0.99);
  LLM likelihood 0.5722 ± 0.0104 / 0.5825 ± 0.0207. Fallbacks 1/18004, 0/4562.
- **Interpretation (dossier D1, D5):** support carries signal at full scale;
  the attack channel is anti-informative (first-order implied η ≈ 0.91 ±
  0.07 train, 0.99 ± 0.16 validation) and cancels it, so the margin (= B5
  vote = Tier 1 gate statistic) is at chance; 143/570 is below the gate's
  164. The capstone's n = 80 had power 0.52 for this effect, but its 14/80
  is unlikely at the ARC-Easy rate (p 1.1e-3): probably a dataset effect
  (ARC-Challenge), not only low power.
- **Consequence:** T1c attack verification is the top-priority evidence fix
  (improvement_plan.md note; reordering the staging is proposed, not adopted).

## 2026-10-28 — Decisions; B6; E12 review branch

- **E12:** pushed for review as branch `e12-torch-statevector` (`7960dc5`
  code, `c0c6b2d` docs; rebased on `81015be`; branch suite 339 passed, 2
  skipped). Not merged. Docs on the branch: both engines are exact classical
  simulations of the same circuit; CPU 0.75 s/step vs T4 69.9 s/step, read as
  per-call GPU overhead of 512 per-row circuits [HYPOTHESIS until cell 6].
- **PD-14 (B6 families)** and **PD-15 (T1c first)** recorded as provisional
  in supervisor_decisions.md; B5 kept as pre-registered, any support-only
  vote exploratory.
- **B6 implemented:** item-level paired bootstrap averaging seeds, per-seed
  McNemar, Holm within each family, PD-11 verdict. Simulation under H0:
  pooled McNemar 18.3 %, item bootstrap 5.0 % (300 runs, κ = 0.8).

## 2026-10-28 — E12 merged

- **Merge:** `b548095` (merge commit of `e12-torch-statevector` after the
  reviewer's full read; user approval). Merged suite 350 passed, 2 skipped.
- **Follow-up:** `quantum_simulator` compared on resume and recorded in the
  manifest; cell 7 prints a torch-engine verdict line. 352 passed, 2 skipped.
- **Next:** T4 smoke timing at the follow-up commit (cells 0–7).

## 2026-10-29 — E12 measured on the T4 (closed); Step 7 notebook

- **T4 smoke run (user, commit `2f30e39`, session `20261028_170721_2f30e39`,
  smoke cache 20 train / 10 validation, torch circuit engine):** train step
  1.514 s (was 69.9 s), [DERIVED] one epoch ≈ 3.6 min, 20 epochs ≈ 1.21 h.
  Determinism pair IDENTICAL. Torch statevector vs `lightning.qubit`: max
  difference 1.9e-6 (weight gradient, float32); seconds per 128-row pass
  torch 0.024, `lightning.gpu` 41.1. The 1-epoch smoke run reproduces the
  PennyLane-engine run (train loss 1.6301 vs 1.6302, validation 0.40,
  identical diagnostics). Fusion weight-change metric 0.707 with the norm
  floor. E12 closed.
- **Step 7 code:** `scripts/step7_runs.py` (sessions 1–4 = F0, A3, P0, P1 ×
  seeds 0/1/2, session 5 = baselines; cache hashes checked against the
  canonical manifest before training; finished runs never started again;
  status table); `main.py --cache-dir/--ckpt-dir`;
  `notebooks/cse498r_step7_baseline.ipynb`. No training run yet.
- **Local dry run (CPU, fake 29/19/23-question cache, all five sessions,
  real Qwen for the letter pick):** session 3 killed after its second
  epoch resumed from epoch 2; re-running session 1 skipped its three
  finished runs; the stats cell refused before every run was done and then
  printed both PD-14 families. Numbers from the fake cache mean nothing and
  are not reported.
- **Found:** E13, the torch engine raises on Apple-Silicon MPS (float64);
  CUDA unaffected.
- **Tests:** 365 passed, 2 skipped (torch 2.11.0 CPU); 4 mutations of
  `step7_runs.py` each fail ≥ 1 test.

## 2026-10-30 — Step 7: Tier 0 results (closed; PD-11 not met)

- **Run (user, Colab T4, commit `2966775`, five sessions; results from
  `runs/20261029_193129_2966775_step7s5/results_table.txt`, read from Drive):**
  A3, F0, P0, P1 × seeds 0/1/2, full ARC-Easy, PD-7/PD-10 protocol,
  deterministic, torch circuit engine; canonical cache hashes verified.
- **Test (n = 2376), mean ± std over seeds:** F0 0.5824 ± 0.0080, A3 0.4364 ±
  0.0078, P0 0.4231 ± 0.0112, P1 0.4297 ± 0.0030. Baselines: letter pick
  0.6953, option likelihood 0.5976, B5 vote 0.2618.
- **PRIMARY (Holm over 2):** F0 − option likelihood −0.0153 [−0.0318,
  +0.0013], p Holm 0.0695; F0 − letter pick −0.1129 [−0.1357, −0.0902], p Holm
  0.0002. **PD-11 not met.** SECONDARY (Holm over 6): every arm below both
  baselines, p Holm 0.0006 each.
- **Exploratory:** F0 − A3 +0.1459; P0 − A3 −0.0133 (p 0.051), P1 − A3
  −0.0067 (p 0.32), withdrawn under the B2 2×std rule; A3's
  destructive_fraction is saturated at 1.0 (C2), so it is no interference test.
- **Training dynamics (user report from the logs):** every F0 seed selected
  epoch 1 and early-stopped at epoch 6; train loss fell while validation
  fell; clipping on 100 % of steps from epoch 3; F0 destructive_fraction ≈ 0.
  Protocol not changed.
- **Deviation recorded:** seeds 0/1/2 instead of the plan's 42/43/44, fixed
  before the runs.
- Report: `docs/baseline/baseline_results.md`. Tier 0 closed; B1, B2, B3
  closed.
- **Next (proposed, awaiting approval):** validation-only input ablation of
  the 6 A3 / F0 best checkpoints.

## 2026-12-05 — Tier 1 start: input ablation, η audit tooling, T1c proposal (CPU; no run)

- **Input ablation (approved as proposed, `b819ddc`):**
  `scripts/input_ablation_runs.py` over A3/F0 × seeds 0/1/2 best checkpoints
  from `step7_2966775/ckpt`, validation only (test refused in code); every
  corruption of `evaluation/input_ablation.py` plus the new Q := zeros;
  item-paired bootstrap of (corrupted − intact), seeds averaged. Added: per
  item collapse entropy and answer entropy; mean entropy correct vs wrong,
  AUROC (item-bootstrap 95% CI), risk-coverage and AURC
  (`evaluation/uncertainty.py`). Diagnostic only. Step 7 notebook cell 9.
  Not run yet.
- **U1 (`911ded7`, docs only):** uncertainty-triggered evidence, the user's
  idea, proposed after Tiers 2/3. Pre-registered: dropped if the AUROC CI
  includes 0.5 for both entropies.
- **T1c step 1 (`bb7adc8`):** `scripts/attack_audit.py` sample / score,
  `docs/baseline/attack_audit_rubric.md`, notebook cell 10 (train, seed
  20261205, n = 100). Nothing labelled.
- **T1c steps 2–3:** proposal `docs/baseline/t1c_verifier_proposal.md`
  (stance verifier on the same 0.5B model, Youden τ on the 100 train labels,
  R = 3 regeneration, `stance_failed` flag, flag default off, staging cache
  copied from the Tier 0 validation cache, gate 164/570 + McNemar,
  second audit on verified validation attacks; ≈ 15–45 min T4
  [DERIVED from ASSUMPTIONS]). Not implemented; awaiting approval.
- **Environment:** the q211 test venv was rebuilt (scratchpad cleaned);
  torch 2.11.0 CPU.
- **Tests:** 390 passed, 2 skipped (was 365 + 2 skipped; +9 ablation /
  uncertainty, +16 audit).

## 2026-12-05 — Decisions PD-16 / PD-17; E14 torch change (CPU; no run)

- **Decisions recorded** (`23f7c8f`, before cell 9 is read): PD-16, T1c
  steps 2–3 approved with conditions; PD-17, the U1 rule (F0 decides; a CI
  below 0.5 is not met). `score` reports the signed attack signal with a
  95% CI (`66c554a`).
- **E14 (`75c21cd`):** Colab ships torch 2.14.1+cu130; the pin stays
  2.11.0+cu130. An explicit eval-only override for cells 9 and 10
  (`[ENV CHANGE]`, recorded); training and baseline cells refuse; cell 9
  stops if a Tier 0 checkpoint does not reproduce its logged validation
  accuracy. Any Tier 1 training on a new torch needs a Tier 0′ control in
  the same environment.
- **Tests:** 399 passed, 2 skipped.

## 2026-12-05 — Incident E15: canonical train/test cache files missing on Drive (CPU; no run)

- **Reported (user):** `arc_easy_train.pt` and `arc_easy_test.pt` missing from
  `cache/arc_easy/` (headers remain; validation intact; not in trash). Tier 0
  results and checkpoints unaffected. Root cause unknown; no repo code
  removes cache files.
- **`055c77f`:** cell 9 verifies only the validation hash and records train
  and test as not verified (missing); cell 10 (train audit) blocked until
  train is restored, never switched to validation; recovery cell 11 (rebuild
  at `44fc12a`, validation control first, `EXACT` only, gated) and backup
  cell 12 prepared, not run. Recovery ≈ 1–1.5 h T4 [DERIVED]; expected not
  exact under torch 2.14.1 (the file stores its build's torch version).
- **Backup rule** added (CLAUDE.md, E15).
- **Tests:** 414 passed, 2 skipped.

## 2026-12-05 — E15 update: stale locks; validation probe approved, decided on content (CPU; no run)

- **Reported (user):** Drive recovery restored three Oct-28 build locks
  (`arc_easy_{train,validation,test}.pt.lock`) into `cache/arc_easy/`; the
  train and test `.pt` files were not recovered.
- **`89975f8`:** `cache_recovery.py locks --move-aside` moves stale locks
  (heartbeat > 15 min) to `cache/arc_easy/_stale_locks/`, never deletes; a
  live lock stops. Tested that no lock blocks or alters a reader,
  `verify-cache` or the backup. Cells 9 and 11 run it first.
- **Cell 11 = validation probe only** (approved): rebuild validation at
  `44fc12a`, compare on content with the surviving canonical file
  ((1) identical texts / 570, (2) max abs diff of H, O, Q, llm_logprob,
  (3) per-item margin-statistic correctness), then stop whatever the result.
  Option (c) `CONTENT_EQUIVALENT` (texts identical, tensors ≤ 1e-5, margin
  identical) → restore only with `--allow-content-equivalent`, new manifest
  written alongside the canonical one. Train/test can only be text-hash
  checked (their canonical files are gone).
- **Tests:** 427 passed, 2 skipped.

## 2026-12-05 — E15 validation probe: CONTENT_EQUIVALENT (T4, Colab torch 2.14.1+cu130)

- **Run (user):** Step 7 cell 11 at `89975f8`, rebuild of ARC-Easy
  validation at `44fc12a`, gen seed 0; log
  `runs/20261205_182313_89975f8_step7s1/e15_validation_probe.log`.
- **Result:** `CONTENT_EQUIVALENT`. 570/570 identical texts and labels; max
  abs difference H, O, Q, llm_logprob = 0 (bit-identical); margin-statistic
  correctness identical on 570/570; text hash `e6dc51ac…` matches the
  manifest. The file hash differs only by build metadata (torch 2.14.1 vs
  2.11.0).
- **Decision (user, 2026-12-06):** rebuild train and test, accepted under
  PD-18 (text hash must equal the canonical manifest's, else stop, copy
  nothing). PD-18 committed before the rebuild.

## 2026-12-06 — E15: train/test restore under PD-18 prepared (CPU; no run)

- **`b1c1349`:** cell 11b rebuilds train and test at `44fc12a`, restores
  them only if each text hash equals the canonical manifest's (else nothing
  is copied), writes `cache_manifest_e15_restored.json` next to the
  canonical manifest, checks all three splits on content, and backs up to
  `arc_easy_e15_restored/`. Cell 10 re-enabled with the content check.
  Training/baselines still require the original file hashes.
- **Tests:** 436 passed, 2 skipped.

## 2026-12-06 — E15 closed: train/test restored under PD-18 (T4, Colab torch 2.14.1+cu130)

- **Run (user):** Step 7 cell 11b at `b1c1349`; log
  `runs/20261205_191213_b1c1349_step7s1/e15_train_test_restore.log`.
- **Result:** train and test `SAME_TEXT`, text hashes `f7c063b9…` /
  `ff7051f5…` = manifest; accepted under PD-18, restored, all three splits
  `[CACHE OK]`, backed up. Rebuilt train reproduces every cache quality
  statistic of the original exactly. E15 closed.
- **Four CUDA OOM warnings** (`CUDACachingAllocator`, 1.4–2.4 GB) during
  generation. The text hashes rule out the generation-fallback and skip
  paths; only a per-question option-scoring retry (llm_logprob only) is not
  ruled out by them. Cell 10 now scans the log for the three fallback
  markers and stops on any (`907d670`).
- **`907d670`:** `compare` no longer prints STOP for `SAME_TEXT`; `restore`
  prints its `[DECISION]`. Tests: 442 passed, 2 skipped.
