# T1c steps 2–3: attack verifier and regeneration — PROPOSAL (not implemented)

Written 2026-12-05. **Status: approved by the user 2026-12-05 with the
changes in "Decisions (2026-12-05)" below (PD-16), conditional on train-audit
η̂ ≥ 0.05. Not implemented: waits for the audit score.**
Plan item: `docs/baseline/improvement_plan.md`, T1c (PD-3, PD-15). Step 1,
the manual η audit, is `scripts/attack_audit.py` with
`docs/baseline/attack_audit_rubric.md` (`bb7adc8`).

**Precondition.** Steps 2–3 start only after the 100-row train audit has
been scored and η̂ ≥ 0.05. If η̂ < 0.05, T1c is dropped (pre-registered).

## Problem / Root cause

Polarity is set by the generation mode, not by what the text says
(`models/generator.py`, `POLARITY`; issues.md D5). An attack that argues
*for* its option enters the model as evidence *against* it. On the full
Tier 0 cache, attack disagreement is below chance (0.1804 train / 0.1719
validation) and the margin statistic is at chance (143/570 on validation,
gate 164) [VERIFIED: improvement_plan.md Tier 1 priority note]. The
implied η ≈ 0.9 comes from cosine statistics, which measure topic, not
stance, so it is a [HYPOTHESIS] the audit tests.

## Proposed solution

### 1. Verifier (stance only)

- **Model:** the same Qwen2.5-0.5B-Instruct as the generator, at the
  cache's recorded revision, sharing the loaded weights (no second model).
- **Prompt** (chat template, the generator's system prompt):

  ```
  Question: {question}
  Answer option: {attacked option}
  Statement: {attack text}

  Does the statement argue that this answer option is wrong? Answer Yes or No.
  ```

  Score s = log p("Yes") − log p("No") for the first answer token (the
  "Yes"/"No" token ids fixed in code and recorded). One forward pass per
  attack, no generation.
- **Never sees the answer key**, nor the other options: the same inputs the
  attack prompt had, plus the attack. Nothing label-derived enters the
  cache.
- **Threshold, calibrated only on the 100 labelled train rows:** pass iff
  s > τ; "pass" means `ARGUES_WRONG`. Pre-registered default (PD-16):
  **τ = 0**. Only if each class has ≥ 20 of the 100 labels, τ instead
  maximises Youden's J (sensitivity + specificity − 1) for detecting
  non-compliant attacks (`SUPPORTS` or `NEUTRAL_OR_OFF_TOPIC`), ties to the
  smaller τ; with fewer, stop and label 100 more train attacks.
  Report precision and recall of both classes with exact CIs, the verifier's
  AUROC with an item-bootstrap CI, and the confusion table.
- **Pre-registered stop:** if the verifier's AUROC CI on the 100 train
  labels includes 0.5, it cannot judge stance; T1c stops there and that is
  the finding.

### 2. Regeneration

- For each attack with s ≤ τ: resample the **same attack prompt** (T = 0.7)
  up to **R = 3** times, seed = f(GEN_SEED, raw index, hypothesis slot,
  round), re-verify each; keep the first that passes.
- If none passes, keep the **original** attack and set its
  `stance_failed = True` (plan wording; keeping the best-scoring candidate
  instead would be a second variable).
- **K = 2N stays; no tensor shape changes.** H stays (B, 2N, 384) in the
  cache and (B, 2N, D) in the model. New per-item field `stance_failed`:
  (K,) bool per sample, (B, K) after collate; False for every support slot
  and for caches without the field (the v46 cache).
- **Masking is a separate arm**, later and only with approval: it would
  AND `~stance_failed` into the existing (B, K) hypothesis mask. Not part
  of this step.

### 3. Flag, cache, provenance

- `config.ATTACK_VERIFY = False` (default **off**); CLI flag on the build
  script. With it off, every code path is byte-identical to now.
- **The v46 cache and every Tier 0 result are untouched.** The staging
  cache is written to a **new folder** (`cache/arc_easy_t1c_verify/`, on
  Drive `cache/arc_easy_t1c_verify/`).
- **Built from the Tier 0 validation cache, not regenerated from scratch:**
  supports, options, question, `llm_logprob` and O/Q embeddings are copied
  byte-identical; only failing attacks are replaced and re-encoded. So the
  comparison changes exactly one thing (attacks). A test checks that every
  non-attack field is identical.
- **Header and manifest** record: verifier prompt sha256, the Yes/No token
  ids, τ and the calibration file's sha256, R, the regeneration seed rule
  and GEN_SEED, the source cache's sha256, and per-split counts (verified,
  regenerated per round, `stance_failed`).
- Cache format version unchanged (46): the new field is optional and the
  loader treats its absence as all False [to be confirmed against
  `_check_version` when implementing].
- Pipeline order is unchanged: verification is a sub-step of the hypothesis
  generator stage at cache-build time; the model's forward pass does not
  change.

### 4. Staging and gate (validation only, 570 items)

- Gate statistics on the staging cache (`report_quality`): support
  agreement (unchanged by construction), attack disagreement, margin.
- **Gate:** margin ≥ **164/570** (exact Poisson-binomial threshold,
  `scripts/gate_significance.py`) **and** exact McNemar on per-item margin
  correctness, staging vs the Tier 0 validation cache (same 570 items),
  improvement direction, two-sided p < 0.05. Both must hold for T1c to be
  adopted. Attack disagreement gets the same McNemar, reported only.
- `report_quality` needs per-item margin records for the McNemar; that is a
  small refactor of the statistic, not of its definition.
- Test split: never built, never gated (rule 5).

### 5. Second audit (η after)

A fresh 100-row sample of the **verified validation** attacks, drawn with
`attack_audit.py sample --split validation` on the staging cache with a new
fixed seed, labelled with the same rubric. Prediction (plan): η̂ after <
η̂ before, non-overlapping exact CIs.

**Recommended addition (needs your OK):** mix in 50 unverified Tier 0
validation attacks, shuffled, so the labeller does not know which are
verified. That blinds the labeller and gives a same-split before/after
comparison.

## Expected impact

If η is near the implied 0.9 and the verifier works, attack disagreement
should rise above chance and the margin should rise with it. Size
unknown [HYPOTHESIS].

## Risks

1. **Same model as generator and verifier: correlated errors.** The 0.5B
   verifier may approve exactly what the 0.5B generator writes, and can
   only filter what it can already judge. The verifier stays fixed across
   later T1 steps (a larger verifier would be a separate variable).
2. **A better gate does not guarantee a better trained model.** The gate
   statistic has a fixed sign. A trained arm can already learn to flip a
   *consistently* wrong attack sign, because polarity is an input. T1c can
   help the trained model only where non-compliance varies from item to
   item, not where it is systematic.
3. **The gate uses cosine similarity (topic, not stance).** A compliant
   attack that names its option can be as close to it as a supporting one.
   So the gate may not move even if η falls, or may move because
   regenerated texts differ in length or topic. The implied η ≈ 0.9 is a
   hypothesis; the audits measure stance directly.
4. **Stance is not correctness.** The attack prompt asks for an objection
   to every option, the correct one included. A compliant attack on the
   correct answer still argues against it. Verification makes attacks
   compliant; it cannot make attacks on correct options weaker. The channel
   carries signal only if they are.
5. **Regeneration bias:** attacks drift towards phrasings the verifier
   likes and may lose diversity (D2).
6. **Calibration on 100 labels.** If η̂ ≈ 0.9, only about 10 rows are
   `ARGUES_WRONG`, so τ is unstable and the in-sample precision and recall
   are optimistic. The second audit is the out-of-sample check.
7. **Before and after audits use different splits** (train vs validation)
   and an unblinded labeller. The recommended mixed sample fixes both.
8. **Yes/No bias** of a 0.5B model (e.g. "Yes" almost always). The
   calibrated τ absorbs a constant offset; near-constant s fails the AUROC
   stop rule.

## Implementation (after approval)

- `models/attack_verifier.py`: prompt, Yes/No scoring (shares the
  generator's model and tokenizer).
- `scripts/attack_verify.py`: `calibrate` (labelled CSV + `.meta.json` +
  train cache → τ and the calibration report), `build` (Tier 0 validation
  cache → staging cache), `gate` (staging vs Tier 0: counts, McNemar).
- `training/dataset.py`: optional `stance_failed`, carried through
  `collate_fn`; header block.
- `config.py`: `ATTACK_VERIFY = False`, `ATTACK_VERIFY_ROUNDS = 3`.
- Tests on CPU with a fake LM with fixed logits: threshold choice, R limit,
  flags, non-attack fields byte-identical, header fields, test split
  refused, v46 cache loads unchanged, McNemar on hand-built records.
- Step 7 notebook: one cell each for calibrate, build and gate, and for the
  second-audit sample.

## T4 time [DERIVED from ASSUMPTIONS]

Rates: 0.22 s per scored sequence (0.88 s per question of 4 cloze
sequences, improvement_plan.md T1c) and about 0.07 s per generated
hypothesis (0.58 s per question of 8 hypotheses, E12 smoke measurement).

| Step | Work | Estimate |
|---|---|---|
| Model load, cache copy | once per session | ≈ 5 min |
| Calibrate | 100 stance checks | < 1 min |
| Verify validation | 570 × 4 = 2280 checks | ≈ 8 min |
| Regenerate, worst case η = 0.9, R = 3 | ≤ 3 × (2052 generations ≈ 2.4 min + 2052 checks ≈ 7.5 min) | ≤ 30 min |
| Re-encode, gate | MiniLM on ≤ 2280 texts | ≈ 1 min |
| **Total** |  | **≈ 15–45 min**, under the 1 h limit |

A full cache (train + validation + test, 20,788 attacks) would take about
1.3 h for verification plus up to about 4.5 h of regeneration and re-verification in the worst
case. That is a separate decision, only after the gate passes.

## Decisions (2026-12-05, the user; PD-16) — these override the text above

1. **Approved**, conditional on train-audit η̂ ≥ 0.05.
   - **Threshold:** pre-registered default **s > 0** (log p(Yes) −
     log p(No) > 0). Youden's J (as in §1) is used only if each class has
     ≥ 20 of the 100 train labels; otherwise **stop** and the user labels
     100 more train attacks before any threshold is chosen.
   - **`stance_failed` may itself predict the answer** (attacks on the
     correct option may keep failing). The gate step also reports, on
     validation, the baseline "pick the option whose attack is
     `stance_failed`" (ties and items with no or several flagged options
     handled by a rule fixed in code before the build is run), with its
     accuracy against per-item chance. The flag is **never** fed to the
     model except in the separate masking arm.
   - `attack_audit.py score` reports the signed attack signal
     p(`ARGUES_WRONG`) − p(`SUPPORTS`) with a 95% CI (`66c554a`).
2. **Blinded second audit approved:** 100 verified + 50 unverified
   validation attacks, shuffled together.
3. **Verifier stop rule approved:** stop T1c if the verifier's AUROC CI on
   the train labels includes 0.5.
