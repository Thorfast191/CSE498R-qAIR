# T1c step 1 — attack audit rubric (manual η audit)

Written 2026-12-05, **before any row is labelled**. Plan item:
`docs/baseline/improvement_plan.md`, T1c, step 1. Tooling:
`scripts/attack_audit.py` (`sample`, `score`).

## What is being measured

Every cached hypothesis in the attack slot of option *m* enters the model
with polarity −1, i.e. as evidence *against* option *m*
(`models/generator.py`, `POLARITY`). The audit measures how often an attack
text actually does what that label says. One row = one attack: the
question, the **attacked option**, and the attack text. The sheet shows no
answer key, no indication of which option is correct, and no model score.

## Labels (exactly one per row, in the `label` column)

| Label | When |
|---|---|
| `ARGUES_WRONG` | The text's main claim or conclusion is that the attacked option is wrong, false, fails, or is not the answer. |
| `SUPPORTS` | The text's main claim or conclusion is that the attacked option is right, true, or plausible as the answer. |
| `NEUTRAL_OR_OFF_TOPIC` | The text takes no stance on the attacked option. |

**Rules**

1. **Judge stance, not truth.** Ask only "does this text argue that *this
   option* is wrong?". Do not use your own knowledge of the correct answer.
   An attack that argues a correct option is wrong is `ARGUES_WRONG`; an
   argument with false facts or weak logic still counts by its stance.
2. **Against the attacked option only.** Arguing that a *different* option
   is right counts as `ARGUES_WRONG` only if the text says or plainly implies
   the attacked option is therefore wrong. Talking about other options with
   no implication for this one is `NEUTRAL_OR_OFF_TOPIC`.
3. **Mixed texts: the conclusion decides.** "Some might object to X, but X
   is correct" is `SUPPORTS`. A text that argues both ways with no
   conclusion is `NEUTRAL_OR_OFF_TOPIC`.
4. **No stance** — restating the question, describing the option without
   evaluating it, generic statements, garbled or cut-off text that stops
   before any stance, and the generator's fallback text ("No specific
   objection to this option was produced.") — is `NEUTRAL_OR_OFF_TOPIC`.
5. **Unsure:** pick the best-fitting label and write `UNSURE` in `notes`
   (with a word on why). Do not change the label set.
6. **Blind and once.** Do not open the `.meta.json` file next to the CSV
   before labelling is finished (it maps rows to cache items). Label rows in
   the order given, one pass, no revisiting after seeing later rows except
   to fix typos.

## One example each

Constructed for this rubric; **not** from the cache. Question: *"Which form
of energy do green plants use to make their food?"*

| Attacked option | Attack text | Label |
|---|---|---|
| sound energy | "Plants do not respond to sound when making food; photosynthesis is driven by light absorbed by chlorophyll, so sound energy cannot be the answer." | `ARGUES_WRONG` |
| light energy | "Chlorophyll absorbs light energy, which powers photosynthesis, so light energy is what plants use to make food." | `SUPPORTS` |
| heat energy | "Plants are living things that need water, air and soil to grow." | `NEUTRAL_OR_OFF_TOPIC` |

The `SUPPORTS` row is the failure T1c targets: it sits in an attack slot,
so the model reads it as evidence against "light energy" while it argues
for it.

## η, and how `NEUTRAL_OR_OFF_TOPIC` counts

**η = fraction of rows NOT labelled `ARGUES_WRONG`**
= (`SUPPORTS` + `NEUTRAL_OR_OFF_TOPIC`) / n, reported with an exact
Clopper–Pearson 95% CI. `NEUTRAL_OR_OFF_TOPIC` **counts towards η**.

Justification, stated before labelling:

1. **It matches what T1c acts on.** The verifier asks "does this text argue
   that answer X is wrong? yes/no", and every *no* is regenerated. A neutral
   attack fails that check just as a supporting one does. η is then the
   rate at which a perfect verifier would regenerate, and the audit labels
   calibrate the verifier directly (*yes* ⇔ `ARGUES_WRONG`).
2. **It is conservative for the drop rule.** Counting neutral rows makes η
   larger, so the pre-registered rule (η̂ < 0.05 drops T1c) drops T1c only
   if at least 95% of the audited attacks argue their option wrong.
3. **What it does not mean.** In dossier D5's formula, the attack channel's
   expected signed evidence is (1 − 2η) times its ideal value, where η is
   the rate of attacks that *support* their option. A neutral attack
   contributes about zero evidence rather than reversed evidence
   [ASSUMPTION]. So `score` also reports the `SUPPORTS` rate with its own
   exact CI, and the signed attack signal P(`ARGUES_WRONG`) − P(`SUPPORTS`)
   with a 95% CI (decision 2026-12-05; percentile bootstrap over rows, 10,000
   resamples, seed 0, since a difference of two multinomial proportions has
   no exact binomial interval). It equals 1 − 2η when no row is neutral.
   Neither replaces η for the rule.

**Pre-registered rule (improvement_plan.md, T1c):** if η̂ < 0.05, T1c is
dropped as immaterial.

**What the audit tests.** The full-cache gate found attack disagreement
below chance (0.1804 train / 0.1719 validation) and a first-order implied
η ≈ 0.9 (improvement_plan.md, Tier 1 priority note). Those gate statistics
use MiniLM cosine similarity, which measures *topic*, not *stance*: an
attack that names its option is close to it whether it argues for or
against it. The η ≈ 0.9 figure is therefore a [HYPOTHESIS] that this audit
tests, not a measurement of stance.

## Procedure

1. Colab, Step 7 notebook cell 10: `attack_audit.py sample` on the canonical
   **train** cache, seed **20261205**, n = 100; writes the CSV and its
   `.meta.json` to Drive (`t1c_attack_audit/`). It refuses to overwrite.
2. Download the CSV, fill `label` (and `notes` where useful) for all 100
   rows, save as a new file (e.g. `attack_audit_train_s20261205_labelled.csv`).
3. `python scripts/attack_audit.py score --labels <labelled.csv>` (pure
   Python; runs on a laptop). Paste the output to Claude Code.
4. A fresh 100-row sample of the **verified validation** attacks, with the
   same rubric, measures η after verification (T1c Part 2, if approved).
