"""
Tier 0 input ablation on validation (approved 2026-12-05): which inputs do
the trained Step 7 arms use, and does their uncertainty predict errors?

    python scripts/input_ablation_runs.py --ckpt-dir D --cache-dir C --out OUT.json

Reads the validation-selected checkpoints {arm}_ARC-Easy_s{seed}_best.pt of
A3 (v46) and F0 x seeds 0/1/2 from the Step 7 folder. For each, every
corruption in evaluation/input_ablation.CORRUPTIONS is run on the full
validation split, and per item: 0/1 correctness under each corruption,
collapse entropy and answer entropy of the intact pass.

Per arm, for each corruption: accuracy per seed, and the item-paired
bootstrap of (corrupted - intact), seeds averaged inside each resample
(evaluation/stats.paired_bootstrap, B6). Per arm, for each entropy: mean
entropy of correct vs wrong items, AUROC for predicting an error with its
item-bootstrap 95% CI, and the risk-coverage curve with AURC
(evaluation/uncertainty.py). Diagnostic only: nothing is trained or
selected, and the test split is refused in code.

Environment (2026-12-05): runs on whatever torch is installed. A pin
mismatch prints [ENV CHANGE] and is recorded in the report
(training/environment.evaluation_environment). The check that the Tier 0
checkpoints still reproduce under it: each seed's intact accuracy must
equal the checkpoint's logged best validation accuracy. Any MISMATCH stops
the run with a non-zero exit, after the report is written.
"""

import argparse
import json
import math
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from config import resolve_device  # noqa: E402
from evaluation.input_ablation import (  # noqa: E402
    CORRUPTIONS, HYPOTHESIS_CHANNELS, ablation_records, check_split, load_for_ablation,
)
from evaluation.stats import paired_bootstrap  # noqa: E402
from evaluation.uncertainty import ci_excludes_chance, error_prediction  # noqa: E402
from training.checkpoint import load_checkpoint_file, run_key  # noqa: E402
from training.environment import evaluation_environment  # noqa: E402
from training.seed import set_seed  # noqa: E402

ARC_CONFIG = "ARC-Easy"
ARMS = ("A3_persistent", "F0_full_with_llm_prior")
SEEDS = (0, 1, 2)
SPLIT = "validation"
ENTROPIES = ("collapse_entropy", "answer_entropy")
# Seeds the stochastic corruptions (noise, shuffle) per checkpoint.
CORRUPTION_SEED = 0


def checkpoint_path(ckpt_dir, arm, seed, arc_config=ARC_CONFIG):
    return os.path.join(ckpt_dir, f"{run_key(arm, arc_config, seed)}_best.pt")


def run_checkpoint(path, cache_dir, device, split=SPLIT):
    """Per-item records and entropies of one checkpoint, plus its logged accuracy."""

    check_split(split)
    set_seed(CORRUPTION_SEED)

    model, loader = load_for_ablation(path, None, split, cache_dir, None, None, device)
    out = ablation_records(model, loader, device)

    intact = out["records"]["intact"]
    out["intact_acc"] = sum(intact) / len(intact)
    out["logged_best_acc"] = load_checkpoint_file(path, map_location="cpu").get("best_acc")
    out["n"] = len(intact)

    return out


def summarize_arm(runs, seeds):
    """runs: {seed: run_checkpoint output} of one arm."""

    intact = {s: runs[s]["records"]["intact"] for s in seeds}
    corruptions = {}

    for name in CORRUPTIONS:

        corrupted = {s: runs[s]["records"][name] for s in seeds}
        acc = {s: sum(r) / len(r) for s, r in corrupted.items()}
        d, lo, hi, p = paired_bootstrap(corrupted, intact, seeds)

        corruptions[name] = {
            "acc_by_seed": acc,
            "acc_mean": sum(acc.values()) / len(acc),
            "delta": d, "ci": [lo, hi], "p": p,
            "identical_to_intact": all(corrupted[s] == intact[s] for s in seeds),
        }

    uncertainty = {
        key: error_prediction({s: runs[s][key] for s in seeds}, intact, seeds)
        for key in ENTROPIES
    }

    return {"corruptions": corruptions, "uncertainty": uncertainty}


def reproduces(intact_acc, logged):
    """The intact pass gives the checkpoint's logged best validation accuracy."""

    return logged is not None and abs(intact_acc - logged) < 1e-9


def mismatched_checkpoints(report):
    """['arm seed s: intact x, logged y'] for every checkpoint that does not reproduce."""

    return [f"{arm} seed {s}: intact {c['intact_acc']:.4f}, logged {c['logged_best_acc']}"
            for arm, summary in report["arms"].items()
            for s, c in summary["checkpoints"].items()
            if not reproduces(c["intact_acc"], c["logged_best_acc"])]


def format_arm(arm, summary, runs, seeds):

    lines = [f"\n=== {arm}  (validation, seeds {list(seeds)}, n = {runs[seeds[0]]['n']}) ==="]

    for s in seeds:
        r = runs[s]
        logged = r["logged_best_acc"]
        match = ("matches" if reproduces(r["intact_acc"], logged)
                 else f"MISMATCH (logged {logged})")
        lines.append(f"  seed {s}: intact {r['intact_acc']:.4f}, {match} the checkpoint's "
                     f"best validation accuracy")

    lines.append(f"  {'corruption':<28s} {'acc (seed mean)':>15s} {'delta':>8s} "
                 f"{'95% CI':>19s} {'p':>7s}")

    for name, c in summary["corruptions"].items():
        flag = ""
        if c["identical_to_intact"] and name != "intact":
            flag = "  IDENTICAL: input unused"
            if name in HYPOTHESIS_CHANNELS:
                flag += " (hypothesis channel)"
        lines.append(f"  {name:<28s} {c['acc_mean']:>15.4f} {c['delta']:>+8.4f} "
                     f"[{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] {c['p']:>7.4f}{flag}")

    lines.append("  error prediction (positive class = wrong; seed means; AUROC CI: item bootstrap)")

    for key, u in summary["uncertainty"].items():
        if any(math.isnan(x) for x in u["auroc_ci"]):
            verdict = "CI undefined (a seed has no errors or no correct items)"
        else:
            verdict = "CI excludes 0.5" if ci_excludes_chance(u) else "CI includes 0.5"
        lines.append(
            f"  {key:<17s} mean H correct {u['mean_entropy_correct']:.4f}  wrong "
            f"{u['mean_entropy_wrong']:.4f}  AUROC {u['auroc']:.4f} "
            f"[{u['auroc_ci'][0]:.4f}, {u['auroc_ci'][1]:.4f}] {verdict}")
        lines.append(
            f"  {'':<17s} AURC {u['aurc']:.4f}  (random {u['random_aurc']:.4f}, "
            f"oracle {u['oracle_aurc']:.4f})  risk at coverage "
            + " ".join(f"{c:.1f}:{r:.3f}" for c, r in
                       zip(u["coverage_grid"], u["risk_at_coverage"])))

    return "\n".join(lines)


def run_all(ckpt_dir, cache_dir, device, arms=ARMS, seeds=SEEDS, split=SPLIT):

    check_split(split)
    if split != SPLIT:
        raise ValueError(f"this diagnostic is validation-only, got split {split!r}")

    missing = [checkpoint_path(ckpt_dir, a, s) for a in arms for s in seeds
               if not os.path.exists(checkpoint_path(ckpt_dir, a, s))]
    if missing:
        raise FileNotFoundError(f"missing checkpoints: {missing}")

    env = evaluation_environment()
    report = {"split": split, "environment": env, "arms": {}, "per_item": {}}
    text = [f"environment: torch {env['torch']}, cuda {env['cuda']}, gpu {env['gpu']}, "
            + ("ENV CHANGE vs requirements.txt: " + str(env["pin_mismatches"])
               if env["env_change"] else "pins ok")]

    for arm in arms:

        runs = {s: run_checkpoint(checkpoint_path(ckpt_dir, arm, s), cache_dir, device, split)
                for s in seeds}
        summary = summarize_arm(runs, seeds)

        report["arms"][arm] = summary
        report["per_item"][arm] = {
            str(s): {k: runs[s][k] for k in ("records", *ENTROPIES)} for s in seeds}
        report["arms"][arm]["checkpoints"] = {
            str(s): {"intact_acc": runs[s]["intact_acc"],
                     "logged_best_acc": runs[s]["logged_best_acc"], "n": runs[s]["n"]}
            for s in seeds}

        text.append(format_arm(arm, summary, runs, seeds))

    return report, "\n".join(text)


def main(argv=None):

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", required=True, help="JSON report path")
    p.add_argument("--split", default=SPLIT, help="validation only; anything else is refused")
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = p.parse_args(argv)

    report, text = run_all(args.ckpt_dir, args.cache_dir, resolve_device(),
                           arms=args.arms, seeds=args.seeds, split=args.split)

    with open(args.out, "w") as f:
        json.dump(report, f)

    print(text)
    print(f"\nreport written to {args.out}")

    failed = mismatched_checkpoints(report)
    if failed:
        raise SystemExit(
            "STOP: Tier 0 checkpoints do not reproduce their logged validation "
            "accuracy in this environment:\n  " + "\n  ".join(failed)
            + "\nDo not use these numbers; paste this output to Claude Code.")


if __name__ == "__main__":
    main()
