"""
T1c step 1 -- the manual eta audit (docs/baseline/improvement_plan.md, T1c;
rubric: docs/baseline/attack_audit_rubric.md).

    python scripts/attack_audit.py sample --cache-dir C --split train --seed S --out audit.csv
    python scripts/attack_audit.py score --labels audit_labelled.csv

`sample` draws n attacking hypotheses uniformly, without replacement, from
all attack slots of one cache split, with a fixed seed, and writes a CSV in
shuffled order with: audit_id, question, attacked_option, attack_text, and
empty label and notes columns for the labeller. It shows no answer key, no
indication of which option is correct, and no model score. A sidecar
`<out>.meta.json` records the seed, the cache file and its sha256, the
population size, and which cache item and hypothesis slot each audit_id is
(needed later to calibrate the verifier); it also holds no answer key. The
test split is refused, and an existing output is never overwritten.

`score` reads the labelled CSV and reports eta-hat = the fraction NOT
labelled ARGUES_WRONG with an exact Clopper-Pearson 95% CI, the three-way
breakdown, and the pre-registered T1c rule: eta-hat < 0.05 drops T1c.
"""

import argparse
import csv
import json
import math
import os
import random
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

LABELS = ("ARGUES_WRONG", "SUPPORTS", "NEUTRAL_OR_OFF_TOPIC")
COLUMNS = ("audit_id", "question", "attacked_option", "attack_text", "label", "notes")
SPLITS = ("train", "validation")
N_DEFAULT = 100
# Pre-registered (improvement_plan.md, T1c): T1c is dropped if eta-hat < 0.05.
DROP_BELOW = 0.05
# Signed attack signal: per-row score +1 ARGUES_WRONG, 0 NEUTRAL, -1 SUPPORTS.
SIGN = {"ARGUES_WRONG": 1, "NEUTRAL_OR_OFF_TOPIC": 0, "SUPPORTS": -1}
N_BOOT = 10000
BOOT_SEED = 0


# ---------------------------------------------------------------------------
# Exact binomial CI
# ---------------------------------------------------------------------------

def binom_cdf(k, n, p):
    """P(X <= k), X ~ Binomial(n, p)."""

    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def _bisect(f, lo=0.0, hi=1.0, iters=200):
    """Root of a function increasing on [lo, hi]."""

    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided (1 - alpha) CI for a binomial proportion k / n."""

    if not 0 <= k <= n or n <= 0:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")

    # lower: P(X >= k | p) = alpha/2, increasing in p
    lower = 0.0 if k == 0 else _bisect(lambda p: (1 - binom_cdf(k - 1, n, p)) - alpha / 2)
    # upper: P(X <= k | p) = alpha/2, decreasing in p
    upper = 1.0 if k == n else _bisect(lambda p: alpha / 2 - binom_cdf(k, n, p))

    return lower, upper


def signed_signal_ci(signs, n_boot=N_BOOT, seed=BOOT_SEED, alpha=0.05):
    """
    Percentile bootstrap CI over rows for mean(signs) = p(ARGUES_WRONG) -
    p(SUPPORTS). A difference of two multinomial proportions has no exact
    binomial interval, hence the bootstrap; seeded, so it is reproducible.
    """

    rng = random.Random(seed)
    n = len(signs)
    boots = sorted(sum(rng.choices(signs, k=n)) / n for _ in range(n_boot))

    lo = boots[int(math.floor(alpha / 2 * (n_boot - 1)))]
    hi = boots[int(math.ceil((1 - alpha / 2) * (n_boot - 1)))]
    return lo, hi


# ---------------------------------------------------------------------------
# sample
# ---------------------------------------------------------------------------

def check_split(split):
    if split not in SPLITS:
        raise ValueError(f"the audit reads train or validation, never {split!r} "
                         f"(CLAUDE.md rule 5)")


def attack_slots(samples):
    """(item index, hypothesis index) of every attacking hypothesis."""

    slots = []
    for i, s in enumerate(samples):
        for k, mode in enumerate(s["modes"]):
            if mode == "attack":
                slots.append((i, k))
    return slots


def draw(samples, n, seed):
    """n attack slots without replacement, then shuffled, from one seeded RNG."""

    slots = attack_slots(samples)
    if n > len(slots):
        raise ValueError(f"asked for {n} attacks, the cache has {len(slots)}")

    rng = random.Random(seed)
    chosen = rng.sample(slots, n)
    rng.shuffle(chosen)
    return chosen, len(slots)


def audit_rows(samples, chosen):
    """CSV rows and the private key, in the same shuffled order."""

    rows, key = [], {}
    width = len(str(len(chosen)))

    for j, (i, k) in enumerate(chosen, start=1):
        s = samples[i]
        audit_id = f"T{j:0{width}d}"
        option = int(s["hyp_option"][k])
        rows.append({
            "audit_id": audit_id,
            "question": s["question"],
            "attacked_option": s["options"][option],
            "attack_text": s["hypotheses"][k],
            "label": "",
            "notes": "",
        })
        key[audit_id] = {"item": i, "hypothesis": k, "option_index": option,
                         "is_fallback": bool(s["is_fallback"][k])}
    return rows, key


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def sample(cache_dir, split, seed, out, n=N_DEFAULT, arc_config="ARC-Easy"):

    check_split(split)

    meta_path = out + ".meta.json"
    for path in (out, meta_path):
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; the audit never overwrites a sample")

    from config import cache_filename
    from training.dataset import safe_load_cache
    from training.environment import evaluation_environment
    from training.manifest import file_sha256

    cache_path = os.path.join(cache_dir, cache_filename(split, arc_config))
    data = safe_load_cache(cache_path)
    if not data.get("complete"):
        raise ValueError(f"{cache_path} is an incomplete cache")

    chosen, population = draw(data["samples"], n, seed)
    rows, key = audit_rows(data["samples"], chosen)

    meta = {
        "seed": seed, "n": n, "split": split, "arc_config": arc_config,
        "cache_file": os.path.basename(cache_path),
        "cache_sha256": file_sha256(cache_path),
        "hypotheses_sha256": data.get("hypotheses_sha256"),
        "population_attacks": population, "population_items": len(data["samples"]),
        "n_fallback_in_sample": sum(v["is_fallback"] for v in key.values()),
        "environment": evaluation_environment(),
        "procedure": "random.Random(seed).sample(all attack slots in cache order, n), "
                     "then .shuffle() with the same RNG; ids in shuffled order",
        "key": key,
    }

    write_csv(out, rows)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)

    print(f"{n} attacks from {population} ({len(data['samples'])} {split} items), seed {seed}")
    print(f"cache {meta['cache_file']} sha256 {meta['cache_sha256'][:16]}")
    print(f"wrote {out} and {meta_path}")
    return meta


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def read_labels(path):
    """{audit_id: label}; refuses blanks, unknown labels and duplicate ids."""

    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    labels, problems = {}, []
    for r in rows:
        audit_id = (r.get("audit_id") or "").strip()
        label = (r.get("label") or "").strip().upper()
        if not audit_id:
            problems.append("a row has no audit_id")
        elif audit_id in labels:
            problems.append(f"{audit_id}: duplicate")
        elif label not in LABELS:
            problems.append(f"{audit_id}: label {label!r} is not one of {LABELS}")
        else:
            labels[audit_id] = label

    if problems:
        raise ValueError("labelled CSV refused:\n  " + "\n  ".join(problems))
    if not labels:
        raise ValueError(f"{path} has no labelled rows")
    return labels


def score(labels, alpha=0.05):

    n = len(labels)
    counts = {lab: sum(v == lab for v in labels.values()) for lab in LABELS}
    k = n - counts["ARGUES_WRONG"]

    eta = k / n
    lo, hi = clopper_pearson(k, n, alpha)
    flip_lo, flip_hi = clopper_pearson(counts["SUPPORTS"], n, alpha)
    signs = [SIGN[labels[k]] for k in sorted(labels)]

    return {
        "n": n, "counts": counts,
        "eta_hat": eta, "eta_ci": [lo, hi],
        "supports_rate": counts["SUPPORTS"] / n, "supports_ci": [flip_lo, flip_hi],
        "signal_factor": sum(signs) / n,
        "signal_ci": list(signed_signal_ci(signs, alpha=alpha)),
        "t1c_dropped": eta < DROP_BELOW,
    }


def format_score(r):

    lines = [f"attack audit: n = {r['n']}"]
    for lab in LABELS:
        c = r["counts"][lab]
        lines.append(f"  {lab:<22s} {c:4d}  ({c / r['n']:.3f})")
    lines.append(f"eta-hat (not ARGUES_WRONG) = {r['eta_hat']:.4f}  exact 95% CI "
                 f"[{r['eta_ci'][0]:.4f}, {r['eta_ci'][1]:.4f}]")
    lines.append(f"SUPPORTS rate (sign flips) = {r['supports_rate']:.4f}  exact 95% CI "
                 f"[{r['supports_ci'][0]:.4f}, {r['supports_ci'][1]:.4f}]")
    lines.append(f"signed attack signal P(ARGUES_WRONG) - P(SUPPORTS) = {r['signal_factor']:+.4f}"
                 f"  95% CI [{r['signal_ci'][0]:+.4f}, {r['signal_ci'][1]:+.4f}]"
                 f" (row bootstrap, {N_BOOT} resamples, seed {BOOT_SEED})")
    lines.append("  (+1 = every attack argues its option wrong; NEUTRAL carries no sign; "
                 "equals dossier D5's 1 - 2*eta when no row is NEUTRAL)")
    lines.append("pre-registered rule (eta-hat < 0.05 drops T1c): "
                 + ("T1c DROPPED" if r["t1c_dropped"] else "T1c continues"))
    return "\n".join(lines)


def main(argv=None):

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample", help="draw the audit sample")
    s.add_argument("--cache-dir", required=True)
    s.add_argument("--split", default="train")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--n", type=int, default=N_DEFAULT)
    s.add_argument("--arc-config", default="ARC-Easy")
    s.add_argument("--out", required=True)

    c = sub.add_parser("score", help="score a labelled audit CSV")
    c.add_argument("--labels", required=True)
    c.add_argument("--json", default=None, help="also write the result here")

    args = p.parse_args(argv)

    if args.command == "sample":
        sample(args.cache_dir, args.split, args.seed, args.out, args.n, args.arc_config)
        return

    result = score(read_labels(args.labels))
    print(format_score(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
