"""
Does the model's uncertainty predict its errors? (diagnostic only)

Two per-item uncertainties of one forward pass:

  * collapse entropy -- entropy (nats) of the hypothesis weights |c_k|^2
    (`collapse_probs`, models/interference.py), over the real hypotheses;
  * answer entropy   -- entropy (nats) of the predicted option
    distribution exp(scores), over the real options.

For each, with "wrong" as the positive class:

  * mean entropy of correct and of wrong items;
  * AUROC = P(entropy of a wrong item > entropy of a correct item), ties
    counted 1/2 (Mann-Whitney). 0.5 = no information; > 0.5 = higher
    entropy on errors;
  * risk-coverage: items sorted by entropy, most certain first; at
    coverage k/n the risk is the error rate of the k kept items. AURC is
    the mean risk over k = 1..n. A random ordering has expected AURC equal
    to the error rate; the oracle (all correct items first) is the floor.

Seeds are never pooled (B6): every statistic is computed per seed and
averaged over seeds. The AUROC CI resamples ITEMS, each resampled item
keeping all its seeds, as evaluation/stats.paired_bootstrap does.

Both entropies are in nats and not normalized by the number of options or
hypotheses; ARC-Easy validation has 567 of 570 items with 4 options
(docs/baseline/improvement_plan.md, Tier 1 gate), so this barely matters.
"""

import torch

from evaluation.stats import BOOT_SEED, N_BOOT, as_matrix

# Coverages at which the risk-coverage curve is reported.
COVERAGE_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def masked_entropy(probs, mask=None):
    """(B, M) probabilities, (B, M) bool mask -> (B,) entropy in nats."""

    terms = probs * torch.log(probs.clamp(min=1e-12))

    if mask is not None:
        terms = terms.masked_fill(~mask, 0.0)

    return -terms.sum(dim=1)


def auroc(scores, positive):
    """
    P(score of a positive > score of a negative) + 1/2 P(tie), by midranks.
    scores: (n,) float; positive: (n,) bool. NaN when a class is empty.
    """

    scores = torch.as_tensor(scores, dtype=torch.float64)
    positive = torch.as_tensor(positive, dtype=torch.bool)

    n_pos = int(positive.sum())
    n_neg = positive.numel() - n_pos

    if n_pos == 0 or n_neg == 0:
        return float("nan")

    values, inverse, counts = torch.unique(scores, return_inverse=True,
                                           return_counts=True)
    upper = torch.cumsum(counts, dim=0).to(torch.float64)
    midrank = upper - (counts.to(torch.float64) - 1) / 2

    rank_sum = midrank[inverse][positive].sum().item()

    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def risk_coverage(scores, wrong):
    """
    Items sorted by score, lowest (most certain) first, stable on ties.
    Returns (coverage, risk), each (n,): coverage k/n and the error rate of
    the first k items, k = 1..n.
    """

    scores = torch.as_tensor(scores, dtype=torch.float64)
    wrong = torch.as_tensor(wrong, dtype=torch.float64)

    order = torch.sort(scores, stable=True).indices
    k = torch.arange(1, scores.numel() + 1, dtype=torch.float64)

    return k / scores.numel(), torch.cumsum(wrong[order], dim=0) / k


def aurc(scores, wrong):
    """Area under the risk-coverage curve: mean risk over k = 1..n."""

    return risk_coverage(scores, wrong)[1].mean().item()


def oracle_aurc(wrong):
    """AURC of the ordering that keeps every correct item first."""

    wrong = torch.as_tensor(wrong, dtype=torch.float64)

    return aurc(wrong, wrong)


def risk_at(coverage, risk, grid=COVERAGE_GRID):
    """Risk at the smallest k with k/n >= c, for each c in grid."""

    return [risk[int(torch.searchsorted(coverage, c - 1e-12))].item() for c in grid]


def error_prediction(entropy_by_seed, correct_by_seed, seeds,
                     n_boot=N_BOOT, seed=BOOT_SEED, alpha=0.05):
    """
    entropy_by_seed, correct_by_seed: {seed: per-item list}, the same items
    in the same order for every seed. Every number is the mean over seeds
    of the per-seed statistic; `auroc_ci` is the item-bootstrap percentile
    CI of that seed mean.
    """

    ent = as_matrix(entropy_by_seed, seeds).to(torch.float64)
    wrong = as_matrix(correct_by_seed, seeds) < 0.5

    def mean_auroc(rows):
        return sum(auroc(ent[rows, j], wrong[rows, j]) for j in range(len(seeds))) / len(seeds)

    per_seed = []

    for j, s in enumerate(seeds):

        e, w = ent[:, j], wrong[:, j]
        coverage, risk = risk_coverage(e, w)

        per_seed.append({
            "seed": s,
            "n_correct": int((~w).sum()),
            "n_wrong": int(w.sum()),
            "mean_entropy_correct": e[~w].mean().item() if (~w).any() else float("nan"),
            "mean_entropy_wrong": e[w].mean().item() if w.any() else float("nan"),
            "auroc": auroc(e, w),
            "aurc": risk.mean().item(),
            "random_aurc": w.double().mean().item(),
            "oracle_aurc": oracle_aurc(w),
            "risk_at_coverage": risk_at(coverage, risk),
        })

    n = ent.shape[0]
    g = torch.Generator().manual_seed(seed)
    boots = torch.tensor([mean_auroc(torch.randint(0, n, (n,), generator=g))
                          for _ in range(n_boot)], dtype=torch.float64)
    boots = boots[~torch.isnan(boots)]

    def mean(key):
        return sum(r[key] for r in per_seed) / len(per_seed)

    return {
        "seeds": list(seeds),
        "n_items": n,
        "mean_entropy_correct": mean("mean_entropy_correct"),
        "mean_entropy_wrong": mean("mean_entropy_wrong"),
        "auroc": mean("auroc"),
        "auroc_ci": ([torch.quantile(boots, alpha / 2).item(),
                      torch.quantile(boots, 1 - alpha / 2).item()]
                     if boots.numel() else [float("nan"), float("nan")]),
        "aurc": mean("aurc"),
        "random_aurc": mean("random_aurc"),
        "oracle_aurc": mean("oracle_aurc"),
        "coverage_grid": list(COVERAGE_GRID),
        "risk_at_coverage": [sum(r["risk_at_coverage"][i] for r in per_seed) / len(per_seed)
                             for i in range(len(COVERAGE_GRID))],
        "per_seed": per_seed,
    }


def ci_excludes_chance(result):
    """True when the AUROC CI lies wholly above or wholly below 0.5."""

    lo, hi = result["auroc_ci"]

    return lo > 0.5 or hi < 0.5
