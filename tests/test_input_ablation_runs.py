"""
Tier 0 input ablation and error-prediction diagnostic
(scripts/input_ablation_runs.py, evaluation/uncertainty.py).

    python -m pytest tests/test_input_ablation_runs.py

The statistics are checked on hand-computed cases; the driver runs on a
real model on CPU with the fake cache from test_checkpoint_provenance
(needs pennylane).
"""

import json
import math
import os
import sys

import pytest
import torch

from evaluation.uncertainty import (
    auroc, aurc, ci_excludes_chance, error_prediction, masked_entropy, oracle_aurc,
    risk_coverage,
)
from tests.test_cache_determinism import ARC
from tests.test_checkpoint_provenance import REPO_ROOT, smoke_cache  # noqa: F401

sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import input_ablation_runs  # noqa: E402


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def test_auroc_perfect_inverse_and_ties():
    wrong = [False, False, True, True]

    assert auroc([0.1, 0.2, 0.8, 0.9], wrong) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], wrong) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], wrong) == 0.5
    # wrong {0.3, 0.6} vs correct {0.3, 0.5}: 0.3 = 0.3 (tie, 1/2), 0.3 < 0.5,
    # 0.6 > 0.3, 0.6 > 0.5 -> (0.5 + 0 + 1 + 1) / 4
    assert auroc([0.3, 0.5, 0.3, 0.6], wrong) == pytest.approx(2.5 / 4)
    assert math.isnan(auroc([0.1, 0.2], [False, False]))


def test_auroc_matches_pairwise_definition():
    g = torch.Generator().manual_seed(1)
    scores = torch.randint(0, 5, (40,), generator=g).float()
    wrong = torch.rand(40, generator=g) < 0.4

    pos, neg = scores[wrong], scores[~wrong]
    pairwise = ((pos[:, None] > neg[None, :]).double()
                + 0.5 * (pos[:, None] == neg[None, :]).double()).mean().item()

    assert auroc(scores, wrong) == pytest.approx(pairwise)


def test_risk_coverage_and_aurc_by_hand():
    # Sorted by score: wrong, correct, wrong, correct
    scores = [0.4, 0.1, 0.3, 0.2]
    wrong = [True, True, False, False]

    coverage, risk = risk_coverage(scores, wrong)

    assert coverage.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == pytest.approx([1.0, 0.5, 1 / 3, 0.5])
    assert aurc(scores, wrong) == pytest.approx((1 + 0.5 + 1 / 3 + 0.5) / 4)
    # Oracle: correct, correct, wrong, wrong -> risks 0, 0, 1/3, 1/2
    assert oracle_aurc(wrong) == pytest.approx((0 + 0 + 1 / 3 + 0.5) / 4)


def test_masked_entropy_ignores_padding():
    probs = torch.tensor([[0.5, 0.5, 0.0], [0.25, 0.25, 0.5]])
    mask = torch.tensor([[True, True, False], [True, True, True]])

    h = masked_entropy(probs, mask)

    assert h[0].item() == pytest.approx(math.log(2))
    assert h[1].item() == pytest.approx(-(2 * 0.25 * math.log(0.25) + 0.5 * math.log(0.5)))


def test_error_prediction_averages_seeds_and_brackets_auroc():
    seeds = [0, 1]
    correct = {0: [1, 1, 0, 0, 1, 0], 1: [1, 0, 0, 1, 1, 0]}
    entropy = {0: [0.1, 0.2, 0.9, 0.8, 0.3, 0.7], 1: [0.1, 0.9, 0.8, 0.2, 0.3, 0.7]}

    r = error_prediction(entropy, correct, seeds, n_boot=200)

    assert r["auroc"] == 1.0
    assert r["per_seed"][0]["n_wrong"] == 3
    assert r["mean_entropy_wrong"] == pytest.approx((0.8 + 0.8) / 2)
    assert r["aurc"] == pytest.approx(r["oracle_aurc"])
    assert r["random_aurc"] == pytest.approx(0.5)
    assert r["auroc_ci"][0] <= r["auroc"] <= r["auroc_ci"][1]
    assert ci_excludes_chance({"auroc_ci": [0.55, 0.7]})
    assert ci_excludes_chance({"auroc_ci": [0.3, 0.45]})
    assert not ci_excludes_chance({"auroc_ci": [0.45, 0.6]})


# ---------------------------------------------------------------------------
# The test split is refused in code
# ---------------------------------------------------------------------------

def test_test_split_refused(tmp_path):
    from evaluation.input_ablation import check_split, load_for_ablation

    with pytest.raises(ValueError, match="never used"):
        check_split("test")
    with pytest.raises(ValueError, match="never used"):
        load_for_ablation("unused.pt", None, "test", str(tmp_path), None, None, "cpu")
    with pytest.raises(ValueError, match="never used"):
        input_ablation_runs.main(["--ckpt-dir", str(tmp_path), "--cache-dir", str(tmp_path),
                                  "--out", str(tmp_path / "r.json"), "--split", "test"])
    with pytest.raises(ValueError, match="validation-only"):
        input_ablation_runs.run_all(str(tmp_path), str(tmp_path), "cpu", split="train")


def test_q_corruption_registered():
    from evaluation.input_ablation import CORRUPTIONS

    x = {"Q": torch.ones(2, 3), "H": torch.ones(2, 4, 3)}
    out = CORRUPTIONS["Q := zeros"](x)

    assert out["Q"].abs().sum() == 0 and out["H"] is x["H"]


def test_missing_checkpoint_raises_before_running(tmp_path):
    with pytest.raises(FileNotFoundError, match="A3_persistent_ARC-Easy_s0_best.pt"):
        input_ablation_runs.run_all(str(tmp_path), str(tmp_path), "cpu")


# ---------------------------------------------------------------------------
# Real checkpoints, CPU
# ---------------------------------------------------------------------------

def test_driver_on_trained_arm(tmp_path, smoke_cache, monkeypatch):
    from training.ablations import run_ablation_suite

    monkeypatch.setattr(input_ablation_runs, "resolve_device", lambda: "cpu")

    ckpt_dir = tmp_path / "ckpt"
    seeds = [0, 1]
    run_ablation_suite(
        cache_dir=str(smoke_cache), ckpt_dir=str(ckpt_dir), epochs=2, seeds=seeds,
        with_test=False, arc_config=ARC, configs=["A3_persistent"],
        train_samples=16, val_samples=8,
    )
    for s in seeds:
        if not os.path.exists(input_ablation_runs.checkpoint_path(str(ckpt_dir),
                                                                  "A3_persistent", s, ARC)):
            pytest.skip("no best checkpoint: validation accuracy stayed 0")

    out = tmp_path / "report.json"
    input_ablation_runs.main(["--ckpt-dir", str(ckpt_dir), "--cache-dir", str(smoke_cache),
                              "--out", str(out), "--arms", "A3_persistent",
                              "--seeds", "0", "1"])

    report = json.loads(out.read_text())
    arm = report["arms"]["A3_persistent"]

    for s in ("0", "1"):
        ck = arm["checkpoints"][s]
        assert ck["n"] == 8
        assert ck["intact_acc"] == ck["logged_best_acc"]
        items = report["per_item"]["A3_persistent"][s]
        assert len(items["collapse_entropy"]) == len(items["answer_entropy"]) == 8
        assert all(h >= 0 for h in items["collapse_entropy"] + items["answer_entropy"])

    intact = arm["corruptions"]["intact"]
    assert intact["delta"] == 0.0 and intact["identical_to_intact"]
    assert set(arm["corruptions"]) >= {"Q := zeros", "H := zeros", "attack := zeros",
                                       "support := zeros", "H rolled across batch"}
    for key in ("collapse_entropy", "answer_entropy"):
        u = arm["uncertainty"][key]
        assert u["n_items"] == 8 and len(u["risk_at_coverage"]) == 10
