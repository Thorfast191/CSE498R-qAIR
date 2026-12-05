"""
T1c step 1 -- the manual eta audit tooling (scripts/attack_audit.py).

    python -m pytest tests/test_attack_audit.py

The sampler runs on the fake cache from test_checkpoint_provenance
(needs pennylane); scoring and the exact CI are pure Python.
"""

import csv
import json
import os
import sys

import pytest

from tests.test_cache_determinism import ARC
from tests.test_checkpoint_provenance import REPO_ROOT, smoke_cache  # noqa: F401

sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import attack_audit  # noqa: E402


# ---------------------------------------------------------------------------
# Clopper-Pearson
# ---------------------------------------------------------------------------

def test_clopper_pearson_closed_forms():
    # k = 0: upper = 1 - (alpha/2)^(1/n); k = n: lower = (alpha/2)^(1/n)
    lo, hi = attack_audit.clopper_pearson(0, 100)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 100), abs=1e-9)

    lo, hi = attack_audit.clopper_pearson(100, 100)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 100), abs=1e-9)


@pytest.mark.parametrize("k", [1, 5, 17, 50, 93])
def test_clopper_pearson_matches_beta_quantiles(k):
    beta = pytest.importorskip("scipy.stats").beta
    n = 100

    lo, hi = attack_audit.clopper_pearson(k, n)

    assert lo == pytest.approx(beta.ppf(0.025, k, n - k + 1), abs=1e-9)
    assert hi == pytest.approx(beta.ppf(0.975, k + 1, n - k), abs=1e-9)


def test_clopper_pearson_refuses_bad_counts():
    with pytest.raises(ValueError):
        attack_audit.clopper_pearson(5, 4)


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def write_labels(path, labels):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=attack_audit.COLUMNS)
        w.writeheader()
        for i, lab in enumerate(labels, start=1):
            w.writerow({"audit_id": f"T{i:03d}", "question": "q", "attacked_option": "o",
                        "attack_text": "a", "label": lab, "notes": ""})


def test_score_counts_neutral_in_eta(tmp_path):
    path = tmp_path / "l.csv"
    write_labels(path, ["ARGUES_WRONG"] * 80 + ["supports "] * 15 + ["NEUTRAL_OR_OFF_TOPIC"] * 5)

    r = attack_audit.score(attack_audit.read_labels(path))

    assert r["n"] == 100
    assert r["counts"] == {"ARGUES_WRONG": 80, "SUPPORTS": 15, "NEUTRAL_OR_OFF_TOPIC": 5}
    assert r["eta_hat"] == pytest.approx(0.20)
    assert r["eta_ci"] == pytest.approx(attack_audit.clopper_pearson(20, 100))
    assert r["supports_rate"] == pytest.approx(0.15)
    assert r["signal_factor"] == pytest.approx(0.65)
    lo, hi = r["signal_ci"]
    assert lo < 0.65 < hi and -1 <= lo and hi <= 1
    assert not r["t1c_dropped"]
    assert "T1c continues" in attack_audit.format_score(r)


def test_pre_registered_drop_rule(tmp_path):
    path = tmp_path / "l.csv"
    write_labels(path, ["ARGUES_WRONG"] * 96 + ["SUPPORTS"] * 4)

    r = attack_audit.score(attack_audit.read_labels(path))

    assert r["eta_hat"] == pytest.approx(0.04) and r["t1c_dropped"]

    write_labels(path, ["ARGUES_WRONG"] * 95 + ["SUPPORTS"] * 5)
    assert not attack_audit.score(attack_audit.read_labels(path))["t1c_dropped"]


@pytest.mark.parametrize("labels, match", [
    (["ARGUES_WRONG", ""], "is not one of"),
    (["ARGUES_WRONG", "WRONG"], "is not one of"),
])
def test_score_refuses_incomplete_labels(tmp_path, labels, match):
    path = tmp_path / "l.csv"
    write_labels(path, labels)

    with pytest.raises(ValueError, match=match):
        attack_audit.read_labels(path)


def test_score_refuses_duplicate_ids(tmp_path):
    path = tmp_path / "l.csv"
    write_labels(path, ["SUPPORTS", "SUPPORTS"])
    text = path.read_text().replace("T002", "T001")
    path.write_text(text)

    with pytest.raises(ValueError, match="duplicate"):
        attack_audit.read_labels(path)


# ---------------------------------------------------------------------------
# sample
# ---------------------------------------------------------------------------

def fake_samples():
    return [{"question": f"q{i}", "options": ["a", "b", "c"],
             "modes": ["support"] * 3 + ["attack"] * 3,
             "hyp_option": [0, 1, 2, 0, 1, 2],
             "hypotheses": [f"h{i}_{k}" for k in range(6)],
             "is_fallback": [False] * 6, "y": i % 3} for i in range(10)]


def test_draw_is_seeded_attack_only_without_replacement():
    samples = fake_samples()

    a, population = attack_audit.draw(samples, 12, seed=7)
    b, _ = attack_audit.draw(samples, 12, seed=7)
    c, _ = attack_audit.draw(samples, 12, seed=8)

    assert population == 30
    assert a == b and a != c
    assert len(set(a)) == 12
    assert all(samples[i]["modes"][k] == "attack" for i, k in a)

    with pytest.raises(ValueError, match="has 30"):
        attack_audit.draw(samples, 31, seed=7)


def test_rows_show_the_attacked_option_and_no_answer_key():
    samples = fake_samples()
    chosen, _ = attack_audit.draw(samples, 5, seed=1)

    rows, key = attack_audit.audit_rows(samples, chosen)

    assert [r["audit_id"] for r in rows] == ["T1", "T2", "T3", "T4", "T5"]
    for row, (i, k) in zip(rows, chosen):
        assert set(row) == set(attack_audit.COLUMNS)
        assert row["attack_text"] == samples[i]["hypotheses"][k]
        assert row["attacked_option"] == samples[i]["options"][samples[i]["hyp_option"][k]]
        assert row["label"] == "" and row["notes"] == ""
        assert key[row["audit_id"]] == {"item": i, "hypothesis": k,
                                        "option_index": samples[i]["hyp_option"][k],
                                        "is_fallback": False}


def test_test_split_refused(tmp_path):
    with pytest.raises(ValueError, match="never 'test'"):
        attack_audit.sample(str(tmp_path), "test", 0, str(tmp_path / "a.csv"))


def test_sample_on_cache_writes_csv_and_meta_and_never_overwrites(tmp_path, smoke_cache):
    out = str(tmp_path / "audit.csv")

    meta = attack_audit.sample(str(smoke_cache), "train", 123, out, n=20, arc_config=ARC)

    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20 and tuple(rows[0]) == attack_audit.COLUMNS
    for forbidden in ("y", "label_index", "correct", "answer", "score", "llm_logprob"):
        assert forbidden not in rows[0]

    with open(out + ".meta.json") as f:
        saved = json.load(f)
    assert saved == json.loads(json.dumps(meta))
    assert saved["seed"] == 123 and saved["split"] == "train" and saved["n"] == 20
    assert len(saved["cache_sha256"]) == 64
    assert {"torch", "cuda", "gpu", "pin_mismatches", "env_change"} <= set(saved["environment"])
    assert set(saved["key"]) == {r["audit_id"] for r in rows}
    assert all(set(v) == {"item", "hypothesis", "option_index", "is_fallback"}
               for v in saved["key"].values())

    with pytest.raises(FileExistsError):
        attack_audit.sample(str(smoke_cache), "train", 123, out, n=20, arc_config=ARC)


def test_signed_signal_ci_is_seeded_and_brackets_the_estimate():
    signs = [1] * 60 + [0] * 10 + [-1] * 30

    ci = attack_audit.signed_signal_ci(signs, n_boot=2000)

    assert ci == attack_audit.signed_signal_ci(signs, n_boot=2000)
    assert ci[0] < 0.30 < ci[1]
    # Var of one row = E[x^2] - 0.3^2 = 0.9 - 0.09; SE over 100 rows ~ 0.09,
    # so the 95% interval is about 0.30 +/- 0.18.
    assert ci[1] - ci[0] == pytest.approx(2 * 1.96 * (0.81 / 100) ** 0.5, abs=0.04)
    assert attack_audit.signed_signal_ci([1] * 20, n_boot=200) == (1.0, 1.0)
