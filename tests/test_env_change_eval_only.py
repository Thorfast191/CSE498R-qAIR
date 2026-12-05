"""
Recorded environment change (2026-12-05): Colab moved to torch
2.14.1+cu130 while requirements.txt pins the Tier 0 build 2.11.0+cu130.
Evaluation and sampling run on the installed torch and record it;
training still refuses; Tier 0 checkpoints that do not reproduce stop the
input ablation.

    python -m pytest tests/test_env_change_eval_only.py
"""

import json
import os
import sys

import pytest

from tests.test_checkpoint_provenance import REPO_ROOT
from training.environment import (
    EnvironmentMismatchError, check_pins, evaluation_environment, pin_mismatches,
)

sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import input_ablation_runs  # noqa: E402

NOTEBOOK = os.path.join(REPO_ROOT, "notebooks", "cse498r_step7_baseline.ipynb")


def requirements(tmp_path, text):
    path = tmp_path / "requirements.txt"
    path.write_text(text)
    return str(path)


# ---------------------------------------------------------------------------
# training/environment.py
# ---------------------------------------------------------------------------

def test_evaluation_environment_records_and_never_raises(tmp_path, capsys):
    path = requirements(tmp_path, "torch==0.0.1+cu999\n")

    env = evaluation_environment(path)

    assert env["env_change"] is True
    assert [m["package"] for m in env["pin_mismatches"]] == ["torch"]
    assert env["pin_mismatches"][0]["pinned"] == "0.0.1+cu999"
    for key in ("torch", "cuda", "gpu", "packages_sha256"):
        assert key in env
    assert "[ENV CHANGE]" in capsys.readouterr().out


def test_evaluation_environment_quiet_when_pins_match(tmp_path, capsys):
    env = evaluation_environment(requirements(tmp_path, "plotly==0.0.1\n"))

    assert env["env_change"] is False and env["pin_mismatches"] == []
    assert "[ENV CHANGE]" not in capsys.readouterr().out


def test_training_still_refuses_the_same_mismatch(tmp_path):
    path = requirements(tmp_path, "torch==0.0.1+cu999\n")

    assert pin_mismatches(path)
    with pytest.raises(EnvironmentMismatchError, match="torch: pinned 0.0.1"):
        check_pins(path=path)


# ---------------------------------------------------------------------------
# scripts/input_ablation_runs.py: MISMATCH stops after the report is written
# ---------------------------------------------------------------------------

def fake_report(logged):
    return {"split": "validation", "environment": {}, "per_item": {}, "arms": {
        "F0_full_with_llm_prior": {"checkpoints": {
            "0": {"intact_acc": 0.5, "logged_best_acc": 0.5, "n": 570},
            "1": {"intact_acc": 0.5, "logged_best_acc": logged, "n": 570},
        }}}}


def test_mismatched_checkpoints():
    assert input_ablation_runs.mismatched_checkpoints(fake_report(0.5)) == []
    assert input_ablation_runs.mismatched_checkpoints(fake_report(0.51)) == [
        "F0_full_with_llm_prior seed 1: intact 0.5000, logged 0.51"]
    assert input_ablation_runs.mismatched_checkpoints(fake_report(None))


def test_mismatch_stops_after_writing_the_report(tmp_path, monkeypatch):
    monkeypatch.setattr(input_ablation_runs, "resolve_device", lambda: "cpu")
    monkeypatch.setattr(input_ablation_runs, "run_all",
                        lambda *a, **k: (fake_report(0.51), "table"))
    out = tmp_path / "r.json"

    with pytest.raises(SystemExit) as stop:
        input_ablation_runs.main(["--ckpt-dir", "d", "--cache-dir", "c", "--out", str(out)])

    assert "do not reproduce" in str(stop.value.code)
    assert json.loads(out.read_text())["arms"]


def test_reproducing_checkpoints_exit_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(input_ablation_runs, "resolve_device", lambda: "cpu")
    monkeypatch.setattr(input_ablation_runs, "run_all",
                        lambda *a, **k: (fake_report(0.5), "table"))

    input_ablation_runs.main(["--ckpt-dir", "d", "--cache-dir", "c",
                              "--out", str(tmp_path / "r.json")])


# ---------------------------------------------------------------------------
# Step 7 notebook: the override is explicit and training stays blocked
# ---------------------------------------------------------------------------

def notebook_cells():
    with open(NOTEBOOK, encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def test_override_defaults_off_and_is_recorded():
    code = notebook_cells()
    settings = next(c for c in code if "PINNED_COMMIT =" in c)
    install = next(c for c in code if "torch_pin" in c)

    assert "EVAL_ONLY_TORCH_OVERRIDE = False" in settings
    assert "if not EVAL_ONLY_TORCH_OVERRIDE:" in install
    assert "env_change.json" in install and "[ENV CHANGE]" in install


def test_training_and_baseline_cells_refuse_an_env_change():
    code = notebook_cells()
    train = next(c for c in code if '"train", "--session"' in c)
    baselines = next(c for c in code if '"baselines", "--cache-dir"' in c)

    for cell in (train, baselines):
        assert cell.startswith('if globals().get("ENV_CHANGE"):\n    raise RuntimeError')
