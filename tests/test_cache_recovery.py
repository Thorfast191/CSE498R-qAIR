"""
E15 -- the canonical train and test cache files went missing on Drive:
validation-only verification for evaluation, the rebuild comparison
(EXACT / SAME_TEXT / DIFFERENT), exact-only restore, and the backup rule.

    python -m pytest tests/test_cache_recovery.py

Uses the fake cache from test_checkpoint_provenance (needs pennylane).
"""

import json
import os
import shutil
import sys

import pytest
import torch

from config import cache_filename
from tests.test_cache_determinism import ARC
from tests.test_checkpoint_provenance import REPO_ROOT, smoke_cache  # noqa: F401
from tests.test_step7_runs import canonical  # noqa: F401  (fixture)
from training.dataset import safe_load_cache
from training.manifest import file_sha256

sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import cache_recovery  # noqa: E402
import step7_runs  # noqa: E402

NOTEBOOK = os.path.join(REPO_ROOT, "notebooks", "cse498r_step7_baseline.ipynb")
SPLIT = "train"


# ---------------------------------------------------------------------------
# verify-cache on the splits an evaluation reads
# ---------------------------------------------------------------------------

def test_validation_only_check_passes_with_train_and_test_missing(canonical, tmp_path, capsys):
    cache_dir, manifest = canonical
    for split in ("train", "test"):
        os.remove(os.path.join(cache_dir, cache_filename(split, step7_runs.ARC_CONFIG)))

    with pytest.raises(step7_runs.Step7Error, match="train: .* does not exist"):
        step7_runs.verify_cache(cache_dir, manifest)

    record = tmp_path / "check.json"
    step7_runs.main(["verify-cache", "--cache-dir", cache_dir, "--manifest", manifest,
                     "--splits", "validation", "--record", str(record)])

    saved = json.loads(record.read_text())
    assert list(saved["verified"]) == ["validation"]
    assert saved["not_verified"] == {"train": "file missing", "test": "file missing"}
    out = capsys.readouterr().out
    assert "[CACHE OK] validation" in out and "[CACHE NOT VERIFIED] train" in out


def test_train_only_check_stops_while_train_is_missing(canonical):
    cache_dir, manifest = canonical
    os.remove(os.path.join(cache_dir, cache_filename("train", step7_runs.ARC_CONFIG)))

    with pytest.raises(step7_runs.Step7Error, match="train: .* does not exist"):
        step7_runs.verify_cache(cache_dir, manifest, splits=["train"])
    assert step7_runs.verify_cache(cache_dir, manifest, splits=["test"])


def test_present_but_unrequested_split_is_reported_as_not_checked(canonical):
    cache_dir, _ = canonical

    assert step7_runs.unverified_splits(cache_dir, ["validation"]) == {
        "train": "present, not checked", "test": "present, not checked"}


def test_unknown_split_refused(canonical):
    with pytest.raises(step7_runs.Step7Error, match="unknown"):
        step7_runs.verify_cache(*canonical, splits=["dev"])


# ---------------------------------------------------------------------------
# compare / restore
# ---------------------------------------------------------------------------

def source(cache_dir, split=SPLIT):
    return os.path.join(str(cache_dir), cache_filename(split, ARC))


def manifest_for(cache_dir, tmp_path, split=SPLIT):
    path = source(cache_dir, split)
    data = safe_load_cache(path)
    manifest = {"caches": {split: {
        "path": f"/content/drive/x/{os.path.basename(path)}",
        "file_sha256": file_sha256(path),
        "hypotheses_sha256": data["hypotheses_sha256"],
        "generation": data["provenance"],
    }}}
    out = tmp_path / "manifest.json"
    out.write_text(json.dumps(manifest))
    return str(out), manifest


def rebuilt(cache_dir, tmp_path, change=None, split=SPLIT):
    """A rebuild directory holding the split, optionally changed by change(data)."""

    d = tmp_path / "rebuild"
    d.mkdir(exist_ok=True)
    dst = os.path.join(str(d), cache_filename(split, ARC))
    if change is None:
        shutil.copy2(source(cache_dir, split), dst)
    else:
        data = safe_load_cache(source(cache_dir, split))
        change(data)
        torch.save(data, dst)
    return str(d)


def other_torch(data):
    data["provenance"]["segments"][-1]["torch_version"] = "2.14.1+cu130"


def other_text(data):
    data["samples"][0]["hypotheses"][0] = "a different hypothesis text"
    data["hypotheses_sha256"] = "0" * 64


def test_exact_rebuild(smoke_cache, tmp_path):
    _, manifest = manifest_for(smoke_cache, tmp_path)

    r = cache_recovery.compare_split(SPLIT, rebuilt(smoke_cache, tmp_path), manifest,
                                     canonical_dir=str(smoke_cache), arc_config=ARC)

    assert r["verdict"] == "EXACT" and "tensor_comparison" not in r


def test_other_torch_same_text_is_not_exact(smoke_cache, tmp_path):
    _, manifest = manifest_for(smoke_cache, tmp_path)

    r = cache_recovery.compare_split(SPLIT, rebuilt(smoke_cache, tmp_path, other_torch),
                                     manifest, canonical_dir=str(smoke_cache), arc_config=ARC)

    assert r["verdict"] == "SAME_TEXT"
    assert r["rebuilt_segments"][-1]["torch_version"] == "2.14.1+cu130"
    t = r["tensor_comparison"]
    assert t["comparable"] and t["items_with_different_hypotheses"] == 0
    assert all(v == 0.0 for v in t["max_abs_diff"].values() if v is not None)


def test_different_text(smoke_cache, tmp_path):
    _, manifest = manifest_for(smoke_cache, tmp_path)

    r = cache_recovery.compare_split(SPLIT, rebuilt(smoke_cache, tmp_path, other_text),
                                     manifest, canonical_dir=str(smoke_cache), arc_config=ARC)

    assert r["verdict"] == "DIFFERENT"
    assert r["tensor_comparison"]["items_with_different_hypotheses"] == 1


def test_compare_cli_exits_nonzero_unless_exact(smoke_cache, tmp_path):
    assert ARC == cache_recovery.ARC_CONFIG   # the CLI's dataset
    manifest_path, _ = manifest_for(smoke_cache, tmp_path)
    out = tmp_path / "compare.json"
    args = ["compare", "--manifest", manifest_path, "--splits", SPLIT, "--out", str(out)]

    cache_recovery.main(args + ["--rebuild-dir", rebuilt(smoke_cache, tmp_path)])
    assert json.loads(out.read_text())["results"][0]["verdict"] == "EXACT"

    with pytest.raises(SystemExit):
        cache_recovery.main(args + ["--rebuild-dir",
                                    rebuilt(smoke_cache, tmp_path, other_torch)])
    assert json.loads(out.read_text())["results"][0]["verdict"] == "SAME_TEXT"


def write_compare(tmp_path, results):
    path = tmp_path / "compare.json"
    path.write_text(json.dumps({"results": results}))
    return str(path)


def test_restore_only_exact_and_never_overwrites(smoke_cache, tmp_path):
    _, manifest = manifest_for(smoke_cache, tmp_path)
    rebuild = rebuilt(smoke_cache, tmp_path)
    target = tmp_path / "canonical"
    target.mkdir()

    r = cache_recovery.compare_split(SPLIT, rebuild, manifest, arc_config=ARC)
    not_exact = write_compare(tmp_path, [dict(r, verdict="SAME_TEXT")])
    with pytest.raises(cache_recovery.RecoveryError, match="not EXACT"):
        cache_recovery.restore(rebuild, str(target), not_exact, arc_config=ARC)
    assert not os.listdir(target)

    exact = write_compare(tmp_path, [r])
    copied = cache_recovery.restore(rebuild, str(target), exact, arc_config=ARC)
    assert file_sha256(copied[0]) == manifest["caches"][SPLIT]["file_sha256"]

    with pytest.raises(cache_recovery.RecoveryError, match="never overwrites"):
        cache_recovery.restore(rebuild, str(target), exact, arc_config=ARC)


# ---------------------------------------------------------------------------
# backup
# ---------------------------------------------------------------------------

def test_backup_copies_hashes_and_reports_missing(smoke_cache, tmp_path):
    manifest_path, manifest = manifest_for(smoke_cache, tmp_path)
    manifest["caches"]["test"] = {"path": "/x/arc_easy_test.pt", "file_sha256": "f" * 64}
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)
    dest = str(tmp_path / "backup")

    record = cache_recovery.backup(str(smoke_cache), dest, manifest_path)

    names = {e["file"] for e in record["files"]}
    assert cache_filename(SPLIT, ARC) in names
    assert cache_filename(SPLIT, ARC) + ".header.json" in names
    for e in record["files"]:
        assert file_sha256(os.path.join(dest, e["file"])) == e["sha256"]
    train = next(e for e in record["files"] if e["file"] == cache_filename(SPLIT, ARC))
    assert train["matches_manifest"] is True
    assert record["missing_from_source"] == ["arc_easy_test.pt"]

    assert cache_recovery.backup(str(smoke_cache), dest, manifest_path)["files"]


def test_backup_never_overwrites_a_different_file(smoke_cache, tmp_path):
    dest = tmp_path / "backup"
    dest.mkdir()
    (dest / cache_filename(SPLIT, ARC)).write_bytes(b"something else")

    with pytest.raises(cache_recovery.RecoveryError, match="never overwrites"):
        cache_recovery.backup(str(smoke_cache), str(dest))


# ---------------------------------------------------------------------------
# Step 7 notebook
# ---------------------------------------------------------------------------

def code_cells():
    with open(NOTEBOOK, encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def test_cell9_verifies_validation_only_and_records_it():
    cell = next(c for c in code_cells() if "input_ablation_runs.py" in c)

    assert '"--splits", "validation"' in cell and '"--record"' in cell


def test_cell10_blocked_on_missing_train_and_never_switches_split():
    cell = next(c for c in code_cells() if '"scripts/attack_audit.py", "sample"' in c)

    assert "arc_easy_train.pt" in cell and '"--splits", "train"' in cell
    assert '"--split", "train"' in cell and '"--split", "validation"' not in cell


def test_recovery_cell_gated_and_never_writes_the_canonical_folder():
    cell = next(c for c in code_cells() if "CACHE_RECOVERY_APPROVED" in c)

    assert "CACHE_RECOVERY_APPROVED = False" in cell
    assert 'BUILD_COMMIT = "44fc12a"' in cell
    assert cell.index('"--splits", "validation"') < cell.index('"--splits", "train"]')
    assert '"--cache-dir", REBUILD' in cell and '"--cache-dir", CACHE,' not in cell.split(
        "restore")[0]


def test_backup_cell_exists():
    assert any('"scripts/cache_recovery.py", "backup"' in c for c in code_cells())
