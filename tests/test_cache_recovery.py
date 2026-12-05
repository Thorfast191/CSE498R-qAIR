"""
E15 -- the canonical train and test cache files went missing on Drive:
validation-only verification for evaluation, the rebuild comparison
(EXACT / CONTENT_EQUIVALENT / SAME_TEXT / DIFFERENT), restore (exact, or
content-equivalent with a new manifest), the backup rule, and stale build
locks (moved aside, never deleted; they never block a reader).

    python -m pytest tests/test_cache_recovery.py

Uses the fake cache from test_checkpoint_provenance (needs pennylane).
"""

import json
import os
import shutil
import sys
import time

import pytest
import torch

from config import cache_filename
from tests.test_cache_determinism import ARC
from tests.test_checkpoint_provenance import REPO_ROOT, smoke_cache  # noqa: F401
from tests.test_step7_runs import canonical  # noqa: F401  (fixture)
from training.dataset import QAIRDataset, header_path, hypotheses_sha256, safe_load_cache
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
    data["hypotheses_sha256"] = hypotheses_sha256(data["samples"])


def test_exact_rebuild(smoke_cache, tmp_path):
    _, manifest = manifest_for(smoke_cache, tmp_path)

    r = cache_recovery.compare_split(SPLIT, rebuilt(smoke_cache, tmp_path), manifest,
                                     canonical_dir=str(smoke_cache), arc_config=ARC)

    assert r["verdict"] == "EXACT" and "tensor_comparison" not in r


def test_other_torch_same_content_is_content_equivalent(smoke_cache, tmp_path):
    _, manifest = manifest_for(smoke_cache, tmp_path)

    r = cache_recovery.compare_split(SPLIT, rebuilt(smoke_cache, tmp_path, other_torch),
                                     manifest, canonical_dir=str(smoke_cache), arc_config=ARC)

    assert r["verdict"] == "CONTENT_EQUIVALENT"
    assert r["rebuilt_segments"][-1]["torch_version"] == "2.14.1+cu130"
    t = r["tensor_comparison"]
    n = t["n_rebuilt"]
    assert t["comparable"] and t["items_with_identical_text"] == n
    assert t["items_with_identical_structure"] == n
    assert all(v == 0.0 for v in t["max_abs_diff"].values())
    assert set(t["max_abs_diff"]) == {"H", "O", "Q", "llm_logprob"}
    m = t["margin_statistic"]
    assert m["items_same_correctness"] == n and m["rebuilt_correct"] == m["canonical_correct"]


def test_without_the_canonical_file_same_text_is_all_that_can_be_shown(smoke_cache, tmp_path):
    _, manifest = manifest_for(smoke_cache, tmp_path)

    r = cache_recovery.compare_split(SPLIT, rebuilt(smoke_cache, tmp_path, other_torch),
                                     manifest, canonical_dir=None, arc_config=ARC)

    assert r["verdict"] == "SAME_TEXT" and "tensor_comparison" not in r
    assert "only the text hash" in cache_recovery.format_compare([r])


def nudge(field, eps):
    def change(data):
        other_torch(data)
        data["samples"][0][field] = data["samples"][0][field] + eps
    return change


@pytest.mark.parametrize("field", ["H", "O", "Q", "llm_logprob"])
def test_tensor_tolerance_is_1e_5(smoke_cache, tmp_path, field):
    _, manifest = manifest_for(smoke_cache, tmp_path)
    canonical_dir = str(smoke_cache)

    small = cache_recovery.compare_split(
        SPLIT, rebuilt(smoke_cache, tmp_path, nudge(field, 2e-6)), manifest,
        canonical_dir=canonical_dir, arc_config=ARC)
    assert small["verdict"] == "CONTENT_EQUIVALENT"

    large = cache_recovery.compare_split(
        SPLIT, rebuilt(smoke_cache, tmp_path, nudge(field, 1e-3)), manifest,
        canonical_dir=canonical_dir, arc_config=ARC)
    t = large["tensor_comparison"]
    assert large["verdict"] == "SAME_TEXT" and not t["tensors_within_tolerance"]
    assert t["max_abs_diff"][field] == pytest.approx(1e-3, rel=1e-2)
    assert "EXCEEDED" in cache_recovery.format_compare([large])


def test_changed_margin_correctness_is_not_equivalent(smoke_cache, tmp_path):
    _, manifest = manifest_for(smoke_cache, tmp_path)

    def flip(data):
        other_torch(data)
        s0 = data["samples"][0]
        s0["polarity"] = -s0["polarity"]

    r = cache_recovery.compare_split(SPLIT, rebuilt(smoke_cache, tmp_path, flip), manifest,
                                     canonical_dir=str(smoke_cache), arc_config=ARC)

    assert r["verdict"] == "SAME_TEXT"
    assert r["tensor_comparison"]["items_with_identical_structure"] == \
        r["tensor_comparison"]["n_rebuilt"] - 1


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

    with pytest.raises(SystemExit):
        cache_recovery.main(args + ["--canonical-dir", str(smoke_cache), "--rebuild-dir",
                                    rebuilt(smoke_cache, tmp_path, other_torch)])
    assert json.loads(out.read_text())["results"][0]["verdict"] == "CONTENT_EQUIVALENT"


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
    with pytest.raises(cache_recovery.RecoveryError, match=r"refusing to restore \(exact\)"):
        cache_recovery.restore(rebuild, str(target), not_exact, arc_config=ARC)
    assert not os.listdir(target)

    exact = write_compare(tmp_path, [r])
    copied = cache_recovery.restore(rebuild, str(target), exact, arc_config=ARC)
    assert file_sha256(copied[0]) == manifest["caches"][SPLIT]["file_sha256"]

    with pytest.raises(cache_recovery.RecoveryError, match="never overwrites"):
        cache_recovery.restore(rebuild, str(target), exact, arc_config=ARC)


def test_content_equivalent_restore_needs_the_flag_and_writes_a_new_manifest(
        smoke_cache, tmp_path):
    manifest_path, manifest = manifest_for(smoke_cache, tmp_path)
    rebuild = rebuilt(smoke_cache, tmp_path, other_torch)
    r = cache_recovery.compare_split(SPLIT, rebuild, manifest, canonical_dir=str(smoke_cache),
                                     arc_config=ARC)
    assert r["verdict"] == "CONTENT_EQUIVALENT"
    record = write_compare(tmp_path, [r])
    target = tmp_path / "canonical"
    target.mkdir()
    new_manifest = str(tmp_path / "runs" / "cache_manifest_e15.json")

    with pytest.raises(cache_recovery.RecoveryError, match=r"refusing to restore \(exact\)"):
        cache_recovery.restore(rebuild, str(target), record, arc_config=ARC)
    with pytest.raises(cache_recovery.RecoveryError, match="--new-manifest"):
        cache_recovery.restore(rebuild, str(target), record, arc_config=ARC,
                               accept="content-equivalent")
    assert not os.listdir(target)

    copied = cache_recovery.restore(rebuild, str(target), record, arc_config=ARC,
                                    accept="content-equivalent", new_manifest=new_manifest,
                                    canonical_manifest=manifest_path)

    saved = json.loads(open(new_manifest).read())
    entry = saved["caches"][SPLIT]
    assert entry["file_sha256"] == file_sha256(copied[0]) == r["file_sha256"]
    assert entry["canonical_file_sha256"] == manifest["caches"][SPLIT]["file_sha256"]
    assert entry["verdict"] == "CONTENT_EQUIVALENT"
    assert saved["reference_manifest"] == manifest_path
    assert saved["reference_manifest_sha256"] == file_sha256(manifest_path)
    assert json.loads(open(manifest_path).read()) == manifest     # reference untouched

    with pytest.raises(cache_recovery.RecoveryError, match="never overwrites"):
        cache_recovery.restore(rebuild, str(target), record, arc_config=ARC,
                               accept="content-equivalent", new_manifest=new_manifest,
                               canonical_manifest=manifest_path)


def test_content_equivalent_restore_refuses_same_text(smoke_cache, tmp_path):
    manifest_path, manifest = manifest_for(smoke_cache, tmp_path)
    rebuild = rebuilt(smoke_cache, tmp_path, other_torch)
    r = cache_recovery.compare_split(SPLIT, rebuild, manifest, arc_config=ARC)   # no canonical
    target = tmp_path / "canonical"
    target.mkdir()

    with pytest.raises(cache_recovery.RecoveryError, match="SAME_TEXT"):
        cache_recovery.restore(rebuild, str(target), write_compare(tmp_path, [r]),
                               arc_config=ARC, accept="content-equivalent",
                               new_manifest=str(tmp_path / "m.json"),
                               canonical_manifest=manifest_path)
    assert not os.listdir(target)


def test_stored_text_hash_must_match_the_samples(smoke_cache, tmp_path):
    _, manifest = manifest_for(smoke_cache, tmp_path)

    def lie(data):
        data["samples"][0]["hypotheses"][0] = "changed"     # stored hash left as it was

    with pytest.raises(cache_recovery.RecoveryError, match="stores text hash"):
        cache_recovery.compare_split(SPLIT, rebuilt(smoke_cache, tmp_path, lie), manifest,
                                     arc_config=ARC)


# ---------------------------------------------------------------------------
# PD-18: train/test restored on the text hash, after a CONTENT_EQUIVALENT probe
# ---------------------------------------------------------------------------

@pytest.fixture
def e15(smoke_cache, tmp_path, monkeypatch):
    """
    The E15 situation on the fake cache: a canonical folder that holds
    validation and the header of train but not train itself; a manifest of
    both; a rebuild (other torch) of both; the validation probe record.
    """

    canonical_dir = tmp_path / "canonical"
    canonical_dir.mkdir()
    manifest = {"caches": {}}
    for split in ("train", "validation"):
        path = source(smoke_cache, split)
        manifest["caches"][split] = {
            "path": f"/content/drive/x/{os.path.basename(path)}",
            "file_sha256": file_sha256(path),
            "hypotheses_sha256": safe_load_cache(path)["hypotheses_sha256"]}
    shutil.copy2(source(smoke_cache, "validation"), canonical_dir)
    shutil.copy2(header_path(source(smoke_cache, "validation")), canonical_dir)
    shutil.copy2(header_path(source(smoke_cache, "train")), canonical_dir)
    manifest_path = tmp_path / "runs" / "cache_manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text(json.dumps(manifest))

    rebuild = tmp_path / "rebuild"
    rebuild.mkdir()
    for split in ("train", "validation"):
        data = safe_load_cache(source(smoke_cache, split))
        other_torch(data)
        dst = os.path.join(str(rebuild), cache_filename(split, ARC))
        torch.save(data, dst)
        with open(header_path(dst), "w") as f:
            json.dump({"rebuilt": True, "torch": "2.14.1+cu130"}, f)

    probe = cache_recovery.compare_split("validation", str(rebuild), manifest,
                                         canonical_dir=str(canonical_dir), arc_config=ARC)
    assert probe["verdict"] == "CONTENT_EQUIVALENT"
    probe_path = tmp_path / "compare_validation.json"
    probe_path.write_text(json.dumps({"results": [probe]}))

    train = cache_recovery.compare_split("train", str(rebuild), manifest,
                                         canonical_dir=str(canonical_dir), arc_config=ARC)
    assert train["verdict"] == "SAME_TEXT"
    compare_path = tmp_path / "compare_train_test.json"
    compare_path.write_text(json.dumps({"results": [train]}))

    monkeypatch.setattr(step7_runs, "CANONICAL_SHA256_PREFIX",
                        {s: c["file_sha256"][:16] for s, c in manifest["caches"].items()})
    return {"canonical": str(canonical_dir), "manifest": str(manifest_path),
            "rebuild": str(rebuild), "probe": str(probe_path), "compare": str(compare_path),
            "new_manifest": str(tmp_path / "runs" / "cache_manifest_e15_restored.json"),
            "manifest_data": manifest}


def text_match(e, **kw):
    args = dict(arc_config=ARC, accept="text-match", new_manifest=e["new_manifest"],
                canonical_manifest=e["manifest"], probe=e["probe"])
    args.update(kw)
    return cache_recovery.restore(e["rebuild"], e["canonical"], e["compare"], **args)


def test_pd18_restore_copies_writes_the_manifest_and_verifies_on_content(e15):
    e = e15
    old_header = open(header_path(os.path.join(e["canonical"], cache_filename("train", ARC)))
                      ).read()

    with pytest.raises(cache_recovery.RecoveryError, match=r"refusing to restore \(exact\)"):
        cache_recovery.restore(e["rebuild"], e["canonical"], e["compare"], arc_config=ARC)

    (copied,) = text_match(e)

    saved = json.loads(open(e["new_manifest"]).read())
    assert saved["accept"] == "text-match" and saved["probe"] == e["probe"]
    assert saved["reference_manifest_sha256"] == file_sha256(e["manifest"])
    assert saved["caches"]["validation"]["verdict"] == "CANONICAL"
    train = saved["caches"]["train"]
    assert train["verdict"] == "SAME_TEXT" and train["file_sha256"] == file_sha256(copied)
    assert train["hypotheses_sha256"] == e["manifest_data"]["caches"]["train"][
        "hypotheses_sha256"]
    assert json.loads(open(e["manifest"]).read()) == e["manifest_data"]   # reference untouched

    # The header next to the restored file describes it; the old one is kept aside.
    assert json.loads(open(header_path(copied)).read())["rebuilt"] is True
    assert open(train["original_header_moved_to"]).read() == old_header

    hashes = step7_runs.verify_cache(e["canonical"], e["manifest"],
                                     splits=["train", "validation"],
                                     restored_manifest=e["new_manifest"])
    assert set(hashes) == {"train", "validation"}
    with pytest.raises(step7_runs.Step7Error, match="hashes to"):
        step7_runs.verify_cache(e["canonical"], e["manifest"], splits=["train"])


def test_pd18_refuses_without_a_passing_probe(e15, tmp_path):
    e = e15
    with pytest.raises(cache_recovery.RecoveryError, match="probe"):
        text_match(e, probe=None)
    failed = write_compare(tmp_path, [dict(json.loads(open(e["probe"]).read())["results"][0],
                                           verdict="SAME_TEXT")])
    with pytest.raises(cache_recovery.RecoveryError, match="probe"):
        text_match(e, probe=failed)
    assert not os.path.exists(os.path.join(e["canonical"], cache_filename("train", ARC)))
    assert not os.path.exists(e["new_manifest"])


def test_pd18_one_text_mismatch_copies_nothing(e15, tmp_path):
    e = e15
    (train,) = json.loads(open(e["compare"]).read())["results"]
    other = dict(train, split="test", verdict="DIFFERENT", hypotheses_sha256="0" * 64)
    lying = dict(train, verdict="SAME_TEXT", hypotheses_sha256="1" * 64)

    for results in ([train, other], [lying]):
        with pytest.raises(cache_recovery.RecoveryError, match="nothing copied"):
            cache_recovery.restore(e["rebuild"], e["canonical"],
                                   write_compare(tmp_path, results), arc_config=ARC,
                                   accept="text-match", new_manifest=e["new_manifest"],
                                   canonical_manifest=e["manifest"], probe=e["probe"])
        assert not os.path.exists(os.path.join(e["canonical"], cache_filename("train", ARC)))
        assert not os.path.exists(e["new_manifest"])


def test_restored_check_refuses_a_changed_file_or_another_reference(e15, tmp_path):
    e = e15
    (copied,) = text_match(e)

    other_ref = tmp_path / "other_manifest.json"
    other_ref.write_text(json.dumps(e["manifest_data"]) + " ")
    with pytest.raises(step7_runs.Step7Error, match="does not reference"):
        step7_runs.verify_cache(e["canonical"], str(other_ref), splits=["train"],
                                restored_manifest=e["new_manifest"])

    data = safe_load_cache(copied)
    data["samples"][0]["hypotheses"][0] = "changed"
    torch.save(data, copied)
    saved = json.loads(open(e["new_manifest"]).read())
    saved["caches"]["train"]["file_sha256"] = file_sha256(copied)     # even with the hash fixed
    with open(e["new_manifest"], "w") as f:
        json.dump(saved, f)
    with pytest.raises(step7_runs.Step7Error, match="text hash"):
        step7_runs.verify_cache(e["canonical"], e["manifest"], splits=["train"],
                                restored_manifest=e["new_manifest"])


def test_verify_cache_cli_records_the_restored_manifest(e15, tmp_path):
    e = e15
    text_match(e)
    record = tmp_path / "check.json"

    step7_runs.main(["verify-cache", "--cache-dir", e["canonical"], "--manifest", e["manifest"],
                     "--splits", "train", "validation", "--restored-manifest",
                     e["new_manifest"], "--record", str(record)])

    saved = json.loads(record.read_text())
    assert saved["restored_manifest"] == e["new_manifest"]
    assert set(saved["verified"]) == {"train", "validation"}


def test_backup_checks_against_the_restored_manifest(e15, tmp_path):
    e = e15
    text_match(e)

    record = cache_recovery.backup(e["canonical"], str(tmp_path / "b"), e["manifest"],
                                   e["new_manifest"])

    by_name = {x["file"]: x for x in record["files"]}
    train = by_name[cache_filename("train", ARC)]
    assert train["matches_manifest"] is False and train["matches_restored_manifest"] is True
    assert by_name[cache_filename("validation", ARC)]["matches_restored_manifest"] is True
    assert record["missing_from_source"] == []


def test_compare_message_does_not_contradict_a_pd18_restore(e15, capsys):
    e = e15
    (train,) = json.loads(open(e["compare"]).read())["results"]

    text = cache_recovery.format_compare([train])
    assert "STOP" not in text and "Do not copy" not in text
    assert "does not decide" in text and "PD-18" in text

    different = cache_recovery.format_compare([dict(train, verdict="DIFFERENT")])
    assert different.splitlines()[-1].startswith("STOP: the text differs")

    capsys.readouterr()
    cache_recovery.main(["restore", "--rebuild-dir", e["rebuild"], "--cache-dir", e["canonical"],
                         "--compare", e["compare"], "--accept", "text-match",
                         "--probe", e["probe"], "--new-manifest", e["new_manifest"],
                         "--canonical-manifest", e["manifest"]])
    out = capsys.readouterr().out
    assert "[DECISION] train      SAME_TEXT: accepted under PD-18" in out
    assert out.index("[DECISION]") < out.index("[RESTORED]")


def write_log(tmp_path, lines):
    path = tmp_path / "e15_train_test_restore.log"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_scan_log_lists_memory_warnings_and_passes_without_a_fallback(tmp_path, capsys):
    log = write_log(tmp_path, [
        "Building train cache:  40%|####      | 900/2251",
        "[W1205 19:30:01 CUDACachingAllocator.cpp:1234] Warning: out of memory, 2.4 GiB",
        "[CACHE SAVED] /content/x/arc_easy_train.pt (complete=True)",
        "[W1205 19:41:12 CUDACachingAllocator.cpp:1234] Warning: out of memory, 1.4 GiB",
    ])

    cache_recovery.main(["scan-log", "--log", log])

    out = capsys.readouterr().out
    assert out.count("[MEMORY WARNING]") == 2 and "0 fallback marker(s)" in out
    assert "No fallback path ran" in out


@pytest.mark.parametrize("marker", [
    "[BATCH GENERATE FAILED] CUDA out of memory. Tried to allocate 2.4 GiB -- falling back "
    "per-item",
    "[OPTION SCORING FAILED] CUDA out of memory -- retrying per question",
    "[SKIP] CUDA out of memory",
])
def test_scan_log_stops_on_any_fallback(tmp_path, marker):
    log = write_log(tmp_path, ["Building test cache:  10%", marker])

    found = cache_recovery.scan_build_log(log)
    assert len(found["fallbacks"]) == 1 and not found["memory_warnings"]
    with pytest.raises(SystemExit, match="fallback"):
        cache_recovery.main(["scan-log", "--log", log])


def test_fallback_markers_are_the_ones_the_build_prints():
    """The markers must match what the canonical build code (44fc12a) prints."""

    import subprocess
    try:
        code = subprocess.run(["git", "-C", REPO_ROOT, "show", "44fc12a:training/dataset.py"],
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("44fc12a not available in this checkout")
    for marker in cache_recovery.FALLBACK_MARKERS:
        assert f'print(f"{marker} ' in code


# ---------------------------------------------------------------------------
# stale build locks (E15 update: Drive recovery restored three Oct-28 locks)
# ---------------------------------------------------------------------------

OCT_28 = time.mktime((2026, 10, 28, 14, 0, 0, 0, 0, -1))


def write_lock(cache_dir, split, heartbeat, raw_index=0):
    path = os.path.join(str(cache_dir), cache_filename(split, ARC) + ".lock")
    with open(path, "w") as f:
        json.dump({"pid": 4242, "heartbeat": heartbeat, "raw_index": raw_index}, f)
    return path


def test_stale_locks_are_reported_and_moved_aside_never_deleted(smoke_cache, tmp_path, capsys):
    paths = [write_lock(smoke_cache, s, OCT_28) for s in ("train", "validation", "test")]
    contents = {os.path.basename(p): open(p).read() for p in paths}
    out = tmp_path / "locks.json"

    cache_recovery.main(["locks", "--cache-dir", str(smoke_cache), "--move-aside",
                         "--out", str(out)])

    aside = os.path.join(str(smoke_cache), "_stale_locks")
    assert not any(os.path.exists(p) for p in paths)
    assert {n: open(os.path.join(aside, n)).read() for n in os.listdir(aside)} == contents
    record = json.loads(out.read_text())
    assert record["error"] is None and len(record["locks"]) == 3
    assert all(e["status"] == "STALE" and e["heartbeat_utc"].startswith("2026-10-28")
               for e in record["locks"])
    assert capsys.readouterr().out.count("[LOCK STALE]") == 3

    # The same lock restored again does not overwrite the first one moved aside.
    write_lock(smoke_cache, "train", OCT_28, raw_index=7)
    cache_recovery.move_stale_locks(str(smoke_cache))
    assert len(os.listdir(aside)) == 4


def test_live_lock_stops_and_nothing_is_moved(smoke_cache, tmp_path):
    stale = write_lock(smoke_cache, "train", OCT_28)
    live = write_lock(smoke_cache, "validation", time.time() - 60)

    with pytest.raises(SystemExit, match="live build lock"):
        cache_recovery.main(["locks", "--cache-dir", str(smoke_cache), "--move-aside"])

    assert os.path.exists(stale) and os.path.exists(live)
    assert not os.path.exists(os.path.join(str(smoke_cache), "_stale_locks"))


def test_unreadable_lock_is_dated_by_its_mtime(smoke_cache):
    path = os.path.join(str(smoke_cache), cache_filename("test", ARC) + ".lock")
    with open(path, "w") as f:
        f.write("not json")
    os.utime(path, (OCT_28, OCT_28))

    (lock,) = cache_recovery.find_locks(str(smoke_cache))
    assert lock["unreadable"] and lock["status"] == "STALE"


def test_locks_never_block_or_alter_a_reader(smoke_cache):
    clean = QAIRDataset(split=SPLIT, cache_dir=str(smoke_cache), arc_config=ARC)
    for split in ("train", "validation", "test"):
        write_lock(smoke_cache, split, OCT_28)
    write_lock(smoke_cache, "validation", time.time())          # even a live one

    locked = QAIRDataset(split=SPLIT, cache_dir=str(smoke_cache), arc_config=ARC)
    assert len(locked.samples) == len(clean.samples)
    assert all(torch.equal(a["H"], b["H"]) for a, b in zip(locked.samples, clean.samples))


def test_locks_never_block_the_cache_check(canonical):
    cache_dir, manifest = canonical
    for split in ("train", "validation", "test"):
        write_lock(cache_dir, split, OCT_28)
    assert set(step7_runs.verify_cache(cache_dir, manifest)) == {"train", "validation", "test"}


def test_backup_skips_locks(smoke_cache, tmp_path):
    write_lock(smoke_cache, "train", OCT_28)

    record = cache_recovery.backup(str(smoke_cache), str(tmp_path / "backup"))

    assert not any(e["file"].endswith(".lock") for e in record["files"])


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
    assert cell.index('"locks", "--cache-dir", CACHE, "--move-aside"') < cell.index(
        '"verify-cache"')


def test_cell10_blocked_on_missing_train_and_never_switches_split():
    cell = next(c for c in code_cells() if '"scripts/attack_audit.py", "sample"' in c)

    assert "arc_easy_train.pt" in cell and '"--splits", "train"' in cell
    assert '"--split", "train"' in cell and '"--split", "validation"' not in cell


def test_recovery_cell_is_the_validation_probe_only():
    cell = next(c for c in code_cells() if "VALIDATION_PROBE_APPROVED" in c)

    assert 'BUILD_COMMIT = "44fc12a"' in cell
    assert '"--splits", "validation"]' in cell
    assert '"train"' not in cell and '"test"' not in cell
    assert "restore" not in cell and "backup" not in cell
    assert '"--canonical-dir", CACHE' in cell and '"--cache-dir", REBUILD' in cell
    assert '"--cache-dir", CACHE,\n     "--move-aside"' in cell
    assert "check=False" in cell                    # stops after the comparison, any verdict
    assert cell.rstrip().endswith('to Claude Code.")')


def test_cell11b_rebuilds_train_and_test_and_restores_under_pd18():
    cell = next(c for c in code_cells() if "TRAIN_TEST_REBUILD_APPROVED" in c)

    assert 'BUILD_COMMIT = "44fc12a"' in cell
    assert 'for split in ("train", "test")' in cell
    assert '"--accept", "text-match"' in cell and '"--probe", PROBE' in cell
    assert '"--new-manifest", E15_MANIFEST' in cell
    assert '"--cache-dir", REBUILD, "--gen-seed"' in cell
    assert cell.index('"restore"') < cell.index('"verify-cache"') < cell.index('"backup"')
    assert '"--restored-manifest", E15_MANIFEST,\n     "--record"' in cell
    assert "arc_easy_e15_restored" in cell
    assert '"CONTENT_EQUIVALENT"' in cell                      # the probe is checked first


def test_cell10_checks_restored_train_on_content():
    cell = next(c for c in code_cells() if '"scripts/attack_audit.py", "sample"' in c)

    assert '["--restored-manifest", E15_MANIFEST]' in cell and "+ RESTORED" in cell
    assert cell.index('"scan-log"') < cell.index('"verify-cache"') < cell.index('"sample"')


def test_backup_cell_exists():
    assert any('"scripts/cache_recovery.py", "backup"' in c for c in code_cells())
