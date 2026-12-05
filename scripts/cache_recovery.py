"""
E15 -- recovering and backing up the canonical Tier 0 cache.

    python scripts/cache_recovery.py compare --rebuild-dir R --manifest M --splits validation \\
        [--canonical-dir C] --out compare.json
    python scripts/cache_recovery.py restore --rebuild-dir R --cache-dir C --compare compare.json \\
        [--accept text-match --probe compare_validation.json --new-manifest N \\
         --canonical-manifest M]
    python scripts/cache_recovery.py backup --cache-dir C --dest D [--manifest M] --out record.json
    python scripts/cache_recovery.py locks --cache-dir C [--move-aside] [--out record.json]
    python scripts/cache_recovery.py scan-log --log build.log

`compare` checks a rebuilt split against the canonical cache-build manifest
(commit 44fc12a, session 20261028_135552_44fc12a):

  EXACT               file sha256 equals the manifest's: restored exactly;
  CONTENT_EQUIVALENT  the canonical file of the split exists and, item by
                      item, (1) every question, option list and hypothesis
                      text is identical, as are hyp_option, polarity,
                      is_fallback and y; (2) the max abs difference of every
                      tensor (H, O, Q, llm_logprob) is <= 1e-5; (3) the
                      support - attack margin statistic (evaluation/
                      baselines.evidence_vote) is correct on exactly the same
                      items (option (c), 2026-12-05);
  SAME_TEXT           hypotheses_sha256 (every question, option list and
                      hypothesis text, in order) equals the manifest's, and
                      the content could not be shown equivalent;
  DIFFERENT           the text differs.

The file stores the build's provenance, including each segment's torch
version, device name and start index (training/dataset.py
_start_provenance), so a build under another torch, or interrupted at other
points, cannot be EXACT even when its text and tensors agree; the decision
is then made on content. Content can be compared only while the canonical
file of the split exists (validation; E15). Exit status is 0 only if every
split is EXACT.

`restore` copies rebuilt .pt files into the canonical directory, never
over an existing file, and only if every split passes (otherwise nothing
is copied): --accept exact (default) needs EXACT; content-equivalent also
takes CONTENT_EQUIVALENT (option c); text-match also takes SAME_TEXT whose
text hash equals the canonical manifest's, after a CONTENT_EQUIVALENT
validation probe (PD-18, 2026-12-06; --probe). Beyond exact, the canonical
manifest stays the reference and a new manifest is written alongside it.

`backup` copies every cache file (`*.pt`, `*.pt.header.json`) to a second
location, checks the sha256 of every copy against its source, and writes a
record with the hashes (and the manifest's, when given). It never
overwrites a different file.

`locks` lists the build lock files (`*.pt.lock`) in a cache directory. A
lock whose heartbeat is older than QAIRDataset.LOCK_STALE_SECONDS (15 min)
has no live build behind it (a running build rewrites it at every
autosave). With --move-aside, stale locks are moved, never deleted, to
`<cache-dir>/_stale_locks/`; a live lock stops the command (exit 1) and
nothing is moved. Readers of a complete cache never look at locks
(training/dataset.py checks them only before building), so a stale lock
cannot block or alter an evaluation; it is moved aside so that a later build
or restore in that folder starts from a clean state and the incident stays
on record.

`scan-log` lists, in a cache-build log, the lines of the build's exception
fallbacks (FALLBACK_MARKERS) and any CUDA out-of-memory warnings, and exits
1 if a fallback ran.
"""

import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from config import cache_filename  # noqa: E402
from evaluation.baselines import evidence_vote  # noqa: E402
from training.dataset import (QAIRDataset, header_path, hypotheses_sha256,  # noqa: E402
                              safe_load_cache)
from training.manifest import file_sha256  # noqa: E402

ARC_CONFIG = "ARC-Easy"
TENSOR_FIELDS = ("H", "O", "Q", "llm_logprob")
TEXT_FIELDS = ("question", "options", "hypotheses")
STRUCTURE_FIELDS = ("hyp_option", "polarity", "is_fallback", "y")
CONTENT_TOLERANCE = 1e-5          # option (c), 2026-12-05
STALE_LOCK_DIR = "_stale_locks"
ORIGINAL_HEADER_DIR = "_e15_original_headers"

# What restore accepts: exact; option (c); PD-18 (text hash equal to the
# canonical manifest's, after a CONTENT_EQUIVALENT or EXACT validation probe).
ACCEPT = {
    "exact": {"EXACT"},
    "content-equivalent": {"EXACT", "CONTENT_EQUIVALENT"},
    "text-match": {"EXACT", "CONTENT_EQUIVALENT", "SAME_TEXT"},
}


class RecoveryError(RuntimeError):
    """A rebuilt or copied cache file is not what it must be."""


def load_manifest(path):
    with open(path) as f:
        return json.load(f)


def same_value(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        return (torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape
                and bool(torch.equal(a, b)))
    return a == b


def margin_correct(sample):
    """Whether the support - attack margin statistic picks the right option."""
    return int(evidence_vote(sample).argmax().item()) == int(sample["y"])


def compare_tensors(rebuilt, canonical):
    """Item-level content comparison of two caches of the same split."""

    a, b = rebuilt["samples"], canonical["samples"]
    n = len(a)
    if n != len(b):
        return {"n_rebuilt": n, "n_canonical": len(b), "comparable": False}

    text_same = sum(all(x.get(f) == y.get(f) for f in TEXT_FIELDS) for x, y in zip(a, b))
    structure_same = sum(all(same_value(x.get(f), y.get(f)) for f in STRUCTURE_FIELDS)
                         for x, y in zip(a, b))

    max_abs, shape_mismatch = {}, {}
    for field in TENSOR_FIELDS:
        pairs = [(x[field], y[field]) for x, y in zip(a, b) if field in x and field in y]
        same_shape = [(p, q) for p, q in pairs if p.shape == q.shape]
        shape_mismatch[field] = n - len(same_shape)
        diffs = [float((p.float() - q.float()).abs().max()) if p.numel() else 0.0
                 for p, q in same_shape]
        max_abs[field] = max(diffs) if diffs else None

    try:
        ra = [margin_correct(x) for x in a]
        rb = [margin_correct(y) for y in b]
        margin = {"rebuilt_correct": sum(ra), "canonical_correct": sum(rb),
                  "items_same_correctness": sum(p == q for p, q in zip(ra, rb))}
    except (KeyError, IndexError, RuntimeError) as err:
        margin = {"error": f"{type(err).__name__}: {err}"}

    tensors_within = all(max_abs[f] is not None and max_abs[f] <= CONTENT_TOLERANCE
                         and shape_mismatch[f] == 0 for f in TENSOR_FIELDS)
    equivalent = (text_same == n and structure_same == n and tensors_within
                  and margin.get("items_same_correctness") == n)
    return {"n_rebuilt": n, "n_canonical": len(b), "comparable": True,
            "items_with_identical_text": int(text_same),
            "items_with_different_hypotheses": int(n - text_same),
            "items_with_identical_structure": int(structure_same),
            "max_abs_diff": max_abs, "items_with_shape_mismatch": shape_mismatch,
            "tolerance": CONTENT_TOLERANCE, "tensors_within_tolerance": tensors_within,
            "margin_statistic": margin, "content_equivalent": equivalent}


def compare_split(split, rebuild_dir, manifest, canonical_dir=None, arc_config=ARC_CONFIG):

    name = cache_filename(split, arc_config)
    path = os.path.join(rebuild_dir, name)
    if not os.path.exists(path):
        raise RecoveryError(f"{split}: no rebuilt file {path}")

    record = manifest["caches"][split]
    data = safe_load_cache(path)
    if not data.get("complete"):
        raise RecoveryError(f"{split}: {path} is an incomplete cache")

    sha = file_sha256(path)
    stored = data.get("hypotheses_sha256")
    text_sha = hypotheses_sha256(data["samples"])
    if stored is not None and stored != text_sha:
        raise RecoveryError(f"{split}: {path} stores text hash {stored[:16]} but its samples "
                            f"hash to {text_sha[:16]}")
    result = {
        "split": split,
        "file_sha256": sha,
        "manifest_file_sha256": record["file_sha256"],
        "hypotheses_sha256": text_sha,
        "manifest_hypotheses_sha256": record.get("hypotheses_sha256"),
        "rebuilt_segments": (data.get("provenance") or {}).get("segments"),
        "manifest_segments": (record.get("generation") or {}).get("segments"),
    }
    result["verdict"] = ("EXACT" if sha == record["file_sha256"]
                         else "SAME_TEXT" if text_sha and text_sha == result[
                             "manifest_hypotheses_sha256"]
                         else "DIFFERENT")

    canonical = os.path.join(canonical_dir, name) if canonical_dir else None
    if canonical and os.path.exists(canonical) and result["verdict"] != "EXACT":
        content = compare_tensors(data, safe_load_cache(canonical))
        result["tensor_comparison"] = content
        if content.get("content_equivalent"):
            result["verdict"] = "CONTENT_EQUIVALENT"
    return result


def format_content(t):
    if not t.get("comparable"):
        return [f"    content: not comparable ({t['n_rebuilt']} rebuilt vs "
                f"{t['n_canonical']} canonical items)"]
    n = t["n_rebuilt"]
    m = t["margin_statistic"]
    lines = [
        f"    (1) identical question/options/hypotheses: {t['items_with_identical_text']}/{n}"
        f"   identical hyp_option/polarity/is_fallback/y: "
        f"{t['items_with_identical_structure']}/{n}",
        "    (2) max abs difference: " + "  ".join(
            f"{f} {'-' if v is None else f'{v:.3g}'}"
            + (f" ({t['items_with_shape_mismatch'][f]} shape mismatches)"
               if t["items_with_shape_mismatch"][f] else "")
            for f, v in t["max_abs_diff"].items())
        + f"   (tolerance {t['tolerance']:g}: "
        + ("within" if t["tensors_within_tolerance"] else "EXCEEDED") + ")",
    ]
    if "error" in m:
        lines.append(f"    (3) margin statistic: could not be computed ({m['error']})")
    else:
        lines.append(f"    (3) margin statistic correct: rebuilt {m['rebuilt_correct']}/{n}, "
                     f"canonical {m['canonical_correct']}/{n}; same correctness on "
                     f"{m['items_same_correctness']}/{n} items")
    return lines


def format_compare(results):
    lines = []
    for r in results:
        lines.append(f"[{r['verdict']}] {r['split']:<10s} file {r['file_sha256'][:16]} "
                     f"(manifest {r['manifest_file_sha256'][:16]})  text "
                     f"{(r['hypotheses_sha256'] or '-')[:16]} (manifest "
                     f"{(r['manifest_hypotheses_sha256'] or '-')[:16]})")
        if r["verdict"] != "EXACT":
            lines.append(f"    segments rebuilt : {r['rebuilt_segments']}")
            lines.append(f"    segments manifest: {r['manifest_segments']}")
        if "tensor_comparison" in r:
            lines.extend(format_content(r["tensor_comparison"]))
        elif r["verdict"] != "EXACT":
            lines.append("    content: no canonical file of this split to compare with; "
                         "only the text hash was checked")
    verdicts = {r["verdict"] for r in results}
    if verdicts == {"EXACT"}:
        lines.append("ALL EXACT: the cache is restored exactly.")
    elif verdicts <= {"EXACT", "CONTENT_EQUIVALENT"}:
        lines.append("CONTENT-EQUIVALENT (option c): texts identical, tensors within "
                     f"{CONTENT_TOLERANCE:g}, margin statistic identical. Not an exact "
                     "restore; paste this to Claude Code.")
    elif "DIFFERENT" not in verdicts:
        lines.append("TEXT HASH MATCHES THE MANIFEST (SAME_TEXT), not exact. This step does "
                     "not decide: such a split is accepted only by `restore --accept "
                     "text-match` under PD-18, after an EXACT or CONTENT_EQUIVALENT "
                     "validation probe; the restore step prints the decision.")
    else:
        lines.append("STOP: the text differs from the manifest (DIFFERENT). Not acceptable "
                     "under any rule; do not copy or use the rebuilt files; paste this to "
                     "Claude Code.")
    return "\n".join(lines)


DECISION = {
    "exact": "restored exactly",
    "content-equivalent": "accepted as content-equivalent (option c)",
    "text-match": "accepted under PD-18 (text hash equals the canonical manifest's; "
                  "validation probe EXACT or CONTENT_EQUIVALENT)",
}


def format_decision(results, accept):
    """One line per restored split: what was accepted, and why."""

    return "\n".join(f"[DECISION] {r['split']:<10s} {r['verdict']}: "
                     + ("restored exactly" if r["verdict"] == "EXACT" else DECISION[accept])
                     for r in results)


def probe_passed(probe_path):
    """Whether a compare record has validation EXACT or CONTENT_EQUIVALENT."""

    with open(probe_path) as f:
        results = json.load(f)["results"]
    return any(r["split"] == "validation" and r["verdict"] in ("EXACT", "CONTENT_EQUIVALENT")
               for r in results)


def move_aside(path, folder):
    """Moves path into folder (created), never over a file; returns the new path."""

    os.makedirs(folder, exist_ok=True)
    dst = os.path.join(folder, os.path.basename(path))
    k = 1
    while os.path.exists(dst):
        dst = os.path.join(folder, f"{os.path.basename(path)}.{k}")
        k += 1
    shutil.move(path, dst)
    return dst


def restore(rebuild_dir, cache_dir, compare_path, arc_config=ARC_CONFIG, accept="exact",
            new_manifest=None, canonical_manifest=None, probe=None):
    """
    Copies each rebuilt split of the compare record into cache_dir and
    returns the copied paths. Every check runs before anything is copied: a
    split that fails stops the restore with nothing copied.

      accept="exact"               EXACT only;
      accept="content-equivalent"  also CONTENT_EQUIVALENT (option c);
      accept="text-match"          also SAME_TEXT, i.e. the text hash equals
                                   the canonical manifest's (PD-18), and only
                                   after a validation probe (`probe`, a
                                   compare record) was EXACT or
                                   CONTENT_EQUIVALENT.

    Beyond "exact", new_manifest is written next to the canonical manifest
    (which stays the reference): the restored splits with their hashes and
    verdicts, plus every other split of the canonical manifest whose file in
    cache_dir is the canonical file. A restored split's old header sidecar
    is moved to _e15_original_headers/ and the rebuilt one copied in, so the
    header describes the file next to it.
    """

    if accept not in ACCEPT:
        raise RecoveryError(f"accept is one of {sorted(ACCEPT)}")
    with open(compare_path) as f:
        results = json.load(f)["results"]

    refused = [f"{r['split']} ({r['verdict']})" for r in results
               if r["verdict"] not in ACCEPT[accept]
               or (r["verdict"] == "SAME_TEXT"
                   and r["hypotheses_sha256"] != r["manifest_hypotheses_sha256"])]
    if refused or not results:
        raise RecoveryError(f"refusing to restore ({accept}); nothing copied: "
                            f"{refused or 'no splits'}")
    if accept != "exact" and not (new_manifest and canonical_manifest):
        raise RecoveryError(f"a {accept} restore needs --new-manifest and "
                            "--canonical-manifest")
    if accept == "text-match" and not (probe and probe_passed(probe)):
        raise RecoveryError("a text-match restore needs a validation probe record that is "
                            "EXACT or CONTENT_EQUIVALENT (--probe)")
    if new_manifest and os.path.exists(new_manifest):
        raise RecoveryError(f"{new_manifest} exists; restore never overwrites")

    for r in results:
        name = cache_filename(r["split"], arc_config)
        dst = os.path.join(cache_dir, name)
        if os.path.exists(dst):
            raise RecoveryError(f"{dst} exists; restore never overwrites")
        if file_sha256(os.path.join(rebuild_dir, name)) != r["file_sha256"]:
            raise RecoveryError(f"{os.path.join(rebuild_dir, name)} changed since the compare")

    kept = {}
    if new_manifest:
        reference = load_manifest(canonical_manifest)
        restored = {r["split"] for r in results}
        for split, c in reference["caches"].items():
            path = os.path.join(cache_dir, cache_filename(split, arc_config))
            if split in restored or not os.path.exists(path):
                continue
            if file_sha256(path) != c["file_sha256"]:
                raise RecoveryError(f"{path} is not the canonical file; nothing copied")
            kept[split] = {"path": path, "file_sha256": c["file_sha256"],
                           "hypotheses_sha256": c.get("hypotheses_sha256"),
                           "verdict": "CANONICAL", "canonical_file_sha256": c["file_sha256"]}

    copied, entries = [], dict(kept)
    for r in results:
        name = cache_filename(r["split"], arc_config)
        src, dst = os.path.join(rebuild_dir, name), os.path.join(cache_dir, name)
        shutil.copy2(src, dst)
        if file_sha256(dst) != r["file_sha256"]:
            os.remove(dst)
            raise RecoveryError(f"copy of {src} does not hash to the compare record; removed")
        copied.append(dst)
        entry = {"path": dst, "file_sha256": r["file_sha256"],
                 "hypotheses_sha256": r["hypotheses_sha256"], "verdict": r["verdict"],
                 "canonical_file_sha256": r["manifest_file_sha256"],
                 "canonical_hypotheses_sha256": r["manifest_hypotheses_sha256"],
                 "generation": {"segments": r["rebuilt_segments"]}}
        if accept != "exact":
            if os.path.exists(header_path(dst)):
                entry["original_header_moved_to"] = move_aside(
                    header_path(dst), os.path.join(cache_dir, ORIGINAL_HEADER_DIR))
            if os.path.exists(header_path(src)):
                shutil.copy2(header_path(src), header_path(dst))
                entry["header_sha256"] = file_sha256(header_path(dst))
        entries[r["split"]] = entry

    if new_manifest:
        os.makedirs(os.path.dirname(os.path.abspath(new_manifest)), exist_ok=True)
        with open(new_manifest, "w") as f:
            json.dump({"kind": f"E15 restore ({accept}; PD-18)" if accept == "text-match"
                       else f"E15 restore ({accept})",
                       "accept": accept, "reference_manifest": canonical_manifest,
                       "reference_manifest_sha256": file_sha256(canonical_manifest),
                       "compare": compare_path, "probe": probe, "rebuild_dir": rebuild_dir,
                       "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "caches": entries}, f, indent=1)
    return copied


# Every exception path of the cache build at 44fc12a prints one of these
# (training/dataset.py: batch generation -> fallback hypotheses; option
# scoring -> per-question retry, then zeros + score_failed; any other error
# -> the question is skipped).
FALLBACK_MARKERS = ("[BATCH GENERATE FAILED]", "[OPTION SCORING FAILED]", "[SKIP]")
OOM_PATTERN = re.compile(r"out of memory|OutOfMemory|CUDACachingAllocator", re.IGNORECASE)


def scan_build_log(path):
    """Fallback markers and CUDA memory warnings in a cache-build log."""

    found = {"log": path, "fallbacks": [], "memory_warnings": []}
    with open(path, errors="replace") as f:
        for number, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if any(line.lstrip().startswith(m) for m in FALLBACK_MARKERS):
                found["fallbacks"].append([number, line[:200]])
            elif OOM_PATTERN.search(line):
                found["memory_warnings"].append([number, line[:200]])
    return found


def find_locks(cache_dir, now=None):
    """Every build lock in cache_dir with its heartbeat age and status."""

    now = time.time() if now is None else now
    locks = []
    for path in sorted(glob.glob(os.path.join(cache_dir, "*.lock"))):
        entry = {"file": os.path.basename(path),
                 "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime(os.path.getmtime(path)))}
        try:
            with open(path) as f:
                info = json.load(f)
            heartbeat = float(info["heartbeat"])
            entry.update(pid=info.get("pid"), raw_index=info.get("raw_index"))
        except (OSError, ValueError, KeyError, TypeError):
            heartbeat = os.path.getmtime(path)
            entry["unreadable"] = True
        entry["heartbeat_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(heartbeat))
        entry["age_minutes"] = round((now - heartbeat) / 60, 1)
        entry["status"] = ("STALE" if now - heartbeat > QAIRDataset.LOCK_STALE_SECONDS
                           else "LIVE")
        locks.append(entry)
    return locks


def move_stale_locks(cache_dir, now=None):
    """Moves every stale lock to cache_dir/_stale_locks; stops on a live one."""

    locks = find_locks(cache_dir, now)
    live = [e["file"] for e in locks if e["status"] == "LIVE"]
    if live:
        raise RecoveryError(f"live build lock(s) in {cache_dir}: {live}; a build may be "
                            "running there. Nothing was moved.")

    for e in locks:
        e["moved_to"] = move_aside(os.path.join(cache_dir, e["file"]),
                                   os.path.join(cache_dir, STALE_LOCK_DIR))
    return locks


def backup(cache_dir, dest, manifest_path=None, restored_manifest_path=None):
    """Copies every cache file to dest and returns the hash record."""

    manifest = load_manifest(manifest_path) if manifest_path else None
    restored = load_manifest(restored_manifest_path) if restored_manifest_path else None
    files = sorted(glob.glob(os.path.join(cache_dir, "*.pt"))
                   + glob.glob(os.path.join(cache_dir, "*.pt.header.json")))
    if not files:
        raise RecoveryError(f"no cache files in {cache_dir}")

    os.makedirs(dest, exist_ok=True)
    record = {"source": cache_dir, "dest": dest, "manifest": manifest_path,
              "restored_manifest": restored_manifest_path, "files": []}

    for src in files:
        name = os.path.basename(src)
        sha = file_sha256(src)
        dst = os.path.join(dest, name)
        if os.path.exists(dst) and file_sha256(dst) != sha:
            raise RecoveryError(f"{dst} exists with other contents; backup never overwrites")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        if file_sha256(dst) != sha:
            raise RecoveryError(f"copy {dst} does not hash to its source")

        entry = {"file": name, "bytes": os.path.getsize(src), "sha256": sha}
        if manifest and name.endswith(".pt"):
            for split, c in manifest["caches"].items():
                if os.path.basename(c.get("path", "")) == name:
                    entry["manifest_sha256"] = c["file_sha256"]
                    entry["matches_manifest"] = sha == c["file_sha256"]
        if restored and name.endswith(".pt"):
            for split, c in restored["caches"].items():
                if os.path.basename(c.get("path", "")) == name:
                    entry["restored_manifest_sha256"] = c["file_sha256"]
                    entry["matches_restored_manifest"] = sha == c["file_sha256"]
        record["files"].append(entry)

    if manifest:
        present = {e["file"] for e in record["files"]}
        record["missing_from_source"] = [
            os.path.basename(c.get("path", "")) for c in manifest["caches"].values()
            if os.path.basename(c.get("path", "")) not in present]
    return record


def main(argv=None):

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compare")
    c.add_argument("--rebuild-dir", required=True)
    c.add_argument("--manifest", required=True)
    c.add_argument("--splits", nargs="+", required=True)
    c.add_argument("--canonical-dir", default=None)
    c.add_argument("--out", required=True)

    r = sub.add_parser("restore")
    r.add_argument("--rebuild-dir", required=True)
    r.add_argument("--cache-dir", required=True)
    r.add_argument("--compare", required=True)
    r.add_argument("--accept", choices=sorted(ACCEPT), default="exact")
    r.add_argument("--new-manifest", default=None)
    r.add_argument("--canonical-manifest", default=None)
    r.add_argument("--probe", default=None,
                   help="validation compare record (needed for --accept text-match)")

    b = sub.add_parser("backup")
    b.add_argument("--cache-dir", required=True)
    b.add_argument("--dest", required=True)
    b.add_argument("--manifest", default=None)
    b.add_argument("--restored-manifest", default=None)
    b.add_argument("--out", required=True)

    k = sub.add_parser("locks")
    k.add_argument("--cache-dir", required=True)
    k.add_argument("--move-aside", action="store_true")
    k.add_argument("--out", default=None)

    g = sub.add_parser("scan-log")
    g.add_argument("--log", required=True)

    args = p.parse_args(argv)

    if args.command == "compare":
        manifest = load_manifest(args.manifest)
        results = [compare_split(s, args.rebuild_dir, manifest, args.canonical_dir)
                   for s in args.splits]
        with open(args.out, "w") as f:
            json.dump({"manifest": args.manifest, "rebuild_dir": args.rebuild_dir,
                       "results": results}, f, indent=1)
        print(format_compare(results))
        if not all(r["verdict"] == "EXACT" for r in results):
            raise SystemExit(1)

    elif args.command == "restore":
        copied = restore(args.rebuild_dir, args.cache_dir, args.compare,
                         accept=args.accept, new_manifest=args.new_manifest,
                         canonical_manifest=args.canonical_manifest, probe=args.probe)
        with open(args.compare) as f:
            print(format_decision(json.load(f)["results"], args.accept))
        for path in copied:
            print(f"[RESTORED] {path}")
        if args.new_manifest:
            print(f"new manifest: {args.new_manifest} (reference: {args.canonical_manifest})")

    elif args.command == "locks":
        report_locks(args)

    elif args.command == "scan-log":
        found = scan_build_log(args.log)
        for number, line in found["memory_warnings"]:
            print(f"[MEMORY WARNING] line {number}: {line}")
        for number, line in found["fallbacks"]:
            print(f"[FALLBACK] line {number}: {line}")
        print(f"{args.log}: {len(found['memory_warnings'])} CUDA memory warning(s), "
              f"{len(found['fallbacks'])} fallback marker(s)")
        if found["fallbacks"]:
            raise SystemExit("STOP: a generation/scoring fallback or a skipped question ran "
                             "during the build; paste this to Claude Code.")
        print("No fallback path ran: every batch was generated and scored by the normal "
              "path.")

    else:
        record = backup(args.cache_dir, args.dest, args.manifest, args.restored_manifest)
        with open(args.out, "w") as f:
            json.dump(record, f, indent=1)
        for e in record["files"]:
            print(f"[BACKUP] {e['file']:<36s} {e['sha256'][:16]}"
                  + ("" if "matches_manifest" not in e else
                     "  = manifest" if e["matches_manifest"] else "  != canonical manifest")
                  + ("" if "matches_restored_manifest" not in e else
                     "  = E15 manifest" if e["matches_restored_manifest"]
                     else "  != E15 MANIFEST"))
        for name in record.get("missing_from_source", []):
            print(f"[BACKUP] {name:<36s} MISSING from the source; not backed up")
        print(f"record: {args.out}")


def report_locks(args):

    try:
        locks = (move_stale_locks(args.cache_dir) if args.move_aside
                 else find_locks(args.cache_dir))
        error = None
    except RecoveryError as err:
        locks, error = find_locks(args.cache_dir), str(err)

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"cache_dir": args.cache_dir, "locks": locks, "error": error}, f,
                      indent=1)
    if not locks:
        print(f"[LOCKS] none in {args.cache_dir}")
    for e in locks:
        print(f"[LOCK {e['status']}] {e['file']}  heartbeat {e['heartbeat_utc']} "
              f"({e['age_minutes']:.0f} min ago, pid {e.get('pid')})"
              + (f"  -> moved to {e['moved_to']}" if "moved_to" in e else ""))
    if error:
        raise SystemExit(f"STOP: {error}")


if __name__ == "__main__":
    main()
