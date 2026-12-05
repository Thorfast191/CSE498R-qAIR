"""
E15 -- recovering and backing up the canonical Tier 0 cache.

    python scripts/cache_recovery.py compare --rebuild-dir R --manifest M --splits validation \\
        [--canonical-dir C] --out compare.json
    python scripts/cache_recovery.py restore --rebuild-dir R --cache-dir C --compare compare.json
    python scripts/cache_recovery.py backup --cache-dir C --dest D [--manifest M] --out record.json

`compare` checks a rebuilt split against the canonical cache-build manifest
(commit 44fc12a, session 20261028_135552_44fc12a) at three levels:

  EXACT      file sha256 equals the manifest's: the cache is restored exactly;
  SAME_TEXT  the file differs but hypotheses_sha256 (every question, option
             list and hypothesis text, in order) equals the manifest's;
  DIFFERENT  the text differs too.

The file stores the build's provenance, including each segment's torch
version, device name and start index (training/dataset.py
_start_provenance), so a build under another torch, or interrupted at other
points, cannot be EXACT even when its text and tensors agree. When the
canonical file of the split still exists (validation), the tensors are
compared item by item as well. Exit status is 0 only if every split is
EXACT.

`restore` copies rebuilt .pt files into the canonical directory only when
the compare record says EXACT for each of them, and never over an
existing file.

`backup` copies every cache file (`*.pt`, `*.pt.header.json`) to a second
location, checks the sha256 of every copy against its source, and writes a
record with the hashes (and the manifest's, when given). It never
overwrites a different file.
"""

import argparse
import glob
import json
import os
import shutil
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from config import cache_filename  # noqa: E402
from training.dataset import safe_load_cache  # noqa: E402
from training.manifest import file_sha256  # noqa: E402

ARC_CONFIG = "ARC-Easy"
TENSOR_FIELDS = ("H", "O", "Q", "llm_logprob")


class RecoveryError(RuntimeError):
    """A rebuilt or copied cache file is not what it must be."""


def load_manifest(path):
    with open(path) as f:
        return json.load(f)


def compare_tensors(rebuilt, canonical):
    """Item-level differences of two caches of the same split."""

    a, b = rebuilt["samples"], canonical["samples"]
    if len(a) != len(b):
        return {"n_rebuilt": len(a), "n_canonical": len(b), "comparable": False}

    texts = sum(x["hypotheses"] != y["hypotheses"] for x, y in zip(a, b))
    max_abs = {}
    for field in TENSOR_FIELDS:
        diffs = [float((x[field].float() - y[field].float()).abs().max())
                 for x, y in zip(a, b)
                 if field in x and field in y and x[field].shape == y[field].shape]
        max_abs[field] = max(diffs) if diffs else None
    return {"n_rebuilt": len(a), "n_canonical": len(b), "comparable": True,
            "items_with_different_hypotheses": int(texts), "max_abs_diff": max_abs}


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
    text_sha = data.get("hypotheses_sha256")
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
        result["tensor_comparison"] = compare_tensors(data, safe_load_cache(canonical))
    return result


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
            lines.append(f"    vs the canonical file: {r['tensor_comparison']}")
    if all(r["verdict"] == "EXACT" for r in results):
        lines.append("ALL EXACT: the cache is restored exactly.")
    else:
        lines.append("STOP: not an exact restore. Do not copy or use the rebuilt files; "
                     "paste this to Claude Code (decision: new canonical cache + Tier 0' "
                     "control, or rebuild in the original environment).")
    return "\n".join(lines)


def restore(rebuild_dir, cache_dir, compare_path, arc_config=ARC_CONFIG):
    """Copies each EXACT rebuilt split into cache_dir; returns the copied paths."""

    with open(compare_path) as f:
        results = json.load(f)["results"]

    not_exact = [r["split"] for r in results if r["verdict"] != "EXACT"]
    if not_exact or not results:
        raise RecoveryError(f"refusing to restore: not EXACT: {not_exact or 'no splits'}")

    copied = []
    for r in results:
        name = cache_filename(r["split"], arc_config)
        src, dst = os.path.join(rebuild_dir, name), os.path.join(cache_dir, name)
        if os.path.exists(dst):
            raise RecoveryError(f"{dst} exists; restore never overwrites")
        if file_sha256(src) != r["manifest_file_sha256"]:
            raise RecoveryError(f"{src} changed since the compare")
        shutil.copy2(src, dst)
        if file_sha256(dst) != r["manifest_file_sha256"]:
            os.remove(dst)
            raise RecoveryError(f"copy of {src} does not hash to the manifest; removed")
        copied.append(dst)
    return copied


def backup(cache_dir, dest, manifest_path=None):
    """Copies every cache file to dest and returns the hash record."""

    manifest = load_manifest(manifest_path) if manifest_path else None
    files = sorted(glob.glob(os.path.join(cache_dir, "*.pt"))
                   + glob.glob(os.path.join(cache_dir, "*.pt.header.json")))
    if not files:
        raise RecoveryError(f"no cache files in {cache_dir}")

    os.makedirs(dest, exist_ok=True)
    record = {"source": cache_dir, "dest": dest, "manifest": manifest_path, "files": []}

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

    b = sub.add_parser("backup")
    b.add_argument("--cache-dir", required=True)
    b.add_argument("--dest", required=True)
    b.add_argument("--manifest", default=None)
    b.add_argument("--out", required=True)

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
        for path in restore(args.rebuild_dir, args.cache_dir, args.compare):
            print(f"[RESTORED] {path}")

    else:
        record = backup(args.cache_dir, args.dest, args.manifest)
        with open(args.out, "w") as f:
            json.dump(record, f, indent=1)
        for e in record["files"]:
            print(f"[BACKUP] {e['file']:<36s} {e['sha256'][:16]}"
                  + ("" if "matches_manifest" not in e else
                     "  = manifest" if e["matches_manifest"] else "  != MANIFEST"))
        for name in record.get("missing_from_source", []):
            print(f"[BACKUP] {name:<36s} MISSING from the source; not backed up")
        print(f"record: {args.out}")


if __name__ == "__main__":
    main()
