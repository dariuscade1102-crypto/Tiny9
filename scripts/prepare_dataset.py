#!/usr/bin/env python3
"""Prepare a small, legally attributable UTF-8 corpus for TINY9.

Usage:
  python scripts/prepare_dataset.py --input data/a.txt data/b.txt \
      --output data/prepared.txt --license data/DATA_LICENSE.md

The tool never downloads or scrapes anything. It only reads explicitly named
local files, normalizes CRLF, removes exact duplicate documents, and records a
manifest next to the output.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", nargs="+", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--license", required=True, type=Path,
                   help="license/attribution file to copy into the manifest")
    args = p.parse_args()
    if not args.license.is_file():
        p.error(f"license file does not exist: {args.license}")
    seen = {}
    documents = []
    for path in args.input:
        if not path.is_file():
            p.error(f"input file does not exist: {path}")
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen[digest] = str(path)
        documents.append((path, text, digest))
    if not documents:
        p.error("no documents supplied")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n\n".join(text for _, text, _ in documents), encoding="utf-8")
    license_text = args.license.read_text(encoding="utf-8")
    manifest = {
        "output": str(args.output),
        "license_file": str(args.license),
        "license_sha256": hashlib.sha256(license_text.encode("utf-8")).hexdigest(),
        "documents": [{"path": str(path), "sha256": digest, "bytes": len(text.encode("utf-8")),
                       "characters": len(text)} for path, text, digest in documents],
        "duplicate_documents_removed": len(args.input) - len(documents),
        "total_utf8_bytes": sum(len(text.encode("utf-8")) for _, text, _ in documents),
        "total_characters": sum(len(text) for _, text, _ in documents),
        "note": "This manifest records provenance; it does not imply the corpus produces a capable chatbot.",
    }
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"documents: {len(documents)} (duplicates removed: {manifest['duplicate_documents_removed']})")
    print(f"output: {args.output} ({manifest['total_utf8_bytes']} UTF-8 bytes)")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
