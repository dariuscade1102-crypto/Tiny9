#!/usr/bin/env python3
"""Evaluate labeled multilingual starter data without claiming model proficiency.

This reports corpus statistics and performs syntax smoke checks where a local tool exists.
It does not assess semantics, style, security, or general code correctness.
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def run(cmd, cwd=None):
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=20)
        return {"available": True, "passed": p.returncode == 0, "detail": p.stderr[-400:]}
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "passed": False, "detail": str(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--output", type=Path, default=Path("multilingual_eval.json"))
    args = ap.parse_args()
    results = {}
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        label, path, license_name = line.split("\t", 2)
        text = Path(path).read_text(encoding="utf-8")
        result = {"source": path, "license": license_name, "utf8_bytes": len(text.encode()),
                  "lines": len(text.splitlines()), "characters": len(text), "syntax_smoke": {}}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            code = text.split("[CODE EXPLANATION]", 1)[0]
            code = code.split("\n", 1)[1] if "\n" in code else code
            if label == "python":
                code_path = root / "sample.py"; code_path.write_text(code, encoding="utf-8")
                result["syntax_smoke"] = run([shutil.which("python3") or "python3", "-m", "py_compile", str(code_path)])
            elif label == "cpp" and shutil.which("g++"):
                code_path = root / "sample.cpp"; code_path.write_text(code, encoding="utf-8")
                result["syntax_smoke"] = run(["g++", "-std=c++17", "-fsyntax-only", str(code_path)])
            elif label == "javascript" and shutil.which("node"):
                code_path = root / "sample.js"; code_path.write_text(code, encoding="utf-8")
                result["syntax_smoke"] = run(["node", "--check", str(code_path)])
            elif label == "html_css":
                result["syntax_smoke"] = {"available": True, "passed": "<!doctype html>" in text.lower() and "{" in text,
                                           "detail": "basic document/style markers only"}
            else:
                result["syntax_smoke"] = {"available": False, "passed": False, "detail": "no local syntax checker configured"}
        results[label] = result
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for label, item in results.items():
        smoke = item["syntax_smoke"]
        print(f"{label}: {item['utf8_bytes']} bytes, {item['lines']} lines, syntax_available={smoke['available']}, syntax_passed={smoke['passed']}")
    print(f"report: {args.output}")


if __name__ == "__main__":
    main()
