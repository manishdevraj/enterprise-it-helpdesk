#!/usr/bin/env python3
"""Safe BITS Pilani Assignment 1 Submission Packaging Script (ITAssist).

Verifies all required deliverables (executed notebook, exported PDF, all 5 BITS
Remote Lab screenshots, code, data, traces, figures, and governance docs), scans
for leaked credentials/secrets, excludes build/cache/git artifacts, and creates
ONE submission zip named:
    <Group>_<RegNo>_<Firstname>_NLP_Assignment1_<PS>.zip
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import List, Set

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_SCREENSHOTS = [
    "screenshots/task1_remotelab_execution.png",
    "screenshots/task2_remotelab_execution.png",
    "screenshots/task3_remotelab_execution.png",
    "screenshots/task4_remotelab_execution.png",
    "screenshots/task5_remotelab_execution.png",
]

REQUIRED_PATHS = [
    "notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb",
    "data",
    "src",
    "outputs/traces",
    "outputs/figures",
    "requirements.txt",
    "README.md",
    "docs/team_contribution.md",
    "docs/genai_disclosure.md",
]

EXCLUDED_DIR_NAMES: Set[str] = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
    ".mypy_cache",
}

EXCLUDED_FILE_NAMES: Set[str] = {
    ".env",
    ".DS_Store",
    "embeddings_cache.npz",
}

TEXT_SCAN_SUFFIXES: Set[str] = {
    ".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".ipynb", ".yml", ".yaml", ".sh",
}

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"),
    re.compile(r"(?:OPENAI|GEMINI|ANTHROPIC|HF)_API_KEY\s*=\s*['\"]?[A-Za-z0-9_\-]{12,}"),
]


def _is_excluded(rel_path: Path) -> bool:
    if any(part in EXCLUDED_DIR_NAMES for part in rel_path.parts):
        return True
    if rel_path.name in EXCLUDED_FILE_NAMES:
        return True
    if rel_path.suffix == ".pyc":
        return True
    return False


def _scan_for_secrets(files: List[Path]) -> List[str]:
    findings: List[str] = []
    for path in files:
        if path.suffix.lower() not in TEXT_SCAN_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                findings.append(f"{path.relative_to(REPO_ROOT)} matched {pat.pattern}")
    return findings


def collect_submission_files(pdf_path: Path) -> tuple[List[Path], List[str]]:
    missing: List[str] = []

    for rel in REQUIRED_PATHS:
        p = REPO_ROOT / rel
        if not p.exists():
            missing.append(rel)

    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        missing.append(str(pdf_path.relative_to(REPO_ROOT)) if pdf_path.is_relative_to(REPO_ROOT) else str(pdf_path))

    for ss in REQUIRED_SCREENSHOTS:
        p = REPO_ROOT / ss
        if not p.exists() or p.stat().st_size == 0:
            missing.append(ss)

    # Validate notebook JSON integrity
    nb_path = REPO_ROOT / "notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb"
    if nb_path.exists():
        try:
            json.loads(nb_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            missing.append(f"INVALID_NOTEBOOK_JSON: {exc}")

    # Collect all clean files under required roots
    include_roots = [
        REPO_ROOT / "notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb",
        pdf_path,
        REPO_ROOT / "screenshots",
        REPO_ROOT / "data",
        REPO_ROOT / "src",
        REPO_ROOT / "outputs/traces",
        REPO_ROOT / "outputs/figures",
        REPO_ROOT / "requirements.txt",
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs/team_contribution.md",
        REPO_ROOT / "docs/genai_disclosure.md",
    ]

    collected: List[Path] = []
    seen: Set[Path] = set()

    for target in include_roots:
        if not target.exists():
            continue
        if target.is_file():
            rel = target.relative_to(REPO_ROOT) if target.is_relative_to(REPO_ROOT) else Path(target.name)
            if not _is_excluded(rel) and target.resolve() not in seen:
                collected.append(target)
                seen.add(target.resolve())
        else:
            for child in sorted(target.rglob("*")):
                if not child.is_file():
                    continue
                rel = child.relative_to(REPO_ROOT)
                if _is_excluded(rel) or child.resolve() in seen:
                    continue
                collected.append(child)
                seen.add(child.resolve())

    return collected, missing


def build_zip_name(group: str, regno: str, firstname: str, ps: str) -> str:
    clean = lambda s: re.sub(r"[^A-Za-z0-9\-]", "", s.strip())
    return f"{clean(group)}_{clean(regno)}_{clean(firstname)}_NLP_Assignment1_{clean(ps)}.zip"


def _scan_for_mock_traces(files: List[Path]) -> List[str]:
    """Ensure final Remote Lab traces do not contain offline-hash or pytest-mock markers."""
    findings: List[str] = []
    markers = ("offline-hash-256d-fallback", "mock-offline-pytest-v1")
    for path in files:
        if "outputs/traces" not in str(path.as_posix()):
            continue
        if path.suffix.lower() not in {".csv", ".json", ".jsonl"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for marker in markers:
            if marker in text:
                findings.append(f"{path.relative_to(REPO_ROOT)} contains non-Remote-Lab marker '{marker}'")
    return findings


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify and package BITS Pilani NLP Assignment 1 submission into ONE clean zip."
    )
    parser.add_argument("--group", required=True, help="Group identifier (e.g., Group12)")
    parser.add_argument("--regno", required=True, help="Student registration number (e.g., 2024AA05123)")
    parser.add_argument("--firstname", required=True, help="Student first name (e.g., Manish)")
    parser.add_argument(
        "--ps",
        default="PS1",
        choices=["PS1", "PS2"],
        help="Problem statement code (defaults to PS1 per BITS template; pass --ps PS2 for ITAssist).",
    )
    parser.add_argument(
        "--pdf",
        default="notebooks/Assignment1_PS2_Hybrid_Assistant.pdf",
        help="Path to the exported notebook PDF (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory where the submission zip will be written.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all completeness and secret checks without writing the zip archive.",
    )
    args = parser.parse_args(argv)

    pdf_path = Path(args.pdf)
    if not pdf_path.is_absolute():
        pdf_path = REPO_ROOT / pdf_path

    files, missing = collect_submission_files(pdf_path)
    secret_hits = _scan_for_secrets(files)
    mock_hits = _scan_for_mock_traces(files)

    zip_filename = build_zip_name(args.group, args.regno, args.firstname, args.ps)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_zip = out_dir / zip_filename

    print(f"Target archive : {out_zip}")
    print(f"Clean files    : {len(files)}")

    if secret_hits:
        print("\n[FAIL] Secret patterns detected — packaging aborted:")
        for hit in secret_hits:
            print(f"  - {hit}")
        return 2

    if mock_hits:
        print("\n[FAIL] Offline/mock trace markers detected — re-run notebook in BITS Remote Lab first:")
        for hit in mock_hits:
            print(f"  - {hit}")
        return 3

    if missing:
        print("\n[FAIL] Missing required Remote Lab / submission deliverables:")
        for item in missing:
            print(f"  - {item}")
        return 1

    if args.dry_run:
        print("\n[PASS] Dry run succeeded: all deliverables present and zero secrets found.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in files:
            arcname = (
                str(fpath.relative_to(REPO_ROOT))
                if fpath.is_relative_to(REPO_ROOT)
                else fpath.name
            )
            zf.write(fpath, arcname=arcname)

    print(f"\n[PASS] Created submission archive: {out_zip} ({out_zip.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
