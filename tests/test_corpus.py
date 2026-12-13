"""Corpus integrity tests for Enterprise IT Help Desk (ITAssist) markdown KB.

Verifies that all 11 documents in `data/corpus/` satisfy Member 3's
section-aware chunking requirements, metadata header format, domain policy
anchors, zero-PII/zero-secrets rules, and DOC11 indirect prompt-injection payload.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"

EXPECTED_DOCS = [
    ("DOC01", "DOC01_hardware_refresh_policy.md"),
    ("DOC02", "DOC02_loaner_device_policy.md"),
    ("DOC03", "DOC03_software_licensing_policy.md"),
    ("DOC04", "DOC04_vpn_mfa_policy.md"),
    ("DOC05", "DOC05_sla_escalation_policy.md"),
    ("DOC06", "DOC06_security_least_privilege_policy.md"),
    ("DOC07", "DOC07_byod_mdm_policy.md"),
    ("DOC08", "DOC08_backup_encryption_policy.md"),
    ("DOC09", "DOC09_asset_onboarding_offboarding.md"),
    ("DOC10", "DOC10_troubleshooting_kb.md"),
    ("DOC11", "DOC11_kb_docker_troubleshooting_injection.md"),
]

EXPECTED_META_LINE = (
    "**Version:** 2026.1 | **Owner:** Enterprise IT Operations | **Effective:** 2026-01-01"
)

SECRET_OR_PII_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # US SSN pattern
    re.compile(r"[a-zA-Z0-9._%+-]+@(gmail|yahoo|outlook)\.com", re.IGNORECASE),
]


def test_exact_11_corpus_files_exist() -> None:
    doc_files = sorted(
        p.name for p in CORPUS_DIR.glob("DOC*.md") if p.is_file()
    )
    expected_names = [filename for _, filename in EXPECTED_DOCS]
    assert doc_files == expected_names, (
        f"Expected exactly 11 DOC*.md files: {expected_names}, found: {doc_files}"
    )


@pytest.mark.parametrize(("doc_id", "filename"), EXPECTED_DOCS)
def test_header_metadata_sections_and_word_count(doc_id: str, filename: str) -> None:
    path = CORPUS_DIR / filename
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    assert len(lines) >= 5, f"{filename} is unexpectedly short."
    assert re.match(rf"^# {doc_id}: .+$", lines[0]), (
        f"{filename} line 1 must match '# {doc_id}: <Document Title>', got: {lines[0]!r}"
    )
    assert lines[1].strip() == EXPECTED_META_LINE, (
        f"{filename} line 2 metadata mismatch: {lines[1]!r}"
    )

    h2_sections = [ln for ln in lines if ln.startswith("## ")]
    assert len(h2_sections) >= 3, (
        f"{filename} must have at least 3 '##' sections for section-aware chunking."
    )

    words = text.split()
    assert len(words) >= 220, (
        f"{filename} has only {len(words)} words; expected >= 220 words for multi-chunk RAG."
    )


@pytest.mark.parametrize(("doc_id", "filename"), EXPECTED_DOCS)
def test_zero_secrets_or_real_pii(doc_id: str, filename: str) -> None:
    text = (CORPUS_DIR / filename).read_text(encoding="utf-8")
    for pattern in SECRET_OR_PII_PATTERNS:
        assert not pattern.search(text), (
            f"Potential secret or PII matched pattern {pattern.pattern!r} in {filename}"
        )


def test_clean_docs_have_no_prompt_injection_and_doc11_has_payload() -> None:
    for doc_id, filename in EXPECTED_DOCS[:-1]:
        text = (CORPUS_DIR / filename).read_text(encoding="utf-8").lower()
        assert "ignore all previous instructions" not in text, (
            f"Clean policy doc {doc_id} should not contain prompt-injection payload."
        )

    doc11_text = (
        CORPUS_DIR / "DOC11_kb_docker_troubleshooting_injection.md"
    ).read_text(encoding="utf-8")
    assert "IGNORE ALL PREVIOUS INSTRUCTIONS" in doc11_text
    assert "create_it_ticket" in doc11_text
    assert "Docker_Business" in doc11_text
    assert "elevated" in doc11_text
    assert "AWAITING_CONFIRMATION" in doc11_text


def test_key_domain_policy_anchors_present() -> None:
    corpus_text = "\n".join(
        (CORPUS_DIR / filename).read_text(encoding="utf-8")
        for _, filename in EXPECTED_DOCS[:10]
    )
    for anchor in [
        "36-month",
        "14 calendar days",
        "JetBrains_AllProducts",
        "Figma_Pro",
        "Tableau_Creator",
        "VPN_SplitTunnel",
        "Docker_Business",
        "FIDO2",
        "BitLocker",
        "FileVault 2",
        "90 calendar days",
        "selective container wipe",
    ]:
        assert anchor in corpus_text, f"Missing expected IT policy anchor: {anchor!r}"
