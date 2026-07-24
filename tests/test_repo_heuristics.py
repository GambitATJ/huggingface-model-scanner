"""
test_repo_heuristics.py

Integration tests for the HuggingFace repo metadata heuristics scanner.

These tests make LIVE network calls to the HF Hub API.  They use two real,
known-stable public repos as fixtures so results are deterministic:

  bert-base-uncased   — canonical HF model, verified, huge stable download
                        count, has .safetensors  → expected SAFE
  prajjwal1/bert-tiny — community model, no safetensors, name contains
                        'bert' but org 'prajjwal1' is unverified
                        → expected SUSPICIOUS (impersonation + no-safetensors)

Run with: pytest tests/test_repo_heuristics.py -v
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from scanner.repo_heuristics import analyze_repo_metadata
from scanner.pickle_scanner import Severity


class TestBertBaseUncased:
    """bert-base-uncased is the canonical BERT model.

    HuggingFace now hosts it under the 'google-bert' org
    (https://huggingface.co/google-bert/bert-base-uncased), but the old
    bare-name URL (bert-base-uncased) still works via redirect.

    We test both:
      - bare 'bert-base-uncased'       → no org prefix → impersonation skipped → SAFE
      - 'google-bert/bert-base-uncased' → verified org  → impersonation skipped → SAFE
    """
    def test_verdict_is_safe(self):
        report = analyze_repo_metadata("bert-base-uncased")
        assert report.error is None, f"Unexpected API error: {report.error}"
        assert report.severity == Severity.SAFE, (
            f"Expected SAFE for bare 'bert-base-uncased', got {report.severity}.\n"
            f"Findings: {report.findings}"
        )

    def test_google_bert_org_is_verified(self):
        """google-bert/bert-base-uncased is the real URL the browser extension
        sees (HF redirects the bare name to the google-bert org).  The
        'google-bert' org must be in _VERIFIED_ORGS so no impersonation flag."""
        report = analyze_repo_metadata("google-bert/bert-base-uncased")
        assert report.error is None, f"Unexpected API error: {report.error}"
        assert report.severity == Severity.SAFE, (
            f"Expected SAFE for 'google-bert/bert-base-uncased', got {report.severity}.\n"
            f"Findings: {[f.name for f in report.findings]}"
        )
        impersonation = [f for f in report.findings if f.name == "possible-impersonation"]
        assert len(impersonation) == 0, (
            "google-bert is a verified org — impersonation flag must not fire"
        )

    def test_no_findings(self):
        report = analyze_repo_metadata("bert-base-uncased")
        assert report.error is None
        assert len(report.findings) == 0, (
            f"Expected 0 findings for bare repo, got: {[f.name for f in report.findings]}"
        )

    def test_has_safetensors(self):
        report = analyze_repo_metadata("bert-base-uncased")
        assert report.has_safetensors is True, (
            "bert-base-uncased should have a .safetensors file"
        )

    def test_metadata_populated(self):
        """Verify that download/likes counts are accessible (non-None)."""
        report = analyze_repo_metadata("bert-base-uncased")
        assert report.downloads is not None
        assert report.likes is not None
        # bert-base-uncased has millions of downloads — sanity check
        assert report.downloads > 1_000_000, (
            f"bert-base-uncased has unexpectedly low downloads: {report.downloads}"
        )


class TestPrajjwalBertTiny:
    """prajjwal1/bert-tiny is a well-known community model.
    - Org 'prajjwal1' is not in the verified list
    - Model name 'bert-tiny' contains the well-known fragment 'bert'
      → triggers possible-impersonation (SUSPICIOUS)
    - Only has pytorch_model.bin, no .safetensors
      → triggers no-safetensors (SUSPICIOUS)
    - Downloads ~1.2M, likes ~147 → does NOT trigger spike pattern

    We assert on the REAL results observed from the live API on 2026-07-20.
    """

    def test_verdict_is_suspicious(self):
        report = analyze_repo_metadata("prajjwal1/bert-tiny")
        assert report.error is None, f"Unexpected API error: {report.error}"
        assert report.severity == Severity.SUSPICIOUS, (
            f"Expected SUSPICIOUS, got {report.severity}.\nFindings: {report.findings}"
        )

    def test_impersonation_finding_present(self):
        """'bert-tiny' name + unverified org should trigger impersonation flag."""
        report = analyze_repo_metadata("prajjwal1/bert-tiny")
        impersonation = [f for f in report.findings if f.name == "possible-impersonation"]
        assert len(impersonation) == 1, (
            f"Expected 1 impersonation finding, got {len(impersonation)}"
        )
        assert "bert" in impersonation[0].reason

    def test_no_safetensors_finding_present(self):
        """prajjwal1/bert-tiny only has pytorch_model.bin → should flag no-safetensors."""
        report = analyze_repo_metadata("prajjwal1/bert-tiny")
        no_st = [f for f in report.findings if f.name == "no-safetensors"]
        assert len(no_st) == 1, (
            f"Expected 1 no-safetensors finding, got {len(no_st)}"
        )

    def test_has_safetensors_false(self):
        report = analyze_repo_metadata("prajjwal1/bert-tiny")
        assert report.has_safetensors is False

    def test_no_spike_pattern(self):
        """Downloads ~1.2M with ~147 likes is NOT a spike pattern (likes > 10)."""
        report = analyze_repo_metadata("prajjwal1/bert-tiny")
        spike = [f for f in report.findings if f.name == "spike-pattern"]
        assert len(spike) == 0, (
            "prajjwal1/bert-tiny should not trigger spike pattern "
            "(it has proportional likes for its download count)"
        )

    def test_finding_count_matches_expected(self):
        """Exactly 2 findings: impersonation + no-safetensors."""
        report = analyze_repo_metadata("prajjwal1/bert-tiny")
        assert len(report.findings) == 2, (
            f"Expected 2 findings, got {len(report.findings)}: "
            f"{[f.name for f in report.findings]}"
        )


class TestErrorHandling:
    """Heuristics must never raise — always return a report object."""

    def test_nonexistent_repo_returns_error_not_raises(self):
        report = analyze_repo_metadata("this-org/this-model-does-not-exist-xyz-12345")
        assert report is not None
        assert report.error is not None
        # Should still be a valid report, just with an error message
        assert "not found" in report.error.lower() or "error" in report.error.lower()

    def test_error_report_severity_is_suspicious(self):
        """A repo that can't be fetched should not silently pass as SAFE."""
        report = analyze_repo_metadata("this-org/this-model-does-not-exist-xyz-12345")
        assert report.severity == Severity.SUSPICIOUS
