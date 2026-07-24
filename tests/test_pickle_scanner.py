"""
Automated tests for the pickle scanner.

Run with: pytest tests/test_pickle_scanner.py -v
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scanner.pickle_scanner import scan_file, Severity

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "samples")


def test_benign_pickle_is_safe():
    result = scan_file(os.path.join(SAMPLES, "benign_model_state.pkl"))
    assert result.severity == Severity.SAFE
    assert result.error is None


def test_malicious_pattern_flagged_dangerous():
    result = scan_file(os.path.join(SAMPLES, "malicious_pattern.pkl"))
    assert result.severity == Severity.DANGEROUS
    assert any("system" in f.name for f in result.findings)


def test_obfuscated_stack_global_still_resolved():
    """Protocol 4+ pickles use STACK_GLOBAL for all refs; make sure we
    still resolve module/name via the shadow stack rather than reporting
    a generic unresolved '?' for every modern pickle."""
    result = scan_file(os.path.join(SAMPLES, "obfuscated_pattern.pkl"))
    assert result.severity == Severity.DANGEROUS
    resolved = [f for f in result.findings if f.module != "?"]
    assert len(resolved) > 0, "STACK_GLOBAL should be resolved via shadow stack, not left as '?'"


def test_never_executes_payload(capsys):
    """Critical safety property: scanning the malicious fixture must NOT
    print 'scanner-test-marker' (which only os.system() executing would
    produce). If this test fails, the scanner is unsafe."""
    scan_file(os.path.join(SAMPLES, "malicious_pattern.pkl"))
    captured = capsys.readouterr()
    assert "scanner-test-marker" not in captured.out
    assert "scanner-test-marker" not in captured.err


def test_scan_result_never_raises_on_garbage_bytes():
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        f.write(os.urandom(256))
        path = f.name
    try:
        result = scan_file(path)  # must not raise
        assert result is not None
    finally:
        os.unlink(path)
