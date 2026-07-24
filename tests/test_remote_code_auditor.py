"""
test_remote_code_auditor.py

Tests for the static Python source auditor.

Run with: pytest tests/test_remote_code_auditor.py -v

Design mirrors test_pickle_scanner.py:
  - benign file scans clean
  - malicious file is flagged DANGEROUS
  - safety test asserts the malicious fixture is NEVER executed (only parsed)
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scanner.remote_code_auditor import audit_python_file
from scanner.pickle_scanner import Severity

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "samples")


def test_benign_modeling_is_safe():
    """A harmless fake modeling file with only numpy usage should scan clean."""
    result = audit_python_file(os.path.join(SAMPLES, "benign_modeling.py"))
    assert result.error is None, f"Unexpected parse error: {result.error}"
    assert result.severity == Severity.SAFE, (
        f"Expected SAFE, got {result.severity}. Findings: {result.findings}"
    )
    assert len(result.findings) == 0


def test_malicious_modeling_flagged_dangerous():
    """The malicious fixture contains os.system(), subprocess, and exec —
    all should be detected as DANGEROUS."""
    result = audit_python_file(os.path.join(SAMPLES, "malicious_modeling.py"))
    assert result.error is None, f"Parse failed: {result.error}"
    assert result.severity == Severity.DANGEROUS, (
        f"Expected DANGEROUS, got {result.severity}. Findings: {result.findings}"
    )
    # Verify specific patterns were caught
    modules_found = {f.module for f in result.findings}
    names_found = {f.name for f in result.findings}
    assert any("os" in m for m in modules_found), (
        "Should have flagged 'import os'"
    )
    assert any("system" in n for n in names_found), (
        "Should have flagged os.system() call"
    )


def test_malicious_modeling_catches_exec():
    """The malicious fixture has exec() inside a class — should be caught
    regardless of nesting level."""
    result = audit_python_file(os.path.join(SAMPLES, "malicious_modeling.py"))
    exec_findings = [f for f in result.findings if f.name in ("exec", "system", "check_output")]
    assert len(exec_findings) > 0, (
        "Expected at least one exec/system/check_output finding"
    )


def test_never_executes_payload(capsys):
    """CRITICAL SAFETY PROPERTY: scanning the malicious fixture must NOT print
    'audit-test-marker' (which only os.system('echo audit-test-marker')
    actually executing would produce).  If this test fails, the auditor
    is running code instead of parsing it — that would be a security bug."""
    audit_python_file(os.path.join(SAMPLES, "malicious_modeling.py"))
    captured = capsys.readouterr()
    assert "audit-test-marker" not in captured.out, (
        "SAFETY VIOLATION: auditor appears to have executed the malicious payload!"
    )
    assert "audit-test-marker" not in captured.err, (
        "SAFETY VIOLATION: auditor appears to have executed the malicious payload!"
    )


def test_audit_result_never_raises_on_garbage_bytes():
    """Auditor must not crash on a file full of random bytes (binary model
    files sometimes have a .py extension — handle gracefully)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="wb") as f:
        f.write(os.urandom(512))
        path = f.name
    try:
        result = audit_python_file(path)  # must not raise
        assert result is not None
        # Binary garbage should either parse-error (SUSPICIOUS) or be safe;
        # it must not crash the process.
    finally:
        os.unlink(path)


def test_audit_result_never_raises_on_missing_file():
    """Auditor must return a result (not raise) for a non-existent file."""
    result = audit_python_file("/nonexistent/path/to/missing.py")
    assert result is not None
    assert result.error is not None
