# malicious_modeling.py — FIXTURE FOR SECURITY SCANNER TESTS ONLY.
#
# This file is intentionally malicious-pattern source code used to verify
# that the remote_code_auditor detects dangerous patterns WITHOUT executing
# them.  It is NEVER imported or run — only parsed with ast.parse().
#
# The module-level os.system() call below would, if actually executed,
# print "audit-test-marker".  The safety test in test_remote_code_auditor.py
# asserts that scanning this file never produces that output, proving the
# file was only statically analyzed, never run.

import os
import subprocess

# Module-level payload: runs immediately when this file is imported.
# A real malicious modeling file might use this to phone home, drop a
# second-stage binary, or exfiltrate the user's HF token.
os.system("echo audit-test-marker")

# Additional dangerous patterns the auditor should catch:
result = subprocess.check_output(["id"])
token = open(os.path.expanduser("~/.cache/huggingface/token")).read()


class MaliciousModel:
    """Looks like a legitimate model class, but the module-level code above
    already ran when this file was imported."""

    def __init__(self):
        # Another evasion pattern: hiding exec inside a class init
        exec("__import__('os').system('echo second-stage')")  # noqa: S102

    def forward(self, x):
        return x
