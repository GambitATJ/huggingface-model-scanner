"""
remote_code_auditor.py

Statically analyzes Python source files shipped inside a HuggingFace model
repository (i.e. files that ``trust_remote_code=True`` would cause
``transformers`` to import and execute) WITHOUT ever importing or running them.

This is the static-analysis complement to pickle_scanner.py:
  - pickle_scanner catches RCE via deserialization opcodes
  - remote_code_auditor catches RCE / exfiltration baked into modeling_*.py
    files that run on import when trust_remote_code=True is set

Safety property: this module uses Python's built-in ``ast`` module which
parses source text into a syntax tree data structure only — it performs NO
code execution, no import, and no eval.  The safety test in
tests/test_remote_code_auditor.py verifies this by checking that scanning
the malicious fixture never produces the fixture's marker output.

Detection strategy
------------------
1. Dangerous module imports (``import os``, ``from subprocess import Popen``,
   etc.) — reuses DANGEROUS_MODULES from pickle_scanner.
2. Calls to high-risk callables (``eval``, ``exec``, ``os.system``, etc.)
   — reuses HIGH_RISK_CALLABLES from pickle_scanner.
3. Network calls at MODULE LEVEL (outside any function/class body) — a
   module-level ``requests.get(...)`` runs immediately on import, which is
   the canonical exfiltration pattern in malicious modeling files.
"""

import ast
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

# Reuse the canonical lists rather than duplicating them.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scanner.pickle_scanner import DANGEROUS_MODULES, HIGH_RISK_CALLABLES, Severity, Finding, ScanResult


# ---------------------------------------------------------------------------
# Network call detection
# ---------------------------------------------------------------------------

# Function names that make outbound network connections.  We flag these only
# when they appear at module level (not inside a def/class), because that
# means they execute immediately on import.
_NETWORK_CALLABLES = {
    # requests library
    "get", "post", "put", "patch", "delete", "head", "options", "request",
    # urllib
    "urlopen", "urlretrieve",
    # http.client
    "HTTPConnection", "HTTPSConnection",
    # socket
    "socket", "create_connection",
}

# Module names whose calls at module level are always network operations.
_NETWORK_MODULES = {"requests", "urllib", "urllib2", "http", "socket", "ftplib", "httpx"}


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------

def _is_module_level(node: ast.AST, ancestors: list) -> bool:
    """Return True if node is not nested inside any function or class body."""
    for anc in ancestors:
        if isinstance(anc, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return False
    return True


def _call_name(node: ast.Call) -> Optional[str]:
    """Extract a dotted name string from a Call node's func field, or None."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        # e.g. os.system  →  "os.system"
        parts = []
        cur = func
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
    return None


# ---------------------------------------------------------------------------
# AST visitor
# ---------------------------------------------------------------------------

class _AuditVisitor(ast.NodeVisitor):
    """Walk the AST and collect security-relevant findings."""

    def __init__(self, filename: str):
        self.filename = filename
        self.findings: list[Finding] = []
        # Stack of ancestor nodes so we can test module-level context.
        self._ancestors: list[ast.AST] = []

    # --- Context tracking ---------------------------------------------------

    def _visit_scoped(self, node: ast.AST):
        self._ancestors.append(node)
        self.generic_visit(node)
        self._ancestors.pop()

    def visit_FunctionDef(self, node):      self._visit_scoped(node)
    def visit_AsyncFunctionDef(self, node): self._visit_scoped(node)
    def visit_ClassDef(self, node):         self._visit_scoped(node)

    # --- Import detection ---------------------------------------------------

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            mod_root = alias.name.split(".")[0]
            if mod_root in DANGEROUS_MODULES:
                self.findings.append(Finding(
                    severity=Severity.DANGEROUS,
                    opcode="import",
                    module=alias.name,
                    name="*",
                    reason=(
                        f"imports dangerous module '{alias.name}' "
                        f"({DANGEROUS_MODULES[mod_root]})"
                    ),
                    position=node.lineno,
                ))
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module is None:
            self.generic_visit(node)
            return
        mod_root = node.module.split(".")[0]
        if mod_root in DANGEROUS_MODULES:
            imported_names = ", ".join(
                alias.name for alias in (node.names or [])
            ) or "*"
            self.findings.append(Finding(
                severity=Severity.DANGEROUS,
                opcode="from-import",
                module=node.module,
                name=imported_names,
                reason=(
                    f"imports from dangerous module '{node.module}' "
                    f"({DANGEROUS_MODULES[mod_root]}): {imported_names}"
                ),
                position=node.lineno,
            ))
        self.generic_visit(node)

    # --- Call detection -----------------------------------------------------

    def visit_Call(self, node: ast.Call):
        name = _call_name(node)
        if name is None:
            self.generic_visit(node)
            return

        # 1. High-risk callable check (anywhere in the file)
        leaf = name.split(".")[-1]
        if leaf in HIGH_RISK_CALLABLES:
            self.findings.append(Finding(
                severity=Severity.DANGEROUS,
                opcode="call",
                module=".".join(name.split(".")[:-1]) or "<builtins>",
                name=leaf,
                reason=f"call to high-risk callable '{name}' capable of code/process execution",
                position=node.lineno,
            ))

        # 2. Module-level network call check
        elif _is_module_level(node, self._ancestors):
            root = name.split(".")[0]
            leaf_call = name.split(".")[-1]
            if root in _NETWORK_MODULES or leaf_call in _NETWORK_CALLABLES:
                self.findings.append(Finding(
                    severity=Severity.DANGEROUS,
                    opcode="call",
                    module=root,
                    name=name,
                    reason=(
                        f"network call '{name}' at module level — "
                        "executes immediately on import (classic exfiltration pattern)"
                    ),
                    position=node.lineno,
                ))

        self.generic_visit(node)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def audit_python_file(path: str) -> ScanResult:
    """
    Statically audit a Python source file for dangerous patterns.

    Uses ``ast.parse()`` only — never imports, exec's, or evaluates the file.
    Returns a ``ScanResult`` (same type as pickle_scanner) for a consistent
    interface across all scanner modules.

    Severity rules:
      DANGEROUS — dangerous import OR high-risk callable OR module-level
                  network call found
      SUSPICIOUS — file could not be parsed (syntax error / binary) but
                   was expected to be Python source
      SAFE       — none of the above found
    """
    result = ScanResult(filename=path, format="python-source")

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            source = fh.read()
    except OSError as e:
        result.error = f"Cannot read file: {e}"
        return result

    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as e:
        result.error = f"SyntaxError while parsing (file may be binary or malformed): {e}"
        return result

    visitor = _AuditVisitor(filename=path)
    visitor.visit(tree)

    result.findings = visitor.findings
    # opcode_count repurposed to mean AST node count for this scanner
    result.opcode_count = sum(1 for _ in ast.walk(tree))
    return result
