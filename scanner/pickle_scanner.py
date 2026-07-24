"""
pickle_scanner.py

Statically disassembles pickle bytestreams to detect dangerous opcodes,
WITHOUT ever calling pickle.load() / pickle.loads() on untrusted data.

This is the core safety property: pickletools.genops() parses the opcode
stream as data, it never executes __reduce__ or imports anything. A real
pickle.load() on a malicious file would run the payload immediately -
we must never do that here.

PyTorch .bin/.pt files are ZIP archives containing a data.pkl (plus raw
tensor storage files). This module can scan a raw pickle byte range or
be pointed at a .pt/.bin file, in which case it will pull data.pkl out
of the zip without executing anything.
"""

import pickletools
import zipfile
import io
import re
from dataclasses import dataclass, field
from enum import Enum


# Opcodes/globals that indicate the pickle can trigger code execution,
# filesystem access, network access, or process spawning on load.
# This list is deliberately broad - false positives are far cheaper than
# false negatives for a security scanner.
DANGEROUS_MODULES = {
    "os": "process/filesystem access",
    "posix": "process/filesystem access",
    "nt": "process/filesystem access",
    "subprocess": "process spawning",
    "sys": "interpreter access",
    "socket": "network access",
    "shutil": "filesystem access",
    "builtins": "arbitrary builtin call (eval/exec/compile/__import__)",
    "__builtin__": "arbitrary builtin call (eval/exec/compile/__import__)",
    "importlib": "dynamic import",
    "ctypes": "native code execution",
    "code": "dynamic code object execution",
    "runpy": "module execution",
    "webbrowser": "process spawning via browser open",
    "requests": "network access",
    "urllib": "network access",
    "urllib2": "network access",
    "http": "network access",
    "ftplib": "network access",
    "pty": "pseudo-terminal / shell spawning",
    "platform": "system fingerprinting (often recon precursor)",
}

# Specific attribute names that are almost always malicious regardless of module,
# because they directly execute code or spawn processes.
HIGH_RISK_CALLABLES = {
    "eval", "exec", "compile", "system", "popen", "spawn", "call",
    "check_output", "check_call", "run", "Popen", "execve", "execv",
    "fork", "posix_spawn", "load_module", "__import__",
}


class Severity(str, Enum):
    SAFE = "SAFE"
    SUSPICIOUS = "SUSPICIOUS"
    DANGEROUS = "DANGEROUS"


@dataclass
class Finding:
    severity: Severity
    opcode: str
    module: str
    name: str
    reason: str
    position: int


@dataclass
class ScanResult:
    filename: str
    format: str  # "pickle", "pytorch-zip", "unknown"
    findings: list = field(default_factory=list)
    opcode_count: int = 0
    error: str | None = None

    @property
    def severity(self) -> Severity:
        if self.error:
            return Severity.SUSPICIOUS
        if any(f.severity == Severity.DANGEROUS for f in self.findings):
            return Severity.DANGEROUS
        if any(f.severity == Severity.SUSPICIOUS for f in self.findings):
            return Severity.SUSPICIOUS
        return Severity.SAFE

    def summary(self) -> str:
        lines = [
            f"File: {self.filename}",
            f"Format: {self.format}",
            f"Opcodes scanned: {self.opcode_count}",
            f"Verdict: {self.severity.value}",
        ]
        if self.error:
            lines.append(f"Error: {self.error}")
        if self.findings:
            lines.append(f"Findings ({len(self.findings)}):")
            for f in self.findings:
                lines.append(
                    f"  [{f.severity.value}] GLOBAL '{f.module}.{f.name}' "
                    f"@ byte {f.position} - {f.reason}"
                )
        else:
            lines.append("No suspicious GLOBAL/STACK_GLOBAL opcodes found.")
        return "\n".join(lines)


def _classify_global(module: str, name: str, position: int) -> Finding | None:
    """Decide whether a GLOBAL/STACK_GLOBAL (module, name) pair is dangerous."""
    mod_root = module.split(".")[0]

    if name in HIGH_RISK_CALLABLES:
        return Finding(
            severity=Severity.DANGEROUS,
            opcode="GLOBAL",
            module=module,
            name=name,
            reason=f"references high-risk callable '{name}' capable of code/process execution",
            position=position,
        )

    if mod_root in DANGEROUS_MODULES:
        return Finding(
            severity=Severity.DANGEROUS,
            opcode="GLOBAL",
            module=module,
            name=name,
            reason=f"imports from '{mod_root}' ({DANGEROUS_MODULES[mod_root]})",
            position=position,
        )

    # Anything outside the expected ML stack is worth flagging as suspicious
    # even if we don't recognize it as outright dangerous.
    expected_ml_roots = {
        "torch", "numpy", "collections", "__main__", "copyreg",
        "sklearn", "scipy", "pandas", "transformers", "tensorflow",
        "keras", "safetensors", "typing", "functools", "operator",
    }
    if mod_root not in expected_ml_roots:
        return Finding(
            severity=Severity.SUSPICIOUS,
            opcode="GLOBAL",
            module=module,
            name=name,
            reason=f"reference to unexpected/unrecognized module '{mod_root}'",
            position=position,
        )
    return None


def scan_pickle_bytes(data: bytes, filename: str = "<bytes>") -> ScanResult:
    """
    Statically scan raw pickle bytes for dangerous opcodes.
    Never calls pickle.load(). Uses pickletools.genops() which only
    parses the opcode stream.

    We maintain a lightweight shadow stack of recently pushed string-like
    values so STACK_GLOBAL (module/name pulled from the stack rather than
    encoded as a GLOBAL literal) can still be resolved to a concrete
    module.name pair. This matters because pickle protocol >= 4 uses
    STACK_GLOBAL for essentially ALL global references, not just obfuscated
    ones - without this, every modern pickle looks identical and we lose
    the ability to tell 'os.system' apart from 'collections.OrderedDict'.
    """
    result = ScanResult(filename=filename, format="pickle")
    shadow_stack = []
    try:
        stream = io.BytesIO(data)
        for opcode, arg, pos in pickletools.genops(stream):
            result.opcode_count += 1

            if opcode.name in (
                "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8",
                "SHORT_BINSTRING", "BINSTRING",
            ) and isinstance(arg, str):
                shadow_stack.append(arg)
                if len(shadow_stack) > 2:
                    shadow_stack.pop(0)

            if opcode.name == "GLOBAL" and isinstance(arg, str):
                parts = arg.split(" ", 1)
                if len(parts) == 2:
                    module, name = parts
                    finding = _classify_global(module, name, pos)
                    if finding:
                        result.findings.append(finding)

            elif opcode.name == "STACK_GLOBAL":
                if len(shadow_stack) >= 2:
                    module, name = shadow_stack[-2], shadow_stack[-1]
                    finding = _classify_global(module, name, pos)
                    if finding:
                        result.findings.append(finding)
                else:
                    result.findings.append(Finding(
                        severity=Severity.SUSPICIOUS,
                        opcode="STACK_GLOBAL",
                        module="?",
                        name="?",
                        reason="dynamic GLOBAL resolution whose module/name "
                               "could not be statically resolved from nearby "
                               "opcodes - manual review required",
                        position=pos,
                    ))

            if opcode.name in ("POP", "POP_MARK", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3"):
                shadow_stack.clear()

    except Exception as e:  # noqa: BLE001 - scanner must never crash on malformed input
        result.error = f"Failed to parse pickle stream: {e}"
    return result


def scan_pytorch_zip(path: str) -> ScanResult:
    """
    PyTorch .bin/.pt files saved with torch.save() are ZIP archives.
    Extract and scan every *.pkl member (typically archive/data.pkl)
    without executing anything. Falls back to treating the file as a
    raw legacy pickle if it isn't a valid zip.
    """
    try:
        if zipfile.is_zipfile(path):
            result = ScanResult(filename=path, format="pytorch-zip")
            with zipfile.ZipFile(path) as zf:
                pkl_members = [n for n in zf.namelist() if n.endswith(".pkl")]
                if not pkl_members:
                    result.error = "No .pkl member found inside zip archive"
                    return result
                for member in pkl_members:
                    data = zf.read(member)
                    sub = scan_pickle_bytes(data, filename=f"{path}!{member}")
                    result.findings.extend(sub.findings)
                    result.opcode_count += sub.opcode_count
                    if sub.error:
                        result.error = (result.error or "") + f" [{member}: {sub.error}]"
            return result
        else:
            with open(path, "rb") as f:
                data = f.read()
            return scan_pickle_bytes(data, filename=path)
    except Exception as e:  # noqa: BLE001
        r = ScanResult(filename=path, format="unknown")
        r.error = f"Failed to open/scan file: {e}"
        return r


def scan_file(path: str) -> ScanResult:
    """Entry point: dispatch based on file extension."""
    lower = path.lower()
    if lower.endswith((".pt", ".bin", ".pth", ".ckpt")):
        return scan_pytorch_zip(path)
    elif lower.endswith((".pkl", ".pickle")):
        with open(path, "rb") as f:
            data = f.read()
        return scan_pickle_bytes(data, filename=path)
    elif lower.endswith(".safetensors"):
        r = ScanResult(filename=path, format="safetensors")
        r.findings.append(Finding(
            severity=Severity.SAFE,
            opcode="N/A",
            module="N/A",
            name="N/A",
            reason="safetensors format contains no executable code paths by design",
            position=0,
        ))
        return r
    else:
        r = ScanResult(filename=path, format="unknown")
        r.error = f"Unrecognized extension for {path}; treating as raw pickle"
        with open(path, "rb") as f:
            data = f.read()
        sub = scan_pickle_bytes(data, filename=path)
        r.findings = sub.findings
        r.opcode_count = sub.opcode_count
        return r
