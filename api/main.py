"""
api/main.py

FastAPI backend for the HF Model Guard browser extension.

Wraps all four scanner modules behind a single HTTP API:
  - repo_heuristics  (metadata signals, always runs, free)
  - pickle_scanner   (static opcode disassembly for .bin/.pt/.pth/.ckpt)
  - remote_code_auditor (AST analysis for .py files)
  - entropy_scanner  (LSB entropy for .safetensors, capped at 5 files)

Safety invariant maintained: no pickle.load(), no torch.load(), no exec of
any downloaded file.  Weight files are downloaded to a temp directory, scanned
statically, then deleted in a try/finally block regardless of outcome.

Run with:
    uvicorn api.main:app --reload --port 8000
"""

import os
import sys
import tempfile
import shutil
import logging
from typing import Any

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is on path when running as `uvicorn api.main:app`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scanner.pickle_scanner import scan_file as pickle_scan_file, Severity
from scanner.entropy_scanner import analyze_safetensors_file
from scanner.remote_code_auditor import audit_python_file
from scanner.repo_heuristics import analyze_repo_metadata

try:
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import RepositoryNotFoundError, HfHubHTTPError
except ImportError as exc:
    raise RuntimeError("huggingface_hub is required: pip install huggingface_hub") from exc

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App + CORS
# ---------------------------------------------------------------------------

app = FastAPI(
    title="HF Model Guard API",
    description=(
        "Static security scanner for Hugging Face model repositories. "
        "Wraps pickle opcode analysis, LSB entropy detection, Python AST "
        "auditing, and repo-metadata heuristics behind one endpoint."
    ),
    version="0.1.0",
)

# Allow requests from the HF website (user has it open in a tab) and from the
# Chrome extension content script.  chrome-extension://* is matched via regex
# because each extension installation gets a unique ID in its origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://huggingface.co"],
    allow_origin_regex=r"chrome-extension://.*",
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Extensions that carry pickle-based weight data
# ---------------------------------------------------------------------------
_PICKLE_WEIGHT_EXTS = (".bin", ".pt", ".pth", ".ckpt")
_SAFETENSORS_EXT = ".safetensors"
_PYTHON_EXT = ".py"

# Maximum number of safetensors files to entropy-scan per repo.
# Downloading + analyzing large tensor files is slow; a browser extension
# needs to return a verdict in seconds, not minutes.  Repos with many
# safetensors files are almost certainly large multi-shard models where
# steganography on a per-file basis is impractical anyway.
_MAX_SAFETENSORS_FOR_ENTROPY = 5

# Maximum weight file size to download for pickle / entropy scanning.
# Files larger than this are noted as SUSPICIOUS-with-caveat rather than
# timing out the browser extension.  200 MB covers nearly all small/mid
# research models (bert-tiny ~17 MB, distilbert ~255 MB is borderline).
# Very large sharded models (LLaMA, Falcon, etc.) are skipped per-shard.
_MAX_WEIGHT_FILE_SIZE_MB = 200
_MAX_WEIGHT_FILE_SIZE_BYTES = _MAX_WEIGHT_FILE_SIZE_MB * 1024 * 1024


# ---------------------------------------------------------------------------
# Helper: serialise a Finding / EntropyFinding to a plain dict
# ---------------------------------------------------------------------------

def _finding_to_dict(finding: Any, scanner: str, file: str = "") -> dict:
    """Convert any scanner finding to a JSON-serialisable dict."""
    from scanner.pickle_scanner import Finding as PickleFinding
    from scanner.entropy_scanner import EntropyFinding

    if isinstance(finding, PickleFinding):
        return {
            "scanner": scanner,
            "severity": finding.severity.value,
            "file": file,
            "module": finding.module,
            "name": finding.name,
            "reason": finding.reason,
            "position": finding.position,
        }
    if isinstance(finding, EntropyFinding):
        severity = Severity.SUSPICIOUS if finding.anomalous else Severity.SAFE
        return {
            "scanner": scanner,
            "severity": severity.value,
            "file": file,
            "module": "entropy",
            "name": finding.tensor_name,
            "reason": (
                f"Anomalous LSB entropy {finding.lsb_entropy:.3f} "
                f"(expected {finding.expected_range[0]:.2f}–{finding.expected_range[1]:.2f}): "
                f"{finding.note}"
            ) if finding.anomalous else f"LSB entropy {finding.lsb_entropy:.3f} normal",
            "position": 0,
        }
    # Fallback for any other finding type
    return {
        "scanner": scanner,
        "severity": str(getattr(finding, "severity", "UNKNOWN")),
        "file": file,
        "reason": str(finding),
        "position": 0,
    }


def _overall_verdict(severities: list[Severity]) -> str:
    """Priority: DANGEROUS > SUSPICIOUS > SAFE."""
    if Severity.DANGEROUS in severities:
        return "DANGEROUS"
    if Severity.SUSPICIOUS in severities:
        return "SUSPICIOUS"
    return "SAFE"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Liveness check — returns {"status": "ok"}."""
    return {"status": "ok"}


@app.get("/scan")
def scan_repo(repo: str = Query(..., description="HuggingFace repo ID, e.g. prajjwal1/bert-tiny")):
    """
    Full security scan of a HuggingFace model repository.

    Pipeline (in order):
      1. Repo metadata heuristics  (no downloads, always runs)
      2. For each .bin/.pt/.pth/.ckpt file: download to temp → pickle scan → delete
      3. For each .py file: download to temp → AST audit → delete
      4. For each .safetensors file (≤5 total): download to temp → entropy scan → delete

    Returns
    -------
    JSON with keys:
      repo     — the repo ID queried
      verdict  — "SAFE" | "SUSPICIOUS" | "DANGEROUS"
      findings — list of all findings from all scanners, each tagged with
                 which scanner produced it
    """
    all_findings_dicts: list[dict] = []
    all_severities: list[Severity] = []

    # ------------------------------------------------------------------
    # Step a: Repo metadata heuristics (cheap, no file I/O)
    # ------------------------------------------------------------------
    meta_report = analyze_repo_metadata(repo)
    for finding in meta_report.findings:
        all_findings_dicts.append(_finding_to_dict(finding, scanner="repo_heuristics"))
        all_severities.append(finding.severity)

    # ------------------------------------------------------------------
    # Step b: List repo files via HF API
    # ------------------------------------------------------------------
    try:
        api = HfApi()
        info = api.model_info(repo)
    except RepositoryNotFoundError:
        raise HTTPException(status_code=404, detail=f"Repository '{repo}' not found or is private")
    except HfHubHTTPError as exc:
        raise HTTPException(status_code=502, detail=f"HF Hub API error: {exc}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Could not fetch repo info: {exc}")

    siblings = getattr(info, "siblings", None) or []
    # Build (filename, size_bytes) pairs; size may be None for some repos
    sibling_map = {s.rfilename: (getattr(s, "size", None) or 0) for s in siblings}
    file_names = list(sibling_map.keys())

    pickle_files = [f for f in file_names if any(f.endswith(ext) for ext in _PICKLE_WEIGHT_EXTS)]
    py_files = [f for f in file_names if f.endswith(_PYTHON_EXT)]
    safetensors_files = [f for f in file_names if f.endswith(_SAFETENSORS_EXT)]

    # ------------------------------------------------------------------
    # Helper: download one file to a temp dir, scan it, delete immediately
    # ------------------------------------------------------------------
    def _scan_temp_file(remote_filename: str, scan_fn, scanner_label: str):
        """Download remote_filename, run scan_fn(local_path), clean up."""
        tmp_dir = tempfile.mkdtemp(prefix="hfguard_")
        try:
            local_path = hf_hub_download(
                repo_id=repo,
                filename=remote_filename,
                local_dir=tmp_dir,
                repo_type="model",
            )
            result = scan_fn(local_path)
            return result, remote_filename
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to download/scan %s from %s: %s", remote_filename, repo, exc)
            return None, remote_filename
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Step c: Pickle scan each .bin/.pt/.pth/.ckpt file
    # ------------------------------------------------------------------
    for fname in pickle_files:
        fsize = sibling_map.get(fname, 0)
        if fsize > _MAX_WEIGHT_FILE_SIZE_BYTES:
            # File is too large to download in a browser-extension context.
            # Flag as SUSPICIOUS-with-caveat so the user knows it wasn't scanned.
            all_severities.append(Severity.SUSPICIOUS)
            all_findings_dicts.append({
                "scanner": "pickle",
                "severity": "SUSPICIOUS",
                "file": fname,
                "module": "N/A",
                "name": "skipped-too-large",
                "reason": (
                    f"{fname} is {fsize // (1024*1024)} MB — too large to download "
                    f"for real-time scanning (limit {_MAX_WEIGHT_FILE_SIZE_MB} MB). "
                    "Download and scan locally with: python scan_cli.py <file>"
                ),
                "position": 0,
            })
            continue

        result, _ = _scan_temp_file(fname, pickle_scan_file, "pickle")
        if result is None:
            # Download failed — flag as suspicious so we don't silently pass
            all_severities.append(Severity.SUSPICIOUS)
            all_findings_dicts.append({
                "scanner": "pickle",
                "severity": "SUSPICIOUS",
                "file": fname,
                "module": "N/A",
                "name": "download-error",
                "reason": f"Could not download {fname} for scanning",
                "position": 0,
            })
            continue
        for finding in result.findings:
            # Skip the SAFE no-op finding that scan_file() emits for .safetensors
            if finding.severity == Severity.SAFE:
                continue
            all_findings_dicts.append(_finding_to_dict(finding, scanner="pickle", file=fname))
            all_severities.append(finding.severity)
        if result.severity != Severity.SAFE:
            all_severities.append(result.severity)

    # ------------------------------------------------------------------
    # Step d: AST audit each .py file
    # ------------------------------------------------------------------
    for fname in py_files:
        result, _ = _scan_temp_file(fname, audit_python_file, "remote_code")
        if result is None:
            all_severities.append(Severity.SUSPICIOUS)
            all_findings_dicts.append({
                "scanner": "remote_code",
                "severity": "SUSPICIOUS",
                "file": fname,
                "module": "N/A",
                "name": "download-error",
                "reason": f"Could not download {fname} for auditing",
                "position": 0,
            })
            continue
        for finding in result.findings:
            all_findings_dicts.append(_finding_to_dict(finding, scanner="remote_code", file=fname))
            all_severities.append(finding.severity)

    # ------------------------------------------------------------------
    # Step e: Entropy scan .safetensors files (capped at _MAX_SAFETENSORS_FOR_ENTROPY)
    # Note: only runs if ≤5 safetensors files in the repo. Downloading and
    # analyzing large multi-GB tensor files in a browser-extension context
    # would time out; repos with more than 5 shards are large production
    # models for which entropy scanning is impractical per-request.
    # ------------------------------------------------------------------
    if len(safetensors_files) <= _MAX_SAFETENSORS_FOR_ENTROPY:
        for fname in safetensors_files:
            result, _ = _scan_temp_file(fname, analyze_safetensors_file, "entropy")
            if result is None:
                continue  # entropy scan failure is non-critical, skip silently
            for finding in result.tensor_results:
                if finding.anomalous:
                    d = _finding_to_dict(finding, scanner="entropy", file=fname)
                    all_findings_dicts.append(d)
                    all_severities.append(Severity.SUSPICIOUS)

    # ------------------------------------------------------------------
    # Combine into final verdict
    # ------------------------------------------------------------------
    verdict = _overall_verdict(all_severities)

    return {
        "repo": repo,
        "verdict": verdict,
        "findings": all_findings_dicts,
    }
