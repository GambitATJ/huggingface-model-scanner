"""
repo_heuristics.py

Scores HuggingFace repository metadata for risk signals WITHOUT downloading
any model files.  Uses HfApi().model_info() which returns only public
metadata (repo stats, file list, author info).

Three signals:
  1. Spike pattern    — high downloads, very low likes (viral spread from new/unknown account)
  2. Impersonation    — model name looks like a well-known model but org is unverified
  3. No safetensors   — repo ships only .bin/.pt weights (higher pickle-RCE exposure)

All findings use the same Severity / Finding types from pickle_scanner so
the FastAPI layer can combine results uniformly across all four scanners.
"""

import os
import sys
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scanner.pickle_scanner import Severity, Finding

try:
    from huggingface_hub import HfApi
    from huggingface_hub.utils import RepositoryNotFoundError, HfHubHTTPError
except ImportError:  # pragma: no cover
    HfApi = None  # type: ignore


# ---------------------------------------------------------------------------
# Heuristic thresholds & reference lists
# ---------------------------------------------------------------------------

# Signal 1: spike pattern
_SPIKE_DOWNLOADS_MIN = 10_000   # downloads above this…
_SPIKE_LIKES_MAX = 10           # …combined with likes below this = suspicious

# Signal 2: impersonation — model name fragment list (case-insensitive substring)
_KNOWN_MODEL_FRAGMENTS = [
    "llama", "gpt", "bert", "whisper", "stable-diffusion",
    "mistral", "privacy-filter", "claude",
]

# Orgs whose models are considered verified — impersonation check is SKIPPED
# when the repo's org (everything before the '/') is in this set.
# Includes canonical sub-org accounts HF created when migrating well-known
# models (e.g. google-bert, openai-community, facebook, etc.).
_VERIFIED_ORGS = {
    # Core labs
    "openai", "openai-community",
    "meta-llama", "facebook",
    "google", "google-bert", "google-deepmind",
    "microsoft",
    "mistralai",
    "stabilityai",
    "anthropic",
    "huggingface",
    # Well-known academic / research orgs
    "allenai", "EleutherAI", "tiiuae", "bigscience",
}

# Signal 3: weight format — extensions that carry pickle-based weights
_PICKLE_WEIGHT_EXTS = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"}
_SAFETENSORS_EXT = ".safetensors"


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class RepoHeuristicReport:
    """Metadata-only analysis result for one HF repo."""
    repo_id: str
    findings: list = field(default_factory=list)
    error: Optional[str] = None

    # Raw metadata fields (populated on success, None on error)
    downloads: Optional[int] = None
    likes: Optional[int] = None
    has_safetensors: Optional[bool] = None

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
            f"Repo: {self.repo_id}",
            f"Verdict: {self.severity.value}",
        ]
        if self.downloads is not None:
            lines.append(f"Downloads: {self.downloads:,}  Likes: {self.likes:,}")
        if self.error:
            lines.append(f"Error: {self.error}")
        if self.findings:
            lines.append(f"Findings ({len(self.findings)}):")
            for f in self.findings:
                lines.append(f"  [{f.severity.value}] {f.reason}")
        else:
            lines.append("No risk signals detected.")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------

def analyze_repo_metadata(repo_id: str) -> RepoHeuristicReport:
    """
    Fetch PUBLIC metadata for *repo_id* from the HF Hub API and score it
    for risk signals.  No files are downloaded.

    Parameters
    ----------
    repo_id : str
        Full HF repo ID, e.g. ``"prajjwal1/bert-tiny"`` or
        ``"bert-base-uncased"`` (org-less repos are also valid).

    Returns
    -------
    RepoHeuristicReport
        Contains all findings and raw metadata fields; always returns an
        object — never raises.
    """
    report = RepoHeuristicReport(repo_id=repo_id)

    if HfApi is None:
        report.error = "huggingface_hub is not installed; run: pip install huggingface_hub"
        return report

    try:
        api = HfApi()
        info = api.model_info(repo_id)
    except RepositoryNotFoundError:
        report.error = f"Repository '{repo_id}' not found or is private"
        return report
    except HfHubHTTPError as e:
        report.error = f"HF Hub API error: {e}"
        return report
    except Exception as e:  # noqa: BLE001
        report.error = f"Unexpected error fetching metadata: {e}"
        return report

    # Populate raw stats (may be None for very new or private repos)
    report.downloads = getattr(info, "downloads", None) or 0
    report.likes = getattr(info, "likes", None) or 0

    # ------------------------------------------------------------------
    # Signal 1: spike pattern (high downloads + near-zero likes)
    # ------------------------------------------------------------------
    if report.downloads > _SPIKE_DOWNLOADS_MIN and report.likes < _SPIKE_LIKES_MAX:
        report.findings.append(Finding(
            severity=Severity.SUSPICIOUS,
            opcode="metadata",
            module="hf-api",
            name="spike-pattern",
            reason=(
                f"Spike pattern: {report.downloads:,} downloads but only "
                f"{report.likes} likes — consistent with viral spread from "
                "a new or impersonating account before community review"
            ),
            position=0,
        ))

    # ------------------------------------------------------------------
    # Signal 2: possible name impersonation
    # ------------------------------------------------------------------
    # Extract model name part (after the last '/') and org part (before '/').
    # Repos without a '/' prefix (e.g. "bert-base-uncased") are canonical
    # HF-hosted models — skip the impersonation check for these.
    parts = repo_id.split("/")
    has_org = len(parts) >= 2
    model_name = parts[-1].lower()
    org_name = parts[0].lower() if has_org else None

    if has_org and org_name not in _VERIFIED_ORGS:
        matched_fragment = next(
            (frag for frag in _KNOWN_MODEL_FRAGMENTS if frag in model_name),
            None,
        )
        if matched_fragment:
            report.findings.append(Finding(
                severity=Severity.SUSPICIOUS,
                opcode="metadata",
                module="hf-api",
                name="possible-impersonation",
                reason=(
                    f"Possible impersonation: model name '{model_name}' contains "
                    f"well-known fragment '{matched_fragment}' but org '{org_name}' "
                    "is not in the verified-publishers list"
                ),
                position=0,
            ))

    # ------------------------------------------------------------------
    # Signal 3: no safetensors alternative (only pickle-based weights)
    # ------------------------------------------------------------------
    siblings = getattr(info, "siblings", None) or []
    file_names = [s.rfilename for s in siblings]

    has_safetensors = any(
        fn.endswith(_SAFETENSORS_EXT) for fn in file_names
    )
    has_pickle_weights = any(
        any(fn.endswith(ext) for ext in _PICKLE_WEIGHT_EXTS)
        for fn in file_names
    )
    report.has_safetensors = has_safetensors

    if has_pickle_weights and not has_safetensors:
        report.findings.append(Finding(
            severity=Severity.SUSPICIOUS,
            opcode="metadata",
            module="hf-api",
            name="no-safetensors",
            reason=(
                "Repo ships only pickle-based weight files (.bin/.pt/.pth/.ckpt) "
                "with no .safetensors alternative — higher exposure to pickle-RCE "
                "if consumers use torch.load() without weights_only=True"
            ),
            position=0,
        ))

    return report
