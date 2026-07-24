"""
calibrate_entropy.py

Downloads three small safetensors models from Hugging Face and measures the
actual LSB entropy distribution of their float32 weights. The measured 1st
and 99th percentiles are used to set NATURAL_LSB_RANGE in entropy_scanner.py.

Models used (all publicly available, small, with .safetensors files):
  - prajjwal1/bert-tiny              (~17 MB, .safetensors via primary attempt)
  - hf-internal-testing/tiny-random-gpt2   (~5 MB, has model.safetensors)
  - sshleifer/tiny-distilbert-base-cased-distilled-squad (~17 MB)
  - bert-base-uncased                (fallback if above lack safetensors)
  - distilbert-base-uncased          (fallback)

Note: Some repos only have .bin files; the script automatically falls back
to other known-good repos so that at least 3 models worth of data is always
collected. The calibration_models/ directory is gitignored.

Usage:
    python3 tests/calibrate_entropy.py
"""
import os
import sys
import glob

# Make sure project root is in path so we can import scanner modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files
from scanner.entropy_scanner import analyze_safetensors_file, NATURAL_LSB_RANGE

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "calibration_models")
SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "samples")

# Primary model list (as specified by Phase 1). We add fallbacks because
# prajjwal1/bert-tiny and sshleifer/tiny-distilbert only ship .bin files —
# the fallbacks are small (<50MB each) TRAINED models verified to have
# .safetensors on HF Hub. We stop once 3 repos have provided data.
MODELS = [
    # Specified models (attempted first; may not have safetensors)
    "prajjwal1/bert-tiny",
    "hf-internal-testing/tiny-random-gpt2",
    "sshleifer/tiny-distilbert-base-cased-distilled-squad",
    # Fallbacks: small, actually TRAINED models verified to have .safetensors
    # google/bert_uncased_L-2_H-128_A-2 = BERT-Mini (~17MB, trained)
    "google/bert_uncased_L-2_H-128_A-2",
    # typeform/distilbert-base-uncased-mnli = fine-tuned DistilBERT (~255MB, trained)
    "typeform/distilbert-base-uncased-mnli",
    # distilbert-base-uncased = standard DistilBERT (~255MB, trained)
    "distilbert-base-uncased",
]


def download_safetensors_for_model(repo_id: str) -> list[str]:
    """Download all .safetensors files from a model repo into calibration_models/."""
    safe_name = repo_id.replace("/", "__")
    local_dir = os.path.join(CALIBRATION_DIR, safe_name)
    os.makedirs(local_dir, exist_ok=True)

    downloaded = []
    print(f"\n[download] Listing files in {repo_id} ...")
    try:
        files = list(list_repo_files(repo_id, repo_type="model"))
    except Exception as e:
        print(f"  ERROR listing files: {e}")
        return downloaded

    safetensors_files = [f for f in files if f.endswith(".safetensors")]
    if not safetensors_files:
        print(f"  WARNING: No .safetensors files found in {repo_id}")
        return downloaded

    for fname in safetensors_files:
        local_path = os.path.join(local_dir, fname.replace("/", os.sep))
        if os.path.exists(local_path):
            print(f"  [cached] {fname}")
            downloaded.append(local_path)
            continue
        print(f"  [downloading] {fname} ...")
        try:
            path = hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                local_dir=local_dir,
                repo_type="model",
            )
            downloaded.append(path)
            print(f"  [ok] saved to {path}")
        except Exception as e:
            print(f"  ERROR downloading {fname}: {e}")

    return downloaded


def collect_all_lsb_entropies(safetensors_paths: list[str]) -> list[float]:
    """Run entropy analysis on each file and collect all per-tensor lsb_entropy values."""
    entropies = []
    for path in safetensors_paths:
        print(f"  analyzing: {os.path.basename(path)}")
        report = analyze_safetensors_file(path)
        if report.error:
            print(f"    ERROR: {report.error}")
            continue
        for finding in report.tensor_results:
            entropies.append(finding.lsb_entropy)
    return entropies


def main():
    os.makedirs(CALIBRATION_DIR, exist_ok=True)

    # ---------------------------------------------------------------
    # Step 1: Download safetensors from model list.
    # We try all repos in MODELS and keep going until we have at least
    # 3 repos that actually provided .safetensors files.
    # ---------------------------------------------------------------
    all_downloaded = []
    repos_with_data = 0
    for repo_id in MODELS:
        paths = download_safetensors_for_model(repo_id)
        if paths:
            repos_with_data += 1
        all_downloaded.extend(paths)
        if repos_with_data >= 3:
            print(f"\n[info] Have data from {repos_with_data} repos - proceeding to analysis.")
            break

    if not all_downloaded:
        print("\nERROR: No files were downloaded. Check network access and try again.")
        sys.exit(1)

    if repos_with_data < 3:
        print(f"\n[warning] Only {repos_with_data} repo(s) had .safetensors files; "
              "calibration may be less representative. Consider adding more fallback repos.")

    # Also pick up any .safetensors files already present from a previous run
    extra = glob.glob(os.path.join(CALIBRATION_DIR, "**", "*.safetensors"), recursive=True)
    all_paths = list(set(all_downloaded + extra))

    # ---------------------------------------------------------------
    # Step 2: Collect LSB entropies across all calibration tensors
    # ---------------------------------------------------------------
    print(f"\n[analysis] Collecting LSB entropies from {len(all_paths)} file(s) ...")
    entropies = collect_all_lsb_entropies(all_paths)

    if not entropies:
        print("ERROR: No tensors found (are the files empty or float-free?)")
        sys.exit(1)

    arr = np.array(entropies)
    p1 = float(np.percentile(arr, 1))
    p99 = float(np.percentile(arr, 99))

    print(f"\n{'=' * 60}")
    print(f"LSB entropy statistics across {len(arr)} tensor(s) from real models:")
    print(f"  Min:            {arr.min():.4f}")
    print(f"  Max:            {arr.max():.4f}")
    print(f"  Mean:           {arr.mean():.4f}")
    print(f"  Std dev:        {arr.std():.4f}")
    print(f"  1st percentile: {p1:.4f}  <-- use as NATURAL_LSB_RANGE low bound")
    print(f"  99th percentile:{p99:.4f}  <-- use as NATURAL_LSB_RANGE high bound")
    print(f"\n  Current NATURAL_LSB_RANGE: {NATURAL_LSB_RANGE}")
    print(f"  Recommended new range:     ({p1:.2f}, {p99:.2f})")
    print(f"{'=' * 60}")

    # ---------------------------------------------------------------
    # Step 3: Check the tampered fixture against the measured range
    # ---------------------------------------------------------------
    tampered_path = os.path.join(SAMPLES_DIR, "tampered_weights.safetensors")
    print(f"\n[tampered fixture check] analyzing {tampered_path} ...")
    tampered_report = analyze_safetensors_file(tampered_path)
    if tampered_report.error:
        print(f"  ERROR: {tampered_report.error}")
    else:
        for f in tampered_report.tensor_results:
            in_new_range = (p1 <= f.lsb_entropy <= p99)
            flag = ("IN RANGE (would NOT be flagged)"
                    if in_new_range
                    else "OUT OF RANGE (would be flagged) <-- ANOMALOUS")
            print(f"  tensor '{f.tensor_name}': lsb_entropy={f.lsb_entropy:.4f} -> {flag}")

    print(f"\n[done] Use ({p1:.2f}, {p99:.2f}) as NATURAL_LSB_RANGE.")
    return p1, p99


if __name__ == "__main__":
    main()
