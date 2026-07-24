#!/usr/bin/env python3
"""
scan_cli.py - command-line entry point for the scanner.

Usage:
    python3 scan_cli.py samples/benign_model_state.pkl
    python3 scan_cli.py samples/malicious_pattern.pkl
    python3 scan_cli.py --all-samples
    python3 scan_cli.py --audit-py samples/malicious_modeling.py
    python3 scan_cli.py --audit-py samples/benign_modeling.py
    python3 scan_cli.py --check-repo bert-base-uncased
    python3 scan_cli.py --check-repo prajjwal1/bert-tiny
"""

import sys
import os
import glob
from scanner.pickle_scanner import scan_file as scan_pickle_file
from scanner.entropy_scanner import analyze_safetensors_file


def run(path: str):
    print("=" * 70)
    if path.endswith(".safetensors"):
        report = analyze_safetensors_file(path)
    else:
        report = scan_pickle_file(path)
    print(report.summary())
    print("=" * 70)
    print()


def run_audit(path: str):
    """Static-audit a Python source file for dangerous patterns."""
    from scanner.remote_code_auditor import audit_python_file
    print("=" * 70)
    result = audit_python_file(path)
    print(result.summary())
    print("=" * 70)
    print()


def run_check_repo(repo_id: str):
    """Fetch HF repo metadata and score for risk signals."""
    from scanner.repo_heuristics import analyze_repo_metadata
    print("=" * 70)
    report = analyze_repo_metadata(repo_id)
    print(report.summary())
    print("=" * 70)
    print()


if __name__ == "__main__":
    args = sys.argv[1:]

    if not args:
        print(__doc__)
    elif args[0] == "--audit-py":
        if len(args) < 2:
            print("Usage: python3 scan_cli.py --audit-py <file.py>")
            sys.exit(1)
        run_audit(args[1])
    elif args[0] == "--check-repo":
        if len(args) < 2:
            print("Usage: python3 scan_cli.py --check-repo <org/model>")
            sys.exit(1)
        run_check_repo(args[1])
    elif args[0] == "--all-samples":
        samples_dir = os.path.join(os.path.dirname(__file__), "samples")
        for f in sorted(glob.glob(os.path.join(samples_dir, "*"))):
            if not f.endswith(".py"):  # skip .py fixtures for --all-samples
                run(f)
    else:
        run(args[0])
