# HF Model Guard

A real-time security scanner for Hugging Face model pages, delivered as a Chrome extension backed by a local FastAPI server. When you visit any model page on `huggingface.co`, the extension automatically queries the backend and overlays a colour-coded banner before you decide to download anything.

---

## What it detects

Two real classes of threat in model supply-chain attacks:

### 1. Pickle deserialization RCE
`torch.load()` on a pickle-based `.bin`/`.pt` checkpoint can execute arbitrary code *during deserialization*, before inference ever runs — no GPU, no model loading, instant shell access. This is actively exploited (see the May 2026 `Open-OSS/privacy-filter` incident: #1 trending, 244K downloads, backdoored).

The pickle scanner **statically disassembles the opcode stream** using `pickletools.genops()` — it never calls `pickle.load()` or deserializes anything. It cannot trigger `__reduce__` or run any payload. This is verified by an automated test (`test_never_executes_payload`).

### 2. Weight steganography (LSB)
Hiding data in the low-order bits of float32 weights (the "EvilModel" technique). This is **not itself code execution** — the file alone does nothing — but it is a real dead-drop channel that a separately-installed malicious loader can extract and act on.

The entropy scanner measures the Shannon entropy of the least-significant byte of each float32 tensor and flags deviations from the calibrated natural range.

---

## How this differs from picklescan / modelscan

[`picklescan`](https://pypi.org/project/picklescan/) and Protect AI's [`modelscan`](https://github.com/protectai/modelscan) both do pickle opcode scanning — this project's static analysis core is in the same family.

**Two novel contributions here that those tools don't cover:**

1. **Entropy / steganography detection** — statistical analysis of LSB distributions in `.safetensors` weight tensors, calibrated against real trained models. No other open-source scanner targets this vector.

2. **Combined real-time pipeline behind a browser warning** — repo metadata heuristics (typosquat detection, download-spike signals, missing safetensors), static Python AST auditing of `trust_remote_code` files, pickle opcode scanning, and entropy analysis are all wired into one `/scan` endpoint that the Chrome extension hits *before you click download*. Hugging Face's own mitigations (ClamAV, safetensors promotion) are server-side and reactive; this is client-side and proactive.

---

## Architecture

```
Chrome Extension (extension/)
    │  fetch("http://localhost:8000/scan?repo=org/model")
    ▼
FastAPI Server (api/main.py)  ← uvicorn api.main:app --port 8000
    │
    ├── scanner/repo_heuristics.py   ← HF API metadata only, no downloads
    │       signals: download spike, name impersonation, no safetensors
    │
    ├── scanner/pickle_scanner.py    ← .bin/.pt/.pth/.ckpt  (static opcode scan)
    │       uses pickletools.genops(), NEVER pickle.load()
    │
    ├── scanner/remote_code_auditor.py  ← .py files shipped in repo
    │       uses ast.parse() only, NEVER imports/executes target
    │
    └── scanner/entropy_scanner.py   ← .safetensors  (LSB entropy)
            calibrated range: NATURAL_LSB_RANGE = (7.66, 8.00)
            tensors < 1024 elements skipped (bias vectors, not stego targets)
```

**Safety invariant:** at no point in any code path does this project call `pickle.load()`, `pickle.loads()`, `torch.load()` (without `weights_only=True`), or execute any downloaded file. Verified by automated tests.

---

## Running locally

### 1. Prerequisites

- Python 3.10+
- Google Chrome

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Calibrate the entropy scanner (one-time, ~2–5 min)

Downloads three small trained models from Hugging Face (~500 MB total) and measures their LSB entropy distribution to set the anomaly threshold:

```bash
python tests/calibrate_entropy.py
```

> **Note:** `calibration_models/` is gitignored. You only need to run this once per machine; the measured `NATURAL_LSB_RANGE` is already committed in `scanner/entropy_scanner.py`.

### 4. Start the backend

```bash
uvicorn api.main:app --reload --port 8000
```

The server is now listening at `http://localhost:8000`. Verify with:
```
http://localhost:8000/health  →  {"status": "ok"}
```

### 5. Load the Chrome extension

1. Open `chrome://extensions`
2. Enable **Developer mode** (top-right toggle)
3. Click **Load unpacked** → select the `extension/` folder
4. The **HF Model Guard** extension should appear in your toolbar

### 6. Try it

Visit any Hugging Face model page, e.g.:
- `https://huggingface.co/prajjwal1/bert-tiny` → yellow **Caution** banner (2 warnings)
- `https://huggingface.co/google-bert/bert-base-uncased` → green **Safe** banner

Click **▸ Details** on a Caution banner to expand the individual finding reasons.

---

## Project structure

```
scanner/
  pickle_scanner.py       Static opcode disassembly, GLOBAL/STACK_GLOBAL detection
  entropy_scanner.py      LSB entropy analysis for .safetensors (calibrated)
  remote_code_auditor.py  AST-only audit of .py files shipped with model
  repo_heuristics.py      HF API metadata signals (no file downloads)

api/
  main.py                 FastAPI server — /health and /scan endpoints

extension/
  manifest.json           Manifest V3, host_permissions includes localhost:8000
  content.js              Content script: banner injection + API call
  content.css             Banner styles + collapsible findings list
  popup.html/js/css       Toolbar popup (shows extension status)

tests/
  test_pickle_scanner.py          5 tests (incl. safety property)
  test_remote_code_auditor.py     6 tests (incl. safety property)
  test_repo_heuristics.py         13 integration tests (live HF API)
  calibrate_entropy.py            Calibration script (run once)
  make_fixtures.py                Generates pickle fixtures
  make_safetensors_fixtures.py    Generates safetensors fixtures

samples/
  benign_model_state.pkl          Benign pickle fixture
  malicious_pattern.pkl           Malicious pickle (os.system ref)
  obfuscated_pattern.pkl          STACK_GLOBAL obfuscated pickle
  benign_weights.safetensors      Benign safetensors fixture
  tampered_weights.safetensors    LSB-tampered safetensors fixture
  benign_modeling.py              Benign .py fixture for AST auditor
  malicious_modeling.py           Malicious .py fixture (never executed)

calibration_models/               Downloaded calibration data (gitignored)
```

---

## Scan verdict meanings

| Banner | Verdict | Meaning |
|--------|---------|---------|
| 🟢 Green | **SAFE** | No risk signals detected across all scanners |
| 🟡 Yellow | **SUSPICIOUS** | One or more weak signals (e.g. unverified org, no safetensors, large file skipped) — investigate before use |
| 🔴 Red | **DANGEROUS** | High-confidence malicious pattern detected (dangerous pickle opcode, dangerous import in .py, etc.) — do not load |

### Known limitations

- **Large weight files are skipped** — files over 200 MB are not downloaded for pickle scanning (too slow for real-time use). A `skipped-too-large` finding is included in the response so you know the scan was incomplete. Scan locally with `python scan_cli.py <path/to/file>`.
- **Entropy scanner is a weak signal** — a careful attacker can shape their payload's entropy to blend in. Treat anomalous entropy as "worth investigating", not as proof of tampering.
- **Safetensors entropy scan capped at 5 files** — repos with more than 5 safetensors shards are too large to scan in real time.
- **Backend must be running locally** — the extension requires `uvicorn` running on port 8000. If the backend is not reachable, the banner shows "Scanner unavailable" in grey.

---

## Running the test suite

```bash
python -m pytest tests/ -v --ignore=tests/calibrate_entropy.py
```

Expected: **24 passed**.

---

## Attribution / prior art

This project is informed by, and differentiated from:
- [`picklescan`](https://pypi.org/project/picklescan/) — pickle opcode scanning
- Protect AI's [`modelscan`](https://github.com/protectai/modelscan) — broader format coverage
- Hugging Face's own mitigations (ClamAV scanning, safetensors promotion) — documented in their public blog

Novel contributions: the entropy/steganography detection angle, and the combined repo-metadata + code-audit + weight-audit pipeline behind one real-time browser warning.
