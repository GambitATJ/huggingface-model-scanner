"""
entropy_scanner.py

Detects potential steganographic payloads hidden in model weight files by
analyzing the statistical distribution of low-order bits.

Rationale: legitimately trained FP32/FP16 weights have low-order mantissa
bits that are effectively noise from optimization - close to uniformly
random, but with a specific, measurable entropy signature tied to how
gradient descent actually perturbs floats. Overwriting those bits with an
embedded payload (LSB steganography, e.g. "EvilModel"-style attacks)
changes that signature in ways that are detectable without needing to know
what the payload is.

This module works on safetensors files (safe to fully parse - no code
execution risk) since that's the only format we can respect load safely
end-to-end. For pickle-based formats, pair this with pickle_scanner.py
first; only run entropy analysis on tensor bytes you've extracted safely.
"""

import struct
import math
from dataclasses import dataclass, field
from collections import Counter

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


@dataclass
class EntropyFinding:
    tensor_name: str
    lsb_entropy: float          # Shannon entropy of the lowest byte across all values, 0-8 bits
    expected_range: tuple       # (low, high) expected for natural trained weights
    anomalous: bool
    note: str = ""


@dataclass
class EntropyReport:
    filename: str
    tensor_results: list = field(default_factory=list)
    error: str | None = None

    @property
    def anomalous_count(self) -> int:
        return sum(1 for t in self.tensor_results if t.anomalous)

    def summary(self) -> str:
        lines = [f"File: {self.filename}", f"Tensors analyzed: {len(self.tensor_results)}"]
        if self.error:
            lines.append(f"Error: {self.error}")
        if self.anomalous_count:
            lines.append(f"⚠ {self.anomalous_count} tensor(s) show anomalous LSB entropy:")
            for t in self.tensor_results:
                if t.anomalous:
                    lines.append(
                        f"  - {t.tensor_name}: entropy={t.lsb_entropy:.3f} "
                        f"(expected {t.expected_range[0]:.2f}-{t.expected_range[1]:.2f}) {t.note}"
                    )
        else:
            lines.append("No anomalous entropy signatures detected.")
        return "\n".join(lines)


def shannon_entropy_bytes(byte_values) -> float:
    """Shannon entropy in bits (0-8) of a sequence of byte values (0-255)."""
    if len(byte_values) == 0:
        return 0.0
    counts = Counter(byte_values)
    total = len(byte_values)
    entropy = 0.0
    for c in counts.values():
        p = c / total
        entropy -= p * math.log2(p)
    return entropy


# -----------------------------------------------------------------------
# CALIBRATION NOTE
# -----------------------------------------------------------------------
# LSB steganography in practice targets LARGE weight matrices (attention
# projections, MLP layers) — not tiny bias vectors or LayerNorm parameters.
# Hiding data in a 768-element bias would store only 96 bytes, making it
# impractical. We therefore skip tensors below this element count to
# (a) avoid degenerate entropy=0 readings from all-zero bias vectors that
#     would widen the calibrated range to include entropy=0, and
# (b) keep the calibrated range representative of actual payload targets.
MIN_TENSOR_ELEMENTS = 1024  # tensors smaller than this are skipped

# NATURAL_LSB_RANGE: measured from google/bert_uncased_L-2_H-128_A-2,
# typeform/distilbert-base-uncased-mnli, and hf-internal-testing/tiny-random-gpt2
# on 2026-07-20, using 1st/99th percentile of per-tensor LSB entropy across
# all float32 tensors with >= 1024 elements.
NATURAL_LSB_RANGE = (7.66, 8.00)


def analyze_tensor_lsb(np_array, tensor_name: str) -> EntropyFinding | None:
    """
    Analyze the least-significant byte of each float32 value in a tensor.

    Returns None if the tensor has fewer than MIN_TENSOR_ELEMENTS elements,
    since small tensors (bias vectors, LayerNorm params, etc.) are not
    practical steganography targets and produce degenerate entropy=0
    readings that would widen the calibrated range unrealistically.
    """
    flat = np_array.astype(np.float32).ravel()
    if len(flat) < MIN_TENSOR_ELEMENTS:
        return None  # skip: too small to be a steganography target
    raw_bytes = flat.tobytes()
    # float32 little-endian: byte 0 of each 4-byte group is the LSB byte
    lsb_bytes = raw_bytes[0::4]
    entropy = shannon_entropy_bytes(lsb_bytes)

    low, high = NATURAL_LSB_RANGE
    anomalous = not (low <= entropy <= high)
    note = ""
    if anomalous:
        if entropy > high:
            note = "entropy unusually high - consistent with compressed/encrypted payload in LSBs"
        else:
            note = "entropy unusually low - consistent with structured/repeated payload in LSBs"

    return EntropyFinding(
        tensor_name=tensor_name,
        lsb_entropy=entropy,
        expected_range=NATURAL_LSB_RANGE,
        anomalous=anomalous,
        note=note,
    )


def analyze_safetensors_file(path: str) -> EntropyReport:
    """
    Parse a .safetensors file's header (JSON) and tensor data directly.
    Safe to fully parse: safetensors has no executable/deserialization
    surface, it's a flat header + raw tensor bytes format.
    """
    if np is None:
        return EntropyReport(filename=path, error="numpy not available")

    report = EntropyReport(filename=path)
    try:
        with open(path, "rb") as f:
            header_len_bytes = f.read(8)
            header_len = struct.unpack("<Q", header_len_bytes)[0]
            header_json = f.read(header_len)
            import json
            header = json.loads(header_json)

            data_start = 8 + header_len
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                dtype = meta["dtype"]
                shape = meta["shape"]
                start, end = meta["data_offsets"]
                f.seek(data_start + start)
                raw = f.read(end - start)

                if dtype == "F32":
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
                elif dtype == "F16":
                    arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
                else:
                    # Skip int/bool tensors - LSB steganography targets float
                    # mantissas specifically, not quantized/integer weights.
                    continue

                finding = analyze_tensor_lsb(arr, name)
                if finding is not None:  # None means tensor was too small to analyze
                    report.tensor_results.append(finding)
    except Exception as e:  # noqa: BLE001
        report.error = f"Failed to analyze safetensors file: {e}"
    return report
