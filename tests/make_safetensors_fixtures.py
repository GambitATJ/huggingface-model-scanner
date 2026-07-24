"""
Generates safetensors fixtures: one with natural random weights, and one
where we deliberately overwrite the LSB of every float with a repeating
payload pattern (simulating LSB steganography), to verify the entropy
detector actually catches the tampered case.
"""
import numpy as np
import struct
import json
import os

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "..", "samples")
os.makedirs(FIXTURES_DIR, exist_ok=True)


def write_safetensors(path, tensors: dict):
    header = {}
    offset = 0
    blobs = []
    for name, arr in tensors.items():
        arr = arr.astype(np.float32)
        nbytes = arr.nbytes
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        blobs.append(arr.tobytes())
        offset += nbytes
    header_json = json.dumps(header).encode("utf-8")
    # pad header to 8-byte alignment per spec (not strictly required for our reader)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for b in blobs:
            f.write(b)


def make_benign():
    rng = np.random.default_rng(42)
    weights = rng.normal(0, 0.02, size=(256, 256)).astype(np.float32)
    write_safetensors(os.path.join(FIXTURES_DIR, "benign_weights.safetensors"),
                       {"layer1.weight": weights})
    print("wrote benign_weights.safetensors")


def make_tampered():
    rng = np.random.default_rng(42)
    weights = rng.normal(0, 0.02, size=(256, 256)).astype(np.float32)
    raw = weights.tobytes()
    payload = b"HIDDEN_PAYLOAD_MARKER_" * 4  # repeating pattern -> LOW entropy in LSBs
    raw_bytes = bytearray(raw)
    p_idx = 0
    for i in range(0, len(raw_bytes), 4):  # byte 0 of each float32 = LSB
        raw_bytes[i] = payload[p_idx % len(payload)]
        p_idx += 1
    tampered = np.frombuffer(bytes(raw_bytes), dtype=np.float32).reshape(weights.shape)
    write_safetensors(os.path.join(FIXTURES_DIR, "tampered_weights.safetensors"),
                       {"layer1.weight": tampered})
    print("wrote tampered_weights.safetensors")


if __name__ == "__main__":
    make_benign()
    make_tampered()
