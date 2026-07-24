"""
benign_modeling.py — harmless fake modeling file for scanner tests.

Represents the kind of innocent custom model code a legitimate HF repo might
ship alongside its weights (trust_remote_code=True compatible).  Uses only
numpy and a simple class structure — no dangerous imports or calls.
"""
import numpy as np
from typing import Optional


class TinyLinear:
    """A minimal linear layer implemented in pure numpy."""

    def __init__(self, in_features: int, out_features: int):
        scale = (2.0 / in_features) ** 0.5
        self.weight = np.random.randn(out_features, in_features).astype(np.float32) * scale
        self.bias = np.zeros(out_features, dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight.T + self.bias

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)


class TinyTransformerBlock:
    """Fake single-head attention block (no actual attention, just shapes)."""

    def __init__(self, hidden_size: int = 64):
        self.hidden_size = hidden_size
        self.q_proj = TinyLinear(hidden_size, hidden_size)
        self.k_proj = TinyLinear(hidden_size, hidden_size)
        self.v_proj = TinyLinear(hidden_size, hidden_size)
        self.out_proj = TinyLinear(hidden_size, hidden_size)

    def forward(self, hidden_states: np.ndarray) -> np.ndarray:
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        # Simplified: skip softmax, just return a weighted sum for the fixture
        scale = self.hidden_size ** -0.5
        scores = (q @ k.T) * scale
        out = scores @ v
        return self.out_proj(out)

    def __call__(self, hidden_states: np.ndarray) -> np.ndarray:
        return self.forward(hidden_states)


class TinyModel:
    """Complete fake model with embedding + transformer block + head."""

    def __init__(
        self,
        vocab_size: int = 1000,
        hidden_size: int = 64,
        num_classes: int = 10,
    ):
        self.embedding = TinyLinear(vocab_size, hidden_size)
        self.transformer = TinyTransformerBlock(hidden_size)
        self.classifier = TinyLinear(hidden_size, num_classes)

    def forward(
        self,
        input_ids: np.ndarray,
        attention_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        # One-hot encode input ids (simplified for fixture purposes)
        one_hot = np.eye(1000, dtype=np.float32)[input_ids]
        hidden = self.embedding(one_hot)
        hidden = self.transformer(hidden)
        logits = self.classifier(hidden)
        return logits

    def __call__(self, input_ids, attention_mask=None):
        return self.forward(input_ids, attention_mask)
