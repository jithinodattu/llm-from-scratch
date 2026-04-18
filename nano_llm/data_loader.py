"""Random-batch data loader for token arrays."""
import numpy as np


class DataLoader:
    def __init__(self, data_path: str, batch_size: int, context_len: int, rng: np.random.Generator):
        self.data = np.load(data_path).astype(np.int32)
        self.batch_size = batch_size
        self.context_len = context_len
        self.rng = rng

    def next_batch(self):
        """Return (x, y) each of shape [B, T]."""
        B, T = self.batch_size, self.context_len
        high = len(self.data) - T - 1
        ix = self.rng.integers(0, high, size=B)
        x = np.stack([self.data[i: i + T] for i in ix])          # [B, T]
        y = np.stack([self.data[i + 1: i + T + 1] for i in ix])  # [B, T]
        return x, y
