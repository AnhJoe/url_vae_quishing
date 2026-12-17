"""Character n-gram likelihoods with interpolated Witten-Bell smoothing."""
from __future__ import annotations

import numpy as np

from src.loaders import MAX_URL_LEN, VOCAB_SIZE

START_ID = EOS_ID = VOCAB_SIZE


def _lookup(keys: np.ndarray, counts: np.ndarray, query: np.ndarray) -> np.ndarray:
    if not len(keys):
        return np.zeros(query.shape, dtype=counts.dtype)
    indices = np.searchsorted(keys, query).clip(max=len(keys) - 1)
    return np.where(keys[indices] == query, counts[indices], 0)


class CharNGram:
    """An order-1..9 model; seven-bit packed keys have no hash collisions."""

    def __init__(self, order: int = 4, eos: bool = False):
        if not 1 <= order <= 9:
            raise ValueError("order must be between 1 and 9")
        self.order = order
        self.eos = eos
        self._counts: list[tuple[np.ndarray, ...]] = []

    def _events(self, ids: np.ndarray, lengths: np.ndarray):
        if ids.ndim != 2 or lengths.shape != (len(ids),):
            raise ValueError("ids must be a matrix with one length per row")
        if np.any((lengths < 0) | (lengths > ids.shape[1])):
            raise ValueError("lengths must be within the encoded width")
        targets = ids
        if self.eos:
            targets = np.pad(ids, ((0, 0), (0, 1)))
            targets[np.arange(len(ids)), lengths] = EOS_ID
        positions = np.arange(targets.shape[1])
        valid = positions[None, :] < lengths[:, None] + int(self.eos)
        symbols = targets[valid].astype(np.int64)
        if np.any((symbols < 1) | (symbols >= VOCAB_SIZE + int(self.eos))):
            raise ValueError("predicted characters must have ids 1..96 (or EOS)")
        return symbols, np.broadcast_to(positions, targets.shape)[valid], valid

    def _contexts(self, symbols: np.ndarray, positions: np.ndarray):
        context = np.zeros(len(symbols), dtype=np.int64)
        indices = np.arange(len(symbols))
        yield context
        for depth in range(1, self.order):
            previous = np.where(positions >= depth, symbols[(indices - depth).clip(min=0)], START_ID)
            context |= previous << (7 * (depth - 1))
            yield context

    def fit(self, ids: np.ndarray, lengths: np.ndarray) -> "CharNGram":
        """Count every prefix-aligned event, including the optional terminal EOS."""
        symbols, positions, _ = self._events(ids, lengths)
        self._counts = []
        for context in self._contexts(symbols, positions):
            joint, counts = np.unique((context << 7) | symbols, return_counts=True)
            contexts, first, types = np.unique(joint >> 7, return_index=True, return_counts=True)
            totals = np.add.reduceat(counts, first) if len(first) else counts.copy()
            self._counts.append((joint, counts, contexts, totals, types))
        return self

    def _probabilities(self, symbols: np.ndarray, positions: np.ndarray) -> np.ndarray:
        if not self._counts:
            raise RuntimeError("fit must be called before scoring")
        probability = np.full(len(symbols), 1.0 / (96 + int(self.eos)))
        for context, (joint, counts, contexts, totals, types) in zip(
                self._contexts(symbols, positions), self._counts):
            count = _lookup(joint, counts, (context << 7) | symbols)
            total = _lookup(contexts, totals, context)
            distinct = _lookup(contexts, types, context)
            denominator = total + distinct
            probability = np.divide(count + distinct * probability, denominator,
                                    out=probability, where=denominator > 0)
        return probability

    def position_nll(self, ids: np.ndarray, lengths: np.ndarray, batch: int = 50_000) -> np.ndarray:
        """Return character-aligned nats, with exactly zero loss on padding."""
        if batch < 1:
            raise ValueError("batch must be positive")
        if ids.ndim != 2 or ids.shape[1] > MAX_URL_LEN or lengths.shape != (len(ids),):
            raise ValueError("expected an encoded matrix of width at most 256 and matching lengths")
        if not self._counts:
            raise RuntimeError("fit must be called before scoring")
        result = np.zeros((len(ids), MAX_URL_LEN + int(self.eos)), dtype=np.float32)
        for start in range(0, len(ids), batch):
            symbols, positions, valid = self._events(ids[start:start + batch], lengths[start:start + batch])
            losses = -np.log(self._probabilities(symbols, positions))
            result[start:start + batch, :valid.shape[1]][valid] = losses
        return result
