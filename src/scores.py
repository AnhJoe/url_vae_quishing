"""Batch-wise reductions of position-aligned character anomaly scores."""
from __future__ import annotations

import torch

AGGREGATES = ("per_char", "sum", "topk", "window", "host", "path")


def aggregate(pos: torch.Tensor, n_pred: torch.Tensor, host_span: torch.Tensor | None,
              k: int, window: int, prefix: str) -> dict[str, torch.Tensor]:
    """Reduce valid positions only; all returned scores use float64 arithmetic."""
    if k < 1 or window < 1:
        raise ValueError("k and window must be positive")
    values = pos.to(torch.float64)
    positions = torch.arange(pos.shape[1], device=pos.device)[None, :]
    valid = positions < n_pred[:, None]
    values = values.masked_fill(~valid, 0)
    count = n_pred.clamp_min(1)
    total = values.sum(1)
    mean = total / count
    if pos.shape[1] == 0:
        return {f"{prefix}{name}": total.clone() for name in AGGREGATES}

    sorted_values = values.masked_fill(~valid, -torch.inf).sort(1, descending=True).values
    top_count = n_pred.clamp(max=k)
    top = sorted_values[:, :min(k, pos.shape[1])]
    top = top.masked_fill(positions[:, :top.shape[1]] >= top_count[:, None], 0)
    top_mean = top.sum(1) / top_count.clamp_min(1)

    max_window = mean
    if pos.shape[1] >= window:
        cumulative = torch.cat((values.new_zeros((len(values), 1)), values.cumsum(1)), dim=1)
        window_means = (cumulative[:, window:] - cumulative[:, :-window]) / window
        window_valid = positions[:, :window_means.shape[1]] + window <= n_pred[:, None]
        max_window = torch.where(n_pred >= window,
                                 window_means.masked_fill(~window_valid, -torch.inf).max(1).values, mean)

    host_mean = mean
    path_mean = torch.zeros_like(mean)
    if host_span is not None:
        spans = torch.minimum(host_span.clamp_min(0), n_pred[:, None])
        host = valid & (positions >= spans[:, :1]) & (positions < spans[:, 1:2])
        host_count = host.sum(1)
        host_mean = torch.where(host_count > 0, (values * host).sum(1) / host_count.clamp_min(1), mean)
        path = valid & (positions >= spans[:, 1:2])
        path_mean = (values * path).sum(1) / path.sum(1).clamp_min(1)

    results = (mean, total, top_mean, max_window, host_mean, path_mean)
    return {f"{prefix}{name}": value for name, value in zip(AGGREGATES, results)}
