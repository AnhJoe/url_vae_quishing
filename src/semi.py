"""Domain-sampled label budgets and the three VAE-based semi-supervised methods."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import val_metrics
from src.nn_common import Tensors
from src.url_vae import URLVAE, VAEConfig, train_vae

BUDGETS = (100, 1_000, 10_000, None)


def calib_mask(items, frac: float = 0.10, seed: int = 0) -> np.ndarray:
    """Hold out whole benign training domains, choosing the nearest prefix to `frac` rows."""
    if not 0 <= frac <= 1:
        raise ValueError("frac must be between 0 and 1")
    eligible = ((items["split"] == "train") & (items["label"] == 0)).to_numpy()
    selected = np.zeros(len(items), dtype=bool)
    if not eligible.any() or frac == 0:
        return selected
    codes, domains = pd.factorize(items.loc[eligible, "domain"])
    counts = np.bincount(codes)
    order = np.random.default_rng(seed).permutation(len(domains))
    cumulative = np.r_[0, counts[order].cumsum()]
    n_domains = int(np.argmin(np.abs(cumulative - frac * eligible.sum())))
    selected[eligible] = np.isin(codes, order[:n_domains])
    return selected


def budget_mask(items, split: str, budget: int | None, seed: int = 0) -> np.ndarray:
    """Sample malicious domains, truncating only the final domain to meet the label budget."""
    if budget is not None and budget < 0:
        raise ValueError("budget must be nonnegative or None")
    eligible = ((items["split"] == split) & (items["label"] == 1)).to_numpy()
    if budget is None or budget >= eligible.sum():
        return eligible
    selected = np.zeros(len(items), dtype=bool)
    if budget == 0:
        return selected
    positions = np.flatnonzero(eligible)
    codes, domains = pd.factorize(items.loc[eligible, "domain"])
    counts = np.bincount(codes)
    order = np.random.default_rng(seed).permutation(len(domains))
    cumulative = counts[order].cumsum()
    last = int(np.searchsorted(cumulative, budget))
    selected[positions[np.isin(codes, order[:last])]] = True
    remaining = budget - int(selected.sum())
    selected[positions[codes == order[last]][:remaining]] = True
    return selected


def domain_weights(items, mask, alpha: float) -> np.ndarray:
    """Inverse domain-frequency weights, in selected row order and normalised to mean one."""
    codes, _ = pd.factorize(items.loc[np.asarray(mask, dtype=bool), "domain"])
    if not len(codes):
        return np.empty(0, dtype=np.float32)
    weights = np.bincount(codes)[codes].astype(np.float64) ** -alpha
    return (weights / weights.mean()).astype(np.float32)


@dataclass
class Stacker:
    model: object

    def score(self, X: np.ndarray) -> np.ndarray:
        """Probability of malicious, in input row order."""
        return self.model.predict_proba(X)[:, 1]


def fit_stacker(X_benign, X_mal, X_val, y_val, Cs=(0.01, 0.1, 1.0, 10.0), seed=0) -> Stacker:
    """Select balanced logistic regression strength on validation recall at 1% FPR."""
    X = np.concatenate((X_benign, X_mal))
    y = np.r_[np.zeros(len(X_benign)), np.ones(len(X_mal))]
    best, best_objective = None, -float("inf")
    for C in Cs:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000,
                                                                   random_state=seed))
        model.fit(X, y)
        candidate = Stacker(model)
        objective = val_metrics(y_val, candidate.score(X_val))["objective"]
        if objective > best_objective:
            best, best_objective = candidate, objective
    if best is None:
        raise ValueError("Cs must contain at least one candidate with a finite validation objective")
    return best


def train_malicious_lm(benign_model: URLVAE, mal_train: Tensors, mal_val: Tensors, cfg: VAEConfig,
                       seed, device, report=None) -> tuple[URLVAE, pd.DataFrame]:
    """Fine-tune a matching VAE on the malicious label budget."""
    return train_vae(mal_train, mal_val, cfg, seed, device, init_state=benign_model.state_dict(), report=report)


def generative_ratio(benign: pd.DataFrame, malicious: pd.DataFrame) -> pd.DataFrame:
    """Benign minus malicious reconstruction scores; inputs must have the same row order."""
    if len(benign) != len(malicious):
        raise ValueError("generative ratio requires row-aligned scores of equal length")
    return pd.DataFrame({f"gr_{c[4:]}": benign[c].to_numpy() - malicious[c].to_numpy()
                         for c in benign if c.startswith("nll_")}, index=benign.index)


def finetune_hinge(benign_model, benign_train: Tensors, mal_train: Tensors, validation: Tensors, cfg: VAEConfig,
                   margin: float, neg_weight: float, select, seed, device, report=None) -> tuple[URLVAE, pd.DataFrame]:
    """Fine-tune the benign VAE while pushing malicious reconstruction NLL above a margin."""
    return train_vae(benign_train, validation, cfg, seed, device, init_state=benign_model.state_dict(),
                     negatives=mal_train, margin=margin, neg_weight=neg_weight, select=select, report=report)
