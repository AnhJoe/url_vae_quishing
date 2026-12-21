"""The character-level URL VAE: model, training and scoring.

The model (the generative model of the project)
    A URL is a sequence of characters c_1 .. c_T over 97 ids (src/loaders.py).
    Encoder   a GRU reads the characters and gives the mean and log-variance of a Gaussian q(z | x), z of size `latent`.
    Decoder   an autoregressive GRU reads z and the previous characters and predicts the next character
              p(c_t | c_<t, z) (teacher forcing: the true previous character is the input during training).
              A start token (id 97) is the first input. Optional EOS prediction models where the URL stops;
              otherwise the loss counts only real characters. Padding is masked everywhere.
    Training  maximizes the ELBO  sum_t log p(c_t | c_<t, z) - beta * KL(q(z | x) || N(0, I)).
              Posterior collapse (the decoder ignores z, so KL goes to 0) is fought with KL annealing (beta grows
              linearly from 0 to `beta` over `anneal_epochs`) and a little word dropout (a share `word_dropout` of the
              decoder's input characters is replaced by the unknown id, which pushes the decoder to use z). The KL term
              is logged every epoch (`history`).
    Fitted on the benign TRAIN rows only. The best epoch is the one with the lowest negative ELBO per character on the
    benign VALIDATION rows (no malicious row and no label is used to choose it).
    Batches     hold URLs of similar length (`bucket_batches`; a random batch of 512 URLs always holds a long one, since the
               mean URL has 49 characters and the mean longest in a random batch is 200). The loss divides by a fixed number
               of characters, so the weight of a character does not depend on the length of the batch it falls in.

Scores saved for every item (higher means more likely malicious), both per character so URL length does not enter
through summation:
    nll_per_char       reconstruction negative log-likelihood per character, with z = the posterior mean mu(x)
    neg_elbo_per_char  (reconstruction NLL + KL) per character. The reconstruction term is averaged over
                       `score_samples` draws of z from q(z | x) (fixed random numbers, so a run repeats). The KL weight is 1
                       here whatever `beta` was in training, so it is the true negative ELBO.

Use (see 4_url_vae.ipynb, which calls `run_url_vae` in src/runner.py):

    model, history = train_vae(train, validation_benign, cfg, seed, device)
    scores = score_vae(model, validation, device)            # DataFrame of reconstruction and negative-ELBO scores
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, fields
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src.loaders import PAD_ID, UNK_ID, VOCAB_SIZE
from src.nn_common import CharGRUEncoder, Tensors, batch_slices, epoch_batches, set_seed, trim
from src.scores import aggregate

START_ID = VOCAB_SIZE                      # decoder input only
EOS_ID = VOCAB_SIZE                        # optional output class, separate from the input vocabulary
NON_SCORE_COLUMNS = ("kl", "n_chars")
LOGVAR_RANGE = (-12.0, 8.0)                # keeps exp(logvar) finite
SCORE_NAMES = ("nll_per_char", "neg_elbo_per_char")


@dataclass
class VAEConfig:
    """Every setting of the URL VAE. The defaults are a first guess, not tuned. Tune on validation data only."""
    # network (4_url_vae.ipynb sweeps latent and beta)
    emb_dim: int = 32
    hidden: int = 64             # GRU size of the encoder and of the decoder
    latent: int = 16
    bidirectional: bool = False  # encoder only
    # training
    epochs: int = 8
    batch_size: int = 512
    lr: float = 2e-3
    grad_clip: float = 5.0
    beta: float = 1.0            # target weight of the KL term
    anneal_epochs: float = 3.0   # beta grows linearly from 0 to `beta` over this many epochs
    word_dropout: float = 0.1
    bucket_batches: int = 50     # batches of similar URL length (see nn_common.epoch_batches). 0 = random batches
    # scoring
    score_samples: int = 4       # draws of z for the negative ELBO
    layers: int = 1
    eos: bool = False
    free_bits: float = 0.0       # minimum batch-mean KL in nats per latent dimension
    patience: int = 0            # 0 disables early stopping
    domain_alpha: float = 0.0    # metadata; the caller supplies Tensors.weight
    topk: int = 8
    window: int = 8
    ngram_order: int = 0         # metadata; the caller supplies background NLLs

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "VAEConfig":
        return cls(**{k: v for k, v in d.items() if k in {f.name for f in fields(cls)}})


# ----------------------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------------------
class URLVAE(nn.Module):
    """GRU encoder, Gaussian latent, autoregressive GRU decoder (see the top of this file)."""

    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = CharGRUEncoder(cfg.emb_dim, cfg.hidden, cfg.bidirectional, cfg.layers)
        self.to_mu = nn.Linear(self.encoder.out_dim, cfg.latent)
        self.to_logvar = nn.Linear(self.encoder.out_dim, cfg.latent)
        self.dec_embedding = nn.Embedding(VOCAB_SIZE + 1, cfg.emb_dim)          # the extra id is the start token
        self.z_to_h = nn.Linear(cfg.latent, cfg.hidden * cfg.layers)
        self.dec_gru = nn.GRU(cfg.emb_dim + cfg.latent, cfg.hidden, batch_first=True, num_layers=cfg.layers)
        self.out = nn.Linear(cfg.hidden, VOCAB_SIZE + int(cfg.eos))

    def encode(self, ids: torch.Tensor, lengths: torch.Tensor):
        """Mean and log-variance of q(z | x) for a batch of trimmed ids (B, T) with their true lengths (B,)."""
        h = self.encoder(ids, lengths)
        return self.to_mu(h), self.to_logvar(h).clamp(*LOGVAR_RANGE)

    def decode(self, ids: torch.Tensor, z: torch.Tensor, word_dropout: float = 0.0) -> torch.Tensor:
        """Logits (B, T + eos, 97 + eos) given z and previous characters (teacher forcing)."""
        prev = ids if self.cfg.eos else ids[:, :-1]
        if word_dropout > 0.0:
            drop = (torch.rand(prev.shape, device=prev.device) < word_dropout) & (prev != PAD_ID)
            prev = torch.where(drop, torch.full_like(prev, UNK_ID), prev)
        start = torch.full((ids.shape[0], 1), START_ID, dtype=ids.dtype, device=ids.device)
        x = self.dec_embedding(torch.cat([start, prev], dim=1))                    # (B, T, emb)
        x = torch.cat([x, z.unsqueeze(1).expand(-1, x.shape[1], -1)], dim=2)
        h = torch.tanh(self.z_to_h(z)).view(ids.shape[0], self.cfg.layers, self.cfg.hidden).transpose(0, 1).contiguous()
        out, _ = self.dec_gru(x, h)
        return self.out(out)

    def position_nll(self, ids: torch.Tensor, lengths: torch.Tensor, z: torch.Tensor,
                     word_dropout: float = 0.0) -> torch.Tensor:
        """One NLL per predicted character (and optional EOS), with zero at padding."""
        logits = self.decode(ids, z, word_dropout)
        targets = ids
        if self.cfg.eos:
            targets = F.pad(ids, (0, 1)).scatter(1, lengths[:, None], EOS_ID)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                             ignore_index=PAD_ID, reduction="none").view(targets.shape)
        mask = torch.arange(targets.shape[1], device=ids.device)[None, :] < n_predicted(lengths, self.cfg)[:, None]
        return ce * mask

    def rec_nll(self, ids: torch.Tensor, z: torch.Tensor, word_dropout: float = 0.0) -> torch.Tensor:
        """Reconstruction NLL summed over each URL's predicted positions, shape (B,)."""
        return self.position_nll(ids, (ids != PAD_ID).sum(dim=1), z, word_dropout).sum(dim=1)


def n_predicted(lengths: torch.Tensor, cfg: VAEConfig) -> torch.Tensor:
    """Number of scored positions, including EOS when enabled."""
    return lengths + int(cfg.eos)


def kl_to_prior(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL( N(mu, diag(exp(logvar))) || N(0, I) ) in nats, shape (B,)."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=1)


# ----------------------------------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def score_vae(model: URLVAE, data: Tensors, device: torch.device, seed: int = 0, samples: int | None = None,
              batch_size: int = 2048, background: np.ndarray | None = None) -> pd.DataFrame:
    """Per-URL scores in the row order of `data`: nll_per_char, neg_elbo_per_char, kl (nats) and n_chars.

    URLs are visited from short to long so each batch is trimmed to its longest URL. The noise for the negative ELBO
    comes from a generator seeded with `seed`, so the same model scores the same data the same way.
    """
    samples = model.cfg.score_samples if samples is None else samples
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    n = len(data)
    scores = {}
    rec_mean = np.zeros(n)
    kl = np.zeros(n)
    order = torch.argsort(data.lengths).cpu().numpy()
    for idx in batch_slices(n, batch_size, order):
        sel = torch.from_numpy(idx).to(device)
        lens = data.lengths[sel]
        ids = trim(data.ids[sel], lens)
        mu, logvar = model.encode(ids, lens)
        pos = model.position_nll(ids, lens, mu)
        pred = n_predicted(lens, model.cfg)
        span = None if data.host_span is None else data.host_span[sel]
        values = aggregate(pos, pred, span, model.cfg.topk, model.cfg.window, "nll_")
        if background is not None:
            bg = torch.as_tensor(background[idx, :pos.shape[1]], device=device, dtype=pos.dtype)
            values.update(aggregate(pos - bg, pred, span, model.cfg.topk, model.cfg.window, "lr_"))
        for name, value in values.items():
            if name not in scores:
                scores[name] = np.zeros(n)
            scores[name][idx] = value.cpu().numpy()
        std = (0.5 * logvar).exp()
        rec = torch.zeros(len(idx), device=device, dtype=torch.float64)
        for _ in range(samples):
            eps = torch.randn(mu.shape, device=device, generator=gen)
            rec += model.rec_nll(ids, mu + eps * std).double()
        rec_mean[idx] = (rec / samples).cpu().numpy()
        kl[idx] = kl_to_prior(mu, logvar).double().cpu().numpy()
    model.train(was_training)
    n_chars = n_predicted(data.lengths, model.cfg).cpu().numpy().astype(float)
    return pd.DataFrame({**scores, "neg_elbo_per_char": (rec_mean + kl) / n_chars, "kl": kl, "n_chars": n_chars})


# ----------------------------------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------------------------------
def train_vae(train: Tensors, validation: Tensors, cfg: VAEConfig, seed: int, device: torch.device, log=print,
              init_state: dict | None = None, negatives: Tensors | None = None, margin: float = 0.0,
              neg_weight: float = 0.0, select: Callable[[URLVAE], float] | None = None,
              report: Callable[[dict], None] | None = None) -> tuple[URLVAE, pd.DataFrame]:
    """Fit the VAE on `train` (benign train URLs) and keep the epoch with the lowest validation negative ELBO per char.

    `validation` must be benign validation URLs unless a custom `select` criterion is supplied.
    Optional negative examples add a hinge penalty; per-URL weights and free bits affect only the training loss.
    Returns (model with the best weights, history DataFrame). The history
    has one row per epoch: beta, the training reconstruction per character and KL per URL, and on the validation URLs the
    negative ELBO per character, the NLL per character (z = mean), the KL per URL, plus the epoch time.
    """
    set_seed(seed)
    model = URLVAE(cfg).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    n = len(train)
    lengths = train.lengths.cpu().numpy()
    predicted = n_predicted(train.lengths, cfg)
    mean_chars = float((lengths + int(cfg.eos)).mean())  # fixed divisor: batch length does not change character weights
    weights = None if train.weight is None else train.weight / train.weight.mean()
    steps_per_epoch = int(np.ceil(n / cfg.batch_size))
    anneal_steps = max(1.0, cfg.anneal_epochs * steps_per_epoch)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    step, best, best_state, best_epoch, rows = 0, float("inf"), None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        rec_sum = torch.zeros((), dtype=torch.float64, device=device)      # summed on the device, read once per epoch
        kl_sum = torch.zeros((), dtype=torch.float64, device=device)
        for idx in epoch_batches(lengths, cfg.batch_size, gen, cfg.bucket_batches):
            sel = torch.from_numpy(idx).to(device)
            lens = train.lengths[sel]
            ids = trim(train.ids[sel], lens)
            beta_t = cfg.beta * min(1.0, step / anneal_steps)
            mu, logvar = model.encode(ids, lens)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            rec = model.rec_nll(ids, z, cfg.word_dropout)
            kl = kl_to_prior(mu, logvar)
            weight = None if weights is None else weights[sel]
            if cfg.free_bits > 0:
                kl_dim = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
                if weight is not None:
                    kl_dim = kl_dim * weight[:, None]
                kl_loss = kl_dim.mean(dim=0).clamp_min(cfg.free_bits).sum()
                rec_loss = rec.mean() if weight is None else (rec * weight).mean()
                loss = (rec_loss + beta_t * kl_loss) / mean_chars
            else:
                per_url = rec + beta_t * kl
                if weight is not None:
                    per_url = per_url * weight
                loss = per_url.sum() / (len(idx) * mean_chars)
            if negatives is not None and len(negatives) and neg_weight > 0:
                neg_idx = torch.randint(len(negatives), (max(1, cfg.batch_size // 4),), generator=gen).to(device)
                neg_lens = negatives.lengths[neg_idx]
                neg_ids = trim(negatives.ids[neg_idx], neg_lens)
                neg_mu, neg_logvar = model.encode(neg_ids, neg_lens)
                neg_z = neg_mu + torch.randn_like(neg_mu) * (0.5 * neg_logvar).exp()
                neg_nll = model.rec_nll(neg_ids, neg_z) / n_predicted(neg_lens, cfg)
                loss = loss + neg_weight * F.relu(margin - neg_nll).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)   # stop at once on NaN or inf
            opt.step()
            step += 1
            rec_sum += rec.detach().sum().double()
            kl_sum += kl.detach().sum().double()
        rec_sum, kl_sum, chars = float(rec_sum), float(kl_sum), float(predicted.sum())
        model.eval()
        val = score_vae(model, validation, device, seed=seed, samples=1)
        row = {"epoch": epoch, "beta": beta_t, "train_rec_per_char": rec_sum / chars, "train_kl": kl_sum / n,
               "val_neg_elbo_per_char": float(val["neg_elbo_per_char"].mean()),
               "val_nll_per_char": float(val["nll_per_char"].mean()), "val_kl": float(val["kl"].mean()),
               "seconds": time.time() - t0}
        criterion = row["val_neg_elbo_per_char"]
        if select is not None:
            criterion = row["select"] = float(select(model))
        rows.append(row)
        if criterion < best:
            best, best_epoch = criterion, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        log(f"  epoch {epoch:2d}/{cfg.epochs}  beta {beta_t:.2f}  train rec/char {row['train_rec_per_char']:.3f}  "
            f"KL {row['train_kl']:.1f}  | val -ELBO/char {row['val_neg_elbo_per_char']:.3f}  val KL {row['val_kl']:.1f}"
            f"{'  (best)' if best_epoch == epoch else ''}  {row['seconds']:.0f}s")
        if report is not None:
            report(row)
        if cfg.patience > 0 and epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    history = pd.DataFrame(rows)
    history["best"] = history["epoch"] == best_epoch
    return model, history


# ----------------------------------------------------------------------------------------------------------------------
# Saving the model
# ----------------------------------------------------------------------------------------------------------------------
def save_vae(folder: Path | str, model: URLVAE, history: pd.DataFrame, seed: int) -> Path:
    """Write model.pt (weights and settings) and history.csv in `folder` (data/artifacts/url_vae/seed<k>, git-ignored)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.cfg.to_dict(), "seed": int(seed)}, folder / "model.pt")
    history.to_csv(folder / "history.csv", index=False)
    return folder / "model.pt"


def load_vae(folder: Path | str, device: torch.device) -> URLVAE:
    """Load a model saved by save_vae."""
    blob = torch.load(Path(folder) / "model.pt", map_location=device)
    model = URLVAE(VAEConfig.from_dict(blob["config"])).to(device)
    model.load_state_dict(blob["state_dict"])
    return model.eval()
