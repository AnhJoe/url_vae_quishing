"""Kingma M2: a labelled/unlabelled character-sequence VAE with a binary classifier."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src.loaders import PAD_ID, UNK_ID, VOCAB_SIZE
from src.nn_common import CharGRUEncoder, Tensors, batch_slices, epoch_batches, set_seed, trim
from src.url_vae import LOGVAR_RANGE, kl_to_prior

START_ID = EOS_ID = VOCAB_SIZE


@dataclass
class M2Config:
    emb_dim: int = 64
    hidden: int = 256
    layers: int = 1
    latent: int = 16
    epochs: int = 20
    batch_size: int = 512
    lr: float = 2e-3
    grad_clip: float = 5.0
    alpha: float = 10.0
    beta: float = 1.0
    anneal_epochs: float = 3.0
    word_dropout: float = 0.1
    patience: int = 4
    bucket_batches: int = 50


class M2(nn.Module):
    """q(y|x), q(z|x,y), and an autoregressive p(x|y,z) that also predicts EOS."""

    def __init__(self, cfg: M2Config):
        super().__init__()
        self.cfg = cfg
        self.classifier = CharGRUEncoder(cfg.emb_dim, cfg.hidden, layers=cfg.layers)
        self.classifier_head = nn.Linear(self.classifier.out_dim, 1)
        self.encoder = CharGRUEncoder(cfg.emb_dim, cfg.hidden, layers=cfg.layers)
        self.to_mu = nn.Linear(self.encoder.out_dim + 2, cfg.latent)
        self.to_logvar = nn.Linear(self.encoder.out_dim + 2, cfg.latent)
        self.dec_embedding = nn.Embedding(VOCAB_SIZE + 1, cfg.emb_dim)
        self.z_to_h = nn.Linear(cfg.latent + 2, cfg.layers * cfg.hidden)
        self.dec_gru = nn.GRU(cfg.emb_dim + cfg.latent + 2, cfg.hidden, num_layers=cfg.layers, batch_first=True)
        self.out = nn.Linear(cfg.hidden, VOCAB_SIZE + 1)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """The logit of malicious for each URL."""
        return self.classifier_head(self.classifier(ids, lengths)).squeeze(1)

    def encode(self, state: torch.Tensor, y: torch.Tensor):
        h = torch.cat((state, y), dim=1)
        return self.to_mu(h), self.to_logvar(h).clamp(*LOGVAR_RANGE)

    def rec_nll(self, ids: torch.Tensor, lengths: torch.Tensor, z: torch.Tensor, y: torch.Tensor,
                word_dropout: float = 0.0) -> torch.Tensor:
        """Masked character plus EOS NLL (nats per URL)."""
        previous = torch.cat((ids.new_full((len(ids), 1), START_ID), ids), dim=1)
        if word_dropout > 0:
            dropped = (torch.rand_like(previous, dtype=torch.float32) < word_dropout)
            dropped &= (previous != START_ID) & (previous != PAD_ID)
            previous = previous.masked_fill(dropped, UNK_ID)
        condition = torch.cat((z, y), dim=1)
        emb = self.dec_embedding(previous)
        inputs = torch.cat((emb, condition[:, None, :].expand(-1, emb.shape[1], -1)), dim=2)
        hidden = self.z_to_h(condition).reshape(len(ids), self.cfg.layers, self.cfg.hidden).transpose(0, 1).contiguous()
        logits, _ = self.dec_gru(inputs, hidden)
        targets = F.pad(ids, (0, 1), value=PAD_ID).scatter(1, lengths[:, None], EOS_ID)
        nll = F.cross_entropy(self.out(logits).transpose(1, 2), targets, reduction="none")
        mask = torch.arange(targets.shape[1], device=ids.device)[None, :] <= lengths[:, None]
        return (nll * mask).sum(dim=1)

    def labelled_loss(self, ids, lengths, state, y, beta):
        onehot = F.one_hot(y, num_classes=2).to(state.dtype)
        mu, logvar = self.encode(state, onehot)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        rec = self.rec_nll(ids, lengths, z, onehot, self.cfg.word_dropout)
        return rec + beta * kl_to_prior(mu, logvar) + math.log(2.0)

    def unlabelled_loss(self, ids, lengths, beta):
        logits = self(ids, lengths)
        log_q = torch.stack((F.logsigmoid(-logits), F.logsigmoid(logits)), dim=1)
        q = log_q.exp()
        state = self.encoder(ids, lengths)
        # Enumerate both labels in one decoder batch; q(z|x) reads each URL only once.
        losses = self.labelled_loss(ids.repeat(2, 1), lengths.repeat(2), state.repeat(2, 1),
                                    torch.arange(2, device=ids.device).repeat_interleave(len(ids)), beta)
        losses = losses.reshape(2, len(ids)).transpose(0, 1)
        return (q * (losses + log_q)).sum(dim=1)


@torch.no_grad()
def _logits_of(model: M2, data: Tensors, device) -> np.ndarray:
    was_training = model.training
    model.eval()
    out = np.empty(len(data), dtype=np.float64)
    order = torch.argsort(data.lengths).cpu().numpy()
    for idx in batch_slices(len(data), model.cfg.batch_size, order):
        sel = torch.from_numpy(idx).to(device)
        lengths = data.lengths[sel]
        out[idx] = model(trim(data.ids[sel], lengths), lengths).double().cpu().numpy()
    model.train(was_training)
    return out


def score_m2(model: M2, data: Tensors, device) -> np.ndarray:
    """q(y=malicious|x), float64, in input row order."""
    logits = _logits_of(model, data, device)
    return torch.from_numpy(logits).sigmoid().numpy()


def train_m2(labelled: Tensors, unlabelled: Tensors, validation: Tensors, cfg: M2Config, seed, device,
             log=print, report=None) -> tuple[M2, pd.DataFrame]:
    """Train M2, cycling the smaller pool; select the epoch with lowest validation classifier BCE."""
    if not len(labelled) or not len(validation):
        raise ValueError("M2 requires nonempty labelled training and validation sets")
    if not np.isin(labelled.labels, (0, 1)).all() or not np.isin(validation.labels, (0, 1)).all():
        raise ValueError("M2 labelled and validation labels must be 0 or 1")
    if cfg.epochs < 1 or cfg.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    set_seed(seed)
    model = M2(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    y = torch.as_tensor(labelled.labels, device=device, dtype=torch.long)
    lengths_l = labelled.lengths.cpu().numpy()
    lengths_u = unlabelled.lengths.cpu().numpy()
    mean_chars = float((lengths_l.sum() + lengths_u.sum()) / (len(labelled) + len(unlabelled)) + 1)
    steps_per_epoch = max(math.ceil(len(labelled) / cfg.batch_size), math.ceil(len(unlabelled) / cfg.batch_size))
    anneal_steps = max(1.0, cfg.anneal_epochs * steps_per_epoch)
    gen = torch.Generator().manual_seed(int(seed))
    best, best_state, best_epoch, step, rows = float("inf"), None, 0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        started = time.time()
        model.train()
        batches_l = epoch_batches(lengths_l, cfg.batch_size, gen, cfg.bucket_batches)
        batches_u = epoch_batches(lengths_u, cfg.batch_size, gen, cfg.bucket_batches)
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        bce_sum = torch.zeros_like(loss_sum)
        seen, seen_l = 0, 0
        for batch in range(steps_per_epoch):
            idx = batches_l[batch % len(batches_l)]
            sel = torch.from_numpy(idx).to(device)
            lengths = labelled.lengths[sel]
            ids = trim(labelled.ids[sel], lengths)
            beta = cfg.beta * min(1.0, step / anneal_steps)
            bce = F.binary_cross_entropy_with_logits(model(ids, lengths), y[sel].float(), reduction="sum")
            objective = model.labelled_loss(ids, lengths, model.encoder(ids, lengths), y[sel], beta).sum()
            count = len(idx)
            if batches_u:
                idx_u = batches_u[batch % len(batches_u)]
                sel_u = torch.from_numpy(idx_u).to(device)
                lengths = unlabelled.lengths[sel_u]
                objective = objective + model.unlabelled_loss(trim(unlabelled.ids[sel_u], lengths), lengths, beta).sum()
                count += len(idx_u)
            objective = objective + cfg.alpha * bce
            loss = objective / (count * mean_chars)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            opt.step()
            step += 1
            loss_sum += objective.detach().double()
            bce_sum += bce.detach().double()
            seen += count
            seen_l += len(idx)
        logits = _logits_of(model, validation, device)
        val_bce = float(np.mean(np.logaddexp(0.0, logits) - validation.labels * logits))
        row = {"epoch": epoch, "beta": beta, "train_loss_per_char": float(loss_sum) / (seen * mean_chars),
               "train_bce": float(bce_sum) / seen_l, "val_bce": val_bce, "seconds": time.time() - started}
        rows.append(row)
        if val_bce < best:
            best, best_epoch = val_bce, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        log(f"  epoch {epoch:2d}/{cfg.epochs}  train BCE {row['train_bce']:.4f}  val BCE {val_bce:.4f}"
            f"{'  (best)' if best_epoch == epoch else ''}  {row['seconds']:.0f}s")
        if report is not None:
            report(row)
        if cfg.patience > 0 and epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    history = pd.DataFrame(rows)
    history["best"] = history["epoch"] == best_epoch
    return model, history
