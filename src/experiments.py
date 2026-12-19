"""Ablation study on top of the frozen project: shared context, Ray trainables and the stages run by scripts/pipeline.py.

Everything selects on VALIDATION only (benign validation thresholds, recall at 1% FPR + 0.01 AUROC). Label-using methods see
only a budget of malicious labels, sampled by whole domains, in train and in validation. Test scores are written to disk
for the final stage and never read before it. Outputs go to results/ablation[_quick]/ and data/artifacts/ablation[_quick]/,
so the frozen results are never touched. Progress is kept in <results>/ledger.json, so every stage can be resumed.
"""
from __future__ import annotations

import fcntl
import functools
import json
import os
import socket
import time
from contextlib import contextmanager

# variable sequence lengths fragment the caching allocator badly (65 GB reserved for 20 GB used); must precede CUDA init
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluate import save_scores, val_metrics
from src.floors import FLOORS, fit_floor, floor_scores
from src.ngram import CharNGram
from src.nn_common import Tensors, encode_items_cached, get_device, to_tensors
from src.prepare_data import ITEMS_FILE, RESPLIT_FILE, load_items
from src.runner import quick_subset
from src.semi import budget_mask, calib_mask, domain_weights
from src.url_vae import NON_SCORE_COLUMNS, URLVAE, VAEConfig, load_vae, save_vae, score_vae, train_vae

ROOT = Path(__file__).resolve().parents[1]
FB = FLOORS["floorB_url"]["features"]
OBJ_COL = "neg_elbo_per_char"            # base A is tuned on the frozen headline score
GAIN = 0.005                             # a fix joins the stack when it beats its comparison by more than this (val objective)
PREVALENCE = 0.5725


def dirs(quick: bool, items_file: str = ITEMS_FILE) -> tuple[Path, Path, Path]:
    """(results, artifacts, ray storage) for a mode. The re-split gets its own folders."""
    tag = ("_quick" if quick else "") + ("_resplit" if items_file == RESPLIT_FILE else "")
    return (ROOT / "results" / f"ablation{tag}", ROOT / "data" / "artifacts" / f"ablation{tag}",
            ROOT / "data" / "ray" / f"ablation{tag}")


# ----------------------------------------------------------------------------------------------------------------------
# Ledger
# ----------------------------------------------------------------------------------------------------------------------
class Ledger:
    """JSON ledger shared by the two Sparks over NFS: every read goes to disk, every write happens under a file lock.
    `claim(unit)` hands a unit of work to the first host that asks; a restarted host takes its own claims back."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = path.with_suffix(".lock")
        self.host = socket.gethostname()

    def _read(self) -> dict:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                data = self._read()
                yield data
                tmp = self.path.with_suffix(f".{self.host}.tmp")
                tmp.write_text(json.dumps(data, indent=2, default=float))
                tmp.replace(self.path)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    @property
    def data(self) -> dict:
        return self._read()

    def get(self, key, default=None):
        return self._read().get(key, default)

    def put(self, key, value) -> None:
        with self._locked() as d:
            d[key] = value

    def put_in(self, keys: list[str], value) -> None:
        with self._locked() as d:
            node = d
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = value

    def get_in(self, keys: list[str], default=None):
        node = self._read()
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    def claim(self, unit: str) -> bool:
        with self._locked() as d:
            owner = d.setdefault("claims", {}).get(unit)
            if owner not in (None, self.host):
                return False
            d["claims"][unit] = self.host
            return True

    def done(self, unit: str) -> bool:
        return bool(self.get_in(["done", unit]))

    def mark_done(self, unit: str) -> None:
        self.put_in(["done", unit], True)


def wait_for(cond, what: str, every: int = 60, log=print) -> None:
    """Block until cond() is true (work another Spark claimed)."""
    if not cond():
        log(f"waiting for {what} (claimed by the other Spark)", flush=True)
        while not cond():
            time.sleep(every)


# ----------------------------------------------------------------------------------------------------------------------
# Context: items, encodings, masks, tensors, n-gram backgrounds (one per process, cached)
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Ctx:
    items: pd.DataFrame
    enc: object
    dev: torch.device
    quick: bool
    items_file: str
    masks: dict = field(default_factory=dict)
    _t: dict = field(default_factory=dict)
    _bg: dict = field(default_factory=dict)
    _ng: dict = field(default_factory=dict)

    def mask(self, key: str) -> np.ndarray:
        """Masks by name. 'trainmal@<b>@<s>' / 'valmal@<b>@<s>' are budget samples (b = 'all' or an int, s = sample seed),
        'capval@<b>@<s>' is benign validation plus that validation sample."""
        if key not in self.masks:
            kind, b, s = key.split("@")
            budget = None if b == "all" else int(b)
            if kind == "trainmal":
                m = budget_mask(self.items, "train", budget, int(s))
            elif kind == "valmal":
                m = budget_mask(self.items, "validation", budget, int(s))
            elif kind == "capval":
                m = self.mask("val_ben") | self.mask(f"valmal@{b}@{s}")
            else:
                raise KeyError(key)
            self.masks[key] = m
        return self.masks[key]

    def T(self, key: str, alpha: float = 0.0) -> Tensors:
        k = (key, alpha)
        if k not in self._t:
            t = to_tensors(self.items, self.enc, self.mask(key), self.dev)
            if alpha:
                t.weight = torch.from_numpy(domain_weights(self.items, self.mask(key), alpha)).to(self.dev)
            self._t[k] = t
        return self._t[k]

    def y(self, key: str) -> np.ndarray:
        return self.items["label"].to_numpy()[self.mask(key)]

    def feats(self, key: str) -> pd.DataFrame:
        return self.items.loc[self.mask(key), FB].reset_index(drop=True).astype("float64")

    def ngram(self, order: int, eos: bool) -> CharNGram:
        if (order, eos) not in self._ng:
            m = self.mask("fit")
            self._ng[(order, eos)] = CharNGram(order, eos).fit(self.enc.ids[m], self.enc.lengths[m])
        return self._ng[(order, eos)]

    def background(self, order: int, eos: bool, key: str) -> np.ndarray:
        k = (order, eos, key)
        if k not in self._bg:
            m = self.mask(key)
            self._bg[k] = self.ngram(order, eos).position_nll(self.enc.ids[m], self.enc.lengths[m])
        return self._bg[k]


@functools.cache
def ctx(quick: bool = False, items_file: str = ITEMS_FILE) -> Ctx:
    items = load_items(ROOT / "data" / "processed", file=items_file)
    if quick:
        items = quick_subset(items)
    enc = encode_items_cached(items, ROOT / "data" / "processed")
    c = Ctx(items=items, enc=enc, dev=get_device("auto"), quick=quick, items_file=items_file)
    split, cls = items["split"].to_numpy(), items["cls"].to_numpy()
    calib = calib_mask(items)
    c.masks.update({
        "calib": calib,
        "fit": (split == "train") & (cls == "benign") & ~calib,
        "train_ben": (split == "train") & (cls == "benign"),
        "val_ben": (split == "validation") & (cls == "benign"),
        "val": split == "validation",
        "test": split == "test",
    })
    return c


TRIAL_GPU_FRACTION = 0.35      # GPU and system memory are one pool on the GB10: two trials must leave room for the OS


def _ctx_of(config: dict) -> Ctx:
    c = ctx(bool(config.get("_quick", False)), config.get("_items", ITEMS_FILE))
    if "_gpu_frac" in config and c.dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(config["_gpu_frac"]))
    return c


def _hp(config: dict) -> dict:
    return {k: v for k, v in config.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------------------------------------------------
# Scoring helpers
# ----------------------------------------------------------------------------------------------------------------------
def score_split(c: Ctx, model: URLVAE, key: str, samples: int | None = None, seed: int = 0) -> pd.DataFrame:
    """All VAE scores of the rows of `key` (with the n-gram ratio scores when cfg.ngram_order > 0)."""
    cfg = model.cfg
    bg = c.background(cfg.ngram_order, cfg.eos, key) if cfg.ngram_order else None
    return score_vae(model, c.T(key), c.dev, seed=seed, samples=samples, background=bg)


def score_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in NON_SCORE_COLUMNS]


def metrics(y: np.ndarray, s: np.ndarray) -> dict:
    return {k: float(v) for k, v in val_metrics(y, np.asarray(s, dtype=float)).items()}


def best_column(y: np.ndarray, df: pd.DataFrame, cols=None) -> tuple[str, dict]:
    cols = cols or score_columns(df)
    res = {col: metrics(y, df[col].to_numpy()) for col in cols}
    best = max(res, key=lambda col: res[col]["objective"])
    return best, res[best]


def fusion_scores(c: Ctx, col: str, calib_df: pd.DataFrame, target_df: pd.DataFrame, key: str) -> np.ndarray:
    """Fix E: one benign Gaussian over [VAE score, floor-B features], fitted on the held-out benign calib fold."""
    fit_rows = c.feats("calib").assign(_vae=calib_df[col].to_numpy())
    # host_is_ip is (almost) never set among benign URLs, so the small calib fold can hold no IP host at all
    feats = [f for f in FB + ["_vae"] if fit_rows[f].std() > 0]
    floor = fit_floor(fit_rows, feats)
    return floor_scores(floor, c.feats(key).assign(_vae=target_df[col].to_numpy()))


@dataclass
class ScoreSpec:
    """How the final benign score is read from a model: a column, optionally fused with floor-B features (fix E)."""
    col: str = OBJ_COL
    fusion: bool = False

    def apply(self, c: Ctx, model: URLVAE, key: str, samples: int | None = None, seed: int = 0,
              calib_df: pd.DataFrame | None = None) -> np.ndarray:
        df = score_split(c, model, key, samples, seed)
        if not self.fusion:
            return df[self.col].to_numpy()
        calib_df = calib_df if calib_df is not None else score_split(c, model, "calib", samples, seed)
        return fusion_scores(c, self.col, calib_df, df, key)


def vae_cfg(hp: dict, **fixed) -> VAEConfig:
    return VAEConfig(**{**VAEConfig().to_dict(), **hp, **fixed})


# ----------------------------------------------------------------------------------------------------------------------
# Benign VAE training with validation selection (used by the search trainable and by every final run)
# ----------------------------------------------------------------------------------------------------------------------
def train_benign(c: Ctx, cfg: VAEConfig, seed: int, spec: ScoreSpec, report=None, log=lambda *a: None):
    """Train on the benign fit rows, keep the epoch with the best validation objective of `spec` (1 ELBO sample)."""
    y = c.y("val")
    last = {}

    def select(model):
        calib_df = score_split(c, model, "calib", 1) if spec.fusion else None
        m = metrics(y, spec.apply(c, model, "val", samples=1, calib_df=calib_df))
        last.update(m)
        return -m["objective"]

    def rep(row):
        if report:
            report({"objective": last["objective"], "auroc": last["auroc"], "recall": last["recall"],
                    "val_neg_elbo_per_char": row.get("val_neg_elbo_per_char")})

    return train_vae(c.T("fit", cfg.domain_alpha), c.T("val_ben"), cfg, seed, c.dev, log, select=select, report=rep)


BASE_FIXED = {"epochs": 60, "patience": 5}


def base_space():
    from ray import tune
    return {
        "emb_dim": tune.choice([32, 64, 128]),
        "hidden": tune.choice([128, 256, 512, 1024]),
        "layers": tune.randint(1, 4),
        "latent": tune.choice([8, 16, 32, 64]),
        "beta": tune.loguniform(0.01, 1.0),
        "free_bits": tune.choice([0.0, 0.05, 0.1, 0.25]),
        "lr": tune.loguniform(3e-4, 3e-3),
        "batch_size": tune.choice([256, 512, 1024]),
        "word_dropout": tune.uniform(0.0, 0.4),
        "bidirectional": tune.choice([False, True]),
    }


BASE_START = {"emb_dim": 32, "hidden": 128, "layers": 1, "latent": 32, "beta": 1.0, "free_bits": 0.0, "lr": 2e-3,
              "batch_size": 512, "word_dropout": 0.1, "bidirectional": False}


def benign_trainable(config: dict) -> None:
    """Ray trainable for base A and for the joint stack search. Fixed settings and the score spec ride in `_` keys."""
    from ray import tune
    c = _ctx_of(config)
    cfg = vae_cfg(_hp(config), **config.get("_fixed", {}))
    spec = ScoreSpec(**config.get("_spec", {}))
    train_benign(c, cfg, 0, spec, report=tune.report)


# ----------------------------------------------------------------------------------------------------------------------
# Persisting a benign run
# ----------------------------------------------------------------------------------------------------------------------
def save_benign_scores(c: Ctx, results: Path, name: str, seed: int, model: URLVAE, spec: ScoreSpec | None = None,
                       all_columns: bool = False) -> dict:
    """Write validation and test scores (every column when all_columns, else just `spec` as score 'score').
    Returns the VALIDATION metrics only."""
    out = {}
    if all_columns:
        dfs = {k: score_split(c, model, k, seed=seed) for k in ("val", "test")}
        for col in score_columns(dfs["val"]):
            for k, split in (("val", "validation"), ("test", "test")):
                save_scores(results, name, col, seed, split, c.items["item_id"].to_numpy()[c.mask(k)], dfs[k][col])
            out[col] = metrics(c.y("val"), dfs["val"][col].to_numpy())
        return out
    calib_df = score_split(c, model, "calib", seed=seed) if spec.fusion else None
    for k, split in (("val", "validation"), ("test", "test")):
        s = spec.apply(c, model, k, seed=seed, calib_df=calib_df)
        save_scores(results, name, "score", seed, split, c.items["item_id"].to_numpy()[c.mask(k)], s)
        if k == "val":
            out["score"] = metrics(c.y("val"), s)
    return out


def benign_run(c: Ctx, art: Path, name: str, cfg: VAEConfig, seed: int, spec: ScoreSpec, log=print) -> URLVAE:
    """Train (or load if already saved) one benign model."""
    folder = art / name / f"seed{seed}"
    if (folder / "model.pt").exists():
        return load_vae(folder, c.dev)
    log(f"{name} seed {seed}: training {cfg}")
    model, hist = train_benign(c, cfg, seed, spec, log=log)
    save_vae(folder, model, hist, seed)
    return model


# ----------------------------------------------------------------------------------------------------------------------
# Semi-supervised trainables (one search per method and label budget, tuned on budget-capped validation)
# ----------------------------------------------------------------------------------------------------------------------
def _semi_ctx(config: dict):
    c = _ctx_of(config)
    b, s = config["_budget"], int(config.get("_sample_seed", 0))
    return c, b, s, f"trainmal@{b}@{s}", f"capval@{b}@{s}"


def _benign_base(c: Ctx, config: dict) -> URLVAE:
    return load_vae(Path(config["_benign_dir"]), c.dev)


def s2_trainable(config: dict, report=None):
    """S2: char model fine-tuned on the labelled malicious URLs from the benign model; score = NLL_benign - NLL_malicious."""
    from src.semi import generative_ratio
    report = report or __import__("ray").tune.report
    c, b, s, trk, cvk = _semi_ctx(config)
    ben = _benign_base(c, config)
    cfg = vae_cfg({**ben.cfg.to_dict(), **_hp(config)}, epochs=30, patience=3)
    y = c.y(cvk)
    ben_val = score_split(c, ben, cvk)
    last = {}

    def select(model):
        mal = score_vae(model, c.T(cvk), c.dev, samples=1)
        gr = generative_ratio(ben_val, mal)
        col, m = best_column(y, gr)
        last.update(m, col=col)
        return -m["objective"]

    # train_malicious_lm with an epoch criterion: the kept epoch is the one with the best capped-validation objective
    model, hist = train_vae(c.T(trk), c.T(f"valmal@{b}@{s}"), cfg, int(config.get("_seed", 0)), c.dev, lambda *a: None,
                            init_state=ben.state_dict(), select=select,
                            report=lambda row: report({k: last[k] for k in ("objective", "auroc", "recall")}))
    select(model)          # leave `last` describing the kept epoch
    return model, last


def s3_trainable(config: dict, report=None):
    """S3: benign VAE fine-tuned with a hinge pushing labelled malicious NLL per char above a margin."""
    from src.semi import finetune_hinge
    report = report or __import__("ray").tune.report
    c, b, s, trk, cvk = _semi_ctx(config)
    ben = _benign_base(c, config)
    hp = _hp(config)
    margin, w = hp.pop("margin"), hp.pop("neg_weight")
    cfg = vae_cfg({**ben.cfg.to_dict(), **hp}, epochs=20, patience=3)
    y = c.y(cvk)
    last = {}

    def select(model):
        col, m = best_column(y, score_split(c, model, cvk, samples=1), [col for col in ("nll_per_char", "nll_topk", "nll_window", "neg_elbo_per_char")])
        last.update(m, col=col)
        return -m["objective"]

    model, hist = finetune_hinge(ben, c.T("fit", ben.cfg.domain_alpha), c.T(trk), c.T("val_ben"), cfg, margin, w, select,
                                 int(config.get("_seed", 0)), c.dev,
                                 report=lambda row: report({k: last[k] for k in ("objective", "auroc", "recall")}))
    return model, last


def _m2_data(c: Ctx, b, s: int):
    """S4 data: benign fit domains halved; labelled = half + labelled malicious, unlabelled = other half + unlabelled
    malicious train URLs sampled to the dataset prevalence (a realistic unlabelled traffic mix)."""
    rng = np.random.default_rng(s)
    fit = c.mask("fit")
    doms = c.items["domain"].to_numpy()
    uniq = np.unique(doms[fit])
    half = set(rng.permutation(uniq)[: len(uniq) // 2])
    in_half = np.fromiter((d in half for d in doms), bool, len(doms))
    lab_ben, pool_ben = fit & in_half, fit & ~in_half
    lab_mal = c.mask(f"trainmal@{b}@{s}")
    rest_mal = np.flatnonzero((c.items["split"].to_numpy() == "train") & (c.items["label"].to_numpy() == 1) & ~lab_mal)
    n_mal = min(len(rest_mal), int(pool_ben.sum() * PREVALENCE / (1 - PREVALENCE)))
    pool_mal = np.zeros(len(doms), bool)
    pool_mal[rng.choice(rest_mal, n_mal, replace=False)] = True
    key_l, key_u = f"m2lab@{b}@{s}", f"m2pool@{b}@{s}"
    c.masks[key_l], c.masks[key_u] = lab_ben | lab_mal, pool_ben | pool_mal
    return c.T(key_l), c.T(key_u)


def s4_trainable(config: dict, report=None):
    """S4: Kingma M2 semi-supervised VAE; score = q(malicious | x)."""
    from src.m2 import M2Config, score_m2, train_m2
    report = report or __import__("ray").tune.report
    c, b, s, trk, cvk = _semi_ctx(config)
    lab, pool = _m2_data(c, b, s)
    cfg = M2Config(**{**M2Config().__dict__, **_hp(config)})
    model, hist = train_m2(lab, pool, c.T(cvk), cfg, int(config.get("_seed", 0)), c.dev, log=lambda *a: None)
    m = metrics(c.y(cvk), score_m2(model, c.T(cvk), c.dev))
    report(m)
    return model, m


def ref_trainable(config: dict, report=None):
    """Budget-matched supervised reference: all benign train + the labelled malicious URLs, positives up-weighted."""
    from src.supervised import SupervisedConfig, score_classifier, train_classifier
    from src.nn_common import concat
    report = report or __import__("ray").tune.report
    c, b, s, trk, cvk = _semi_ctx(config)
    train = concat(c.T("train_ben"), c.T(trk))
    n_pos = int(c.mask(trk).sum())
    cfg = SupervisedConfig(**{**SupervisedConfig().to_dict(), **_hp(config), "epochs": 20, "patience": 3,
                              "pos_weight": float(c.mask("train_ben").sum() / max(n_pos, 1))})
    model, hist = train_classifier(train, c.T(cvk), cfg, int(config.get("_seed", 0)), c.dev, log=lambda *a: None)
    m = metrics(c.y(cvk), score_classifier(model, c.T(cvk), c.dev))
    report(m)
    return model, m


def semi_spaces():
    from ray import tune
    return {
        "S2": {"lr": tune.loguniform(1e-4, 2e-3), "word_dropout": tune.uniform(0.0, 0.3), "beta": tune.loguniform(0.01, 1.0)},
        "S3": {"lr": tune.loguniform(1e-4, 2e-3), "margin": tune.uniform(2.0, 6.0), "neg_weight": tune.loguniform(0.01, 1.0)},
        "S4": {"emb_dim": tune.choice([32, 64]), "hidden": tune.choice([128, 256, 512]), "latent": tune.choice([8, 16, 32]),
               "alpha": tune.loguniform(1.0, 100.0), "lr": tune.loguniform(3e-4, 3e-3), "word_dropout": tune.uniform(0.0, 0.3)},
        "ref": {"emb_dim": tune.choice([32, 64]), "hidden": tune.choice([128, 256, 512]), "layers": tune.randint(1, 3),
                "lr": tune.loguniform(3e-4, 3e-3), "weight_decay": tune.loguniform(1e-7, 1e-3)},
    }


SEMI_TRAINABLES = {"S2": s2_trainable, "S3": s3_trainable, "S4": s4_trainable, "ref": ref_trainable}


def ray_trainable(fn):
    """The semi trainables return (model, last) for the final stage; Ray errors any trial whose function returns
    something other than a number or dict, and an errored trial never counts toward the plateau rule."""
    @functools.wraps(fn)
    def run(config: dict) -> None:
        fn(config)
    return run


# ASHA only helps where a trainable reports every epoch
SEMI_MAX_T = {"S2": 30, "S3": 20, "S4": 1, "ref": 1}


def s1_fit(c: Ctx, ben: URLVAE, b, s: int, seed: int = 0):
    """S1 stacking: every benign-VAE score + floor-B features -> logistic regression on calib benign + labelled malicious."""
    from src.semi import fit_stacker
    trk, cvk = f"trainmal@{b}@{s}", f"capval@{b}@{s}"

    def X(key):
        df = score_split(c, ben, key, seed=seed)
        return np.column_stack([df[score_columns(df)].to_numpy(), c.feats(key).to_numpy()])

    st = fit_stacker(X("calib"), X(trk), X(cvk), c.y(cvk), seed=seed)
    return st, X


def budget_key(b) -> str:
    return "all" if b is None else str(b)
