"""Stages of the ablation study (see src/experiments.py). Run from the repo root with the venv active:

    python scripts/pipeline.py base_search|ablate|stack|semi|final|resplit|all [--quick]

Every stage resumes: Ray searches restore from data/ray/, trained models load from data/artifacts/ablation*/, and the
ledger (results/ablation*/ledger.json) records what each stage decided. Only `final` and `resplit` read test scores.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import experiments as X  # noqa: E402
from src.evaluate import save_scores  # noqa: E402
from src.prepare_data import ITEMS_FILE, RESPLIT_FILE  # noqa: E402
from src.scores import aggregate  # noqa: E402

SEEDS = (0, 1, 2)


SEMI_WINDOW = 20  # semi spaces have 2-4 hyperparameters, so they plateau sooner than the 10-D benign search


def search_kw(quick: bool) -> dict:
    return ({"window": 2, "delta": 10.0, "max_trials": 2} if quick else {}) | {"concurrency": 2, "gpu_per_trial": 0.5}


def fixed_base(quick: bool) -> dict:
    return {"epochs": 2, "patience": 0} if quick else dict(X.BASE_FIXED)


def _trials(ray: Path, name: str) -> tuple[list[dict], list[float]]:
    """(configs, best objective) of every trial of a search that reported at least once, for warm starts."""
    import json
    configs, rewards = [], []
    for d in sorted((ray / name).glob("*/result.json")):
        rows = [json.loads(line) for line in d.read_text().splitlines() if line.strip()]
        vals = [r["objective"] for r in rows if r.get("objective") is not None]
        if vals:
            configs.append(X._hp(json.loads((d.parent / "params.json").read_text())))
            rewards.append(max(vals))
    return configs, rewards


def shared_search(L: X.Ledger, ray: Path, name: str, trainable, space: dict, start: dict, helper: bool, **kw):
    """One search space worked by both Sparks: waffle runs `name`, boysen runs `name@<host>` warm-started with
    waffle's finished trials, and one plateau rule counts the finished trials of both (a shared log).
    The primary returns the better best config of the two; the helper returns None."""
    import json
    from src.tune import run_search
    log = ray / f"{name}.plateau.jsonl"
    if helper:
        configs, rewards = _trials(ray, name)
        L.put_in(["search_helpers", name], L.host)
        print(f"helping {name} with a warm start of {len(configs)} trials", flush=True)
        run_search(f"{name}@{L.host}", trainable, space, ray, points_to_evaluate=configs or None,
                   evaluated_rewards=rewards or None, seed=1, shared_log=log, **kw)
        return None
    best, df = run_search(name, trainable, space, ray, points_to_evaluate=[start], shared_log=log, **kw)
    out = [(float(df["objective"].max()), best, len(df))]
    helper_host = L.get_in(["search_helpers", name])
    if helper_host:
        hb = ray / f"{name}@{helper_host}" / "best.json"
        X.wait_for(hb.exists, f"the helper search {name}@{helper_host}")
        h = json.loads(hb.read_text())
        out.append((float(h["objective"]), h["config"], len(list((ray / f"{name}@{helper_host}").glob("*/params.json")))))
    obj, cfg, _ = max(out, key=lambda t: t[0])
    return cfg, obj, sum(n for *_, n in out)


def base_space_of(q: bool) -> dict:
    return {**X.base_space(), "_quick": q, "_items": ITEMS_FILE, "_gpu_frac": X.TRIAL_GPU_FRACTION,
            "_fixed": fixed_base(q), "_spec": {"col": X.OBJ_COL}}


def stage_base_search(q: bool, L: X.Ledger, ray: Path, helper: bool = False) -> None:
    if L.get("base_a"):
        print("base_search: done", L.get("base_a"))
        return
    ep = fixed_base(q)["epochs"]
    r = shared_search(L, ray, "base_a", X.benign_trainable, base_space_of(q), X.BASE_START, helper,
                      max_t=ep, grace=min(4, ep), **search_kw(q))
    if r is None:
        return
    best, obj, n = r
    L.put("base_a", {"hp": X._hp(best), "fixed": fixed_base(q), "n_trials": int(n), "best_objective": obj})
    print("base_search:", L.get("base_a"), flush=True)


ABLATE_RETRAINS = (("D", "eos", {"eos": True}), ("G", "alpha0.5", {"domain_alpha": 0.5}),
                   ("G", "alpha1", {"domain_alpha": 1.0}))


def ablate_help(q: bool, L: X.Ledger, art: Path) -> None:
    """Helper side of the ablation: train whichever retrained variants nobody has claimed yet."""
    X.wait_for(lambda: L.get("base_a"), "the base search result", every=120)
    if L.get("ablate"):
        return
    c = X.ctx(q)
    a = L.get("base_a")
    for _, name, extra in ABLATE_RETRAINS:
        shared_benign(c, art, L, f"train:{art.name}:A_{name}:0", f"A_{name}", X.vae_cfg(a["hp"], **a["fixed"], **extra),
                      0, X.ScoreSpec(X.OBJ_COL))


def stage_ablate(q: bool, L: X.Ledger, art: Path) -> None:
    if L.get("ablate"):
        print("ablate: done")
        return
    c = X.ctx(q)
    a = L.get("base_a")
    cfg = X.vae_cfg(a["hp"], **a["fixed"])
    spec = X.ScoreSpec(X.OBJ_COL)
    A = shared_benign(c, art, L, f"train:{art.name}:A:0", "A", cfg, 0, spec)
    y = c.y("val")
    rows = []

    def add(fix, variant, col, m, setting=None):
        rows.append({"fix": fix, "variant": variant, "col": col, "setting": setting or {}, **m})

    def rescore(model, **setting):
        old = {k: getattr(model.cfg, k) for k in setting}
        for k, v in setting.items():
            setattr(model.cfg, k, v)
        df = X.score_split(c, model, "val")
        for k, v in old.items():
            setattr(model.cfg, k, v)
        return df

    df = rescore(A)
    base = X.metrics(y, df[X.OBJ_COL].to_numpy())
    add("A", "base", X.OBJ_COL, base)
    for col in X.score_columns(df):                                                    # B: aggregates, k = window = 8
        add("B", "k8", col, X.metrics(y, df[col].to_numpy()), {"topk": 8, "window": 8})
    for k in (4, 16):
        d = rescore(A, topk=k, window=k)
        for col in ("nll_topk", "nll_window"):
            add("B", f"k{k}", col, X.metrics(y, d[col].to_numpy()), {"topk": k, "window": k})
    for o in (2, 3, 4, 5, 6):                                                          # C: likelihood ratio vs n-gram
        d = rescore(A, ngram_order=o)
        for col in [k for k in d.columns if k.startswith("lr_")]:
            add("C", f"order{o}", col, X.metrics(y, d[col].to_numpy()), {"ngram_order": o})
        # the n-gram alone: a plain character language model with no latent (information only, never stacked)
        t = c.T("val")
        bg = torch.from_numpy(c.background(o, False, "val")).to(c.dev)
        for col, v in aggregate(bg, t.lengths, t.host_span, 8, 8, "ngram_").items():
            add("C0", f"order{o}", col, X.metrics(y, v.cpu().numpy()), {"ngram_order": o})
    for fix, name, extra in ABLATE_RETRAINS:                                           # D and G: retrained
        m = shared_benign(c, art, L, f"train:{art.name}:A_{name}:0", f"A_{name}",
                          X.vae_cfg(a["hp"], **a["fixed"], **extra), 0, spec)
        add(fix, name, X.OBJ_COL, X.metrics(y, X.score_split(c, m, "val")[X.OBJ_COL].to_numpy()), extra)
    bc = [r for r in rows if r["fix"] in ("B", "C")]
    best_bc = max(bc, key=lambda r: r["objective"])
    for col, setting in ((X.OBJ_COL, {}), (best_bc["col"], best_bc["setting"])):      # E: fusion with floor-B features
        old = {k: getattr(A.cfg, k) for k in setting}
        for k, v in setting.items():
            setattr(A.cfg, k, v)
        cal, val = X.score_split(c, A, "calib"), X.score_split(c, A, "val")
        for k, v in old.items():
            setattr(A.cfg, k, v)
        add("E", f"fuse:{col}", col, X.metrics(y, X.fusion_scores(c, col, cal, val, "val")), {**setting, "fusion": True})
    L.put("ablate", rows)
    for r in rows:
        print(f"{r['fix']:2s} {r['variant']:14s} {r['col']:20s} recall {r['recall']:.4f}  auroc {r['auroc']:.4f}  obj {r['objective']:.4f}")


def decide_stack(L: X.Ledger) -> dict:
    """Which fixes join the stack: each must beat its comparison by more than GAIN on the validation objective."""
    rows = L.get("ablate")
    base = next(r for r in rows if r["fix"] == "A")["objective"]
    fixed = dict(L.get("base_a")["fixed"])
    eos = next(r for r in rows if r["variant"] == "eos")
    if eos["objective"] - base > X.GAIN:
        fixed["eos"] = True
    g = max((r for r in rows if r["fix"] == "G"), key=lambda r: r["objective"])
    if g["objective"] - base > X.GAIN:
        fixed["domain_alpha"] = g["setting"]["domain_alpha"]
    bc = max((r for r in rows if r["fix"] in ("A", "B", "C")), key=lambda r: r["objective"])
    col = bc["col"] if bc["objective"] - base > X.GAIN else X.OBJ_COL
    if col != X.OBJ_COL:
        fixed.update({k: v for k, v in bc["setting"].items() if k != "fusion"})
    fuse = next(r for r in rows if r["fix"] == "E" and r["col"] == col)
    plain = bc["objective"] if col != X.OBJ_COL else base
    return {"fixed": fixed, "spec": {"col": col, "fusion": bool(fuse["objective"] - plain > X.GAIN)}}


def stage_stack(q: bool, L: X.Ledger, ray: Path, helper: bool = False) -> None:
    if helper:
        X.wait_for(lambda: L.get("ablate"), "the ablation table", every=120)
    if L.get("stack"):
        print("stack: done", L.get("stack"))
        return
    d = decide_stack(L)
    print("stack decision:", d, flush=True)
    space = {**X.base_space(), "_quick": q, "_items": ITEMS_FILE, "_gpu_frac": X.TRIAL_GPU_FRACTION,
             "_fixed": d["fixed"], "_spec": d["spec"]}
    ep = d["fixed"]["epochs"]
    r = shared_search(L, ray, "stack", X.benign_trainable, space, L.get("base_a")["hp"], helper,
                      max_t=ep, grace=min(4, ep), **search_kw(q))
    if r is None:                                    # the helper's search can end before waffle writes the result
        X.wait_for(lambda: L.get("stack"), "the stack result", every=60)
        return
    best, obj, n = r
    L.put("stack", {**d, "hp": X._hp(best), "n_trials": int(n), "best_objective": obj})
    print("stack:", L.get("stack"), flush=True)


def stack_cfg(L: X.Ledger):
    s = L.get("stack")
    return X.vae_cfg(s["hp"], **s["fixed"]), X.ScoreSpec(**s["spec"])


BUDGETS_QUICK = ("100",)


def budgets(q: bool):
    from src.semi import BUDGETS
    return BUDGETS_QUICK if q else tuple(X.budget_key(b) for b in BUDGETS)


def shared_benign(c: X.Ctx, art: Path, L: X.Ledger, unit: str, name: str, cfg, seed: int, spec) -> "X.URLVAE":
    """A benign model that either Spark may train: the claimer trains it, the other waits for the saved file."""
    path = art / name / f"seed{seed}" / "model.pt"
    if not path.exists() and not L.claim(unit):
        X.wait_for(path.exists, f"{name} seed {seed}")
    return X.benign_run(c, art, name, cfg, seed, spec)


SEMI_METHODS = ("S1", "S2", "S3", "S4", "ref")


def stage_semi(q: bool, L: X.Ledger, art: Path, ray: Path, helper: bool = False) -> None:
    """One search per (method, budget). Both Sparks run this stage and split the searches by claims in the ledger."""
    from src.tune import run_search
    c = X.ctx(q)
    cfg, spec = stack_cfg(L)
    shared_benign(c, art, L, "train:stack:0", "stack", cfg, 0, spec)
    ben_dir = str(art / "stack" / "seed0")
    todo = [(M, bk) for bk in budgets(q) for M in SEMI_METHODS]
    for M, bk in todo:
        if L.get_in(["semi", M, bk]) or not L.claim(f"semi:{M}:{bk}"):
            continue
        if M == "S1":
            st, Xf = X.s1_fit(c, X.load_vae(Path(ben_dir), c.dev), bk, 0)
            cv = f"capval@{bk}@0"
            res = {"hp": {}, "best_objective": X.metrics(c.y(cv), st.score(Xf(cv)))["objective"]}
        else:
            torch.cuda.empty_cache()
            space = {**X.semi_spaces()[M], "_quick": q, "_items": ITEMS_FILE, "_gpu_frac": X.TRIAL_GPU_FRACTION,
                     "_budget": bk, "_sample_seed": 0, "_benign_dir": ben_dir}
            mt = 1 if q and X.SEMI_MAX_T[M] > 1 else X.SEMI_MAX_T[M]
            best, df = run_search(f"{M}_{bk}", X.ray_trainable(X.SEMI_TRAINABLES[M]), space, ray, max_t=mt,
                                  grace=min(3, mt),
                                  **({"window": SEMI_WINDOW} | search_kw(q)))
            res = {"hp": X._hp(best), "n_trials": int(len(df)), "best_objective": float(df["objective"].max()),
                   "host": L.host}
        L.put_in(["semi", M, bk], res)
        print(f"semi {M} budget {bk}: {res}", flush=True)
    if not helper:                                   # the helper moves on to the final stage, which waits per unit
        X.wait_for(lambda: all(L.get_in(["semi", M, bk]) for M, bk in todo), "the remaining semi-supervised searches")


def _quiet(*_a, **_k):
    return None


def run_final(c: X.Ctx, res: Path, art: Path, L: X.Ledger, q: bool, seeds=SEEDS, independent_only: bool = False) -> None:
    """Every finalist on every seed: validation and test scores written to `res`, then domain-bootstrap test metrics.
    Both Sparks run this; each unit (model x seed) goes to whichever claims it first.
    independent_only: run just the units that need neither the stack model nor the semi results, then return."""
    from src.analysis import Analysis
    from src.m2 import score_m2
    from src.runner import run_floors, run_supervised, run_url_vae
    from src.semi import generative_ratio
    from src.supervised import SupervisedConfig, score_classifier
    from src.url_vae import VAEConfig, score_vae

    items = c.items
    ids = items["item_id"].to_numpy()
    seeds = seeds[:1] if q else seeds
    tag = str(res.relative_to(ROOT))
    units = []

    def save(name, seed, scores: dict):
        for k, split in (("val", "validation"), ("test", "test")):
            save_scores(res, name, "score", seed, split, ids[c.mask(k)], scores[k])

    def take(unit) -> bool:
        units.append(unit)
        return not L.done(unit) and L.claim(unit)

    if take(f"{tag}:orig"):
        run_floors(items, res, log=_quiet)
        orig = VAEConfig(latent=32, **({"epochs": 2} if q else {}))
        run_url_vae(items, res, art / "orig", orig, seeds, model_name="orig_vae", log=_quiet)
        run_supervised(items, res, art / "orig", SupervisedConfig.matching(orig, **({"epochs": 1} if q else {})),
                       seeds, model_name="orig_ref", log=_quiet)
        L.mark_done(f"{tag}:orig")
    a = L.get("base_a")
    if independent_only:
        for seed in seeds:
            unit = f"{tag}:A:{seed}"
            if not L.done(unit) and L.claim(unit):
                cfg, spec = X.vae_cfg(a["hp"], **a["fixed"]), X.ScoreSpec(X.OBJ_COL)
                model = shared_benign(c, art, L, f"train:{art.name}:A:{seed}", "A", cfg, seed, spec)
                X.save_benign_scores(c, res, "A", seed, model, spec)
                L.mark_done(unit)
        return
    scfg, sspec = stack_cfg(L)
    for seed in seeds:
        for name, cfg, spec in (("A", X.vae_cfg(a["hp"], **a["fixed"]), X.ScoreSpec(X.OBJ_COL)), ("stack", scfg, sspec)):
            unit = f"{tag}:{name}:{seed}"
            if take(unit):
                model = shared_benign(c, art, L, f"train:{art.name}:{name}:{seed}", name, cfg, seed, spec)
                X.save_benign_scores(c, res, name, seed, model, spec)
                L.mark_done(unit)
    # Semi units whose search is still running wait for a second pass, so the other units can start meanwhile.
    todo = [(seed, bk, M) for seed in seeds for bk in budgets(q) for M in SEMI_METHODS]
    for second_pass in (False, True):
        if second_pass:
            X.wait_for(lambda: all(M == "S1" or L.get_in(["semi", M, bk]) for _, bk, M in todo),
                       "the remaining semi-supervised searches")
        for seed, bk, M in todo:
            ben_dir = art / "stack" / f"seed{seed}"
            name, unit = f"{M}_{bk}", f"{tag}:{M}_{bk}:{seed}"
            if M != "S1" and not L.get_in(["semi", M, bk]):
                continue
            if not take(unit):
                continue
            X.wait_for((ben_dir / "model.pt").exists, f"stack seed {seed}")
            ben = X.load_vae(ben_dir, c.dev)
            if M == "S1":
                st, Xf = X.s1_fit(c, ben, bk, seed, seed)
                save(name, seed, {k: st.score(Xf(k)) for k in ("val", "test")})
                L.mark_done(unit)
                continue
            config = {**L.get_in(["semi", M, bk])["hp"], "_quick": q, "_items": c.items_file, "_budget": bk,
                      "_sample_seed": seed, "_seed": seed, "_benign_dir": str(ben_dir)}
            model, last = X.SEMI_TRAINABLES[M](config, report=_quiet)
            out = {}
            for k in ("val", "test"):
                if M == "S2":
                    gr = generative_ratio(X.score_split(c, ben, k), score_vae(model, c.T(k), c.dev))
                    out[k] = gr[last["col"]].to_numpy()
                elif M == "S3":
                    out[k] = X.score_split(c, model, k)[last["col"]].to_numpy()
                elif M == "S4":
                    out[k] = score_m2(model, c.T(k), c.dev)
                else:
                    out[k] = score_classifier(model, c.T(k), c.dev)
            save(name, seed, out)
            L.mark_done(unit)
            print(f"{tag} {name} seed {seed}: capped-val objective {last['objective']:.4f}", flush=True)
            del model
            torch.cuda.empty_cache()
    X.wait_for(lambda: all(L.done(u) for u in units), f"the remaining {tag} runs")
    if not L.claim(f"{tag}:analysis"):
        return
    an = Analysis(res, items, n_boot=200 if q else 1000)
    table = an.metrics_ci()
    table.to_csv(res / "metrics_ci.csv", index=False)
    print(table[["model", "score", "n_seeds", "auroc", "auroc_lo", "auroc_hi", "recall_at_1pct_fpr",
                 "recall_at_1pct_fpr_lo", "recall_at_1pct_fpr_hi"]].round(4).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["base_search", "ablate", "stack", "semi", "final", "resplit", "all", "worker"])
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    q = a.quick
    res, art, ray = X.dirs(q)
    L = X.Ledger(res / "ledger.json")
    helper = a.stage == "worker"                     # second Spark: helps every stage through the shared ledger
    stages = ["base_search", "ablate", "stack", "semi", "final", "resplit"] if a.stage in ("all", "worker") else [a.stage]
    for s in stages:
        print(f"===== {s}", flush=True)
        if s == "resplit" and not (ROOT / "data" / "processed" / RESPLIT_FILE).exists():
            from src.prepare_data import run_resplit
            run_resplit(ROOT)
        if s == "base_search":
            stage_base_search(q, L, ray, helper)
        elif s == "ablate":
            ablate_help(q, L, art) if helper else stage_ablate(q, L, art)
        elif s == "stack":
            stage_stack(q, L, ray, helper)
        elif s == "semi":
            if helper and not (art / "stack" / "seed0" / "model.pt").exists():
                # the stack model is still training on waffle: do the final-table work that doesn't need it
                run_final(X.ctx(q), res / "final", art, L, q, independent_only=True)
            stage_semi(q, L, art, ray, helper)
        elif s == "final":
            run_final(X.ctx(q), res / "final", art, L, q)
        else:
            rres, rart, _ = X.dirs(q, RESPLIT_FILE)
            run_final(X.ctx(q, RESPLIT_FILE), rres / "final", rart, L, q)


if __name__ == "__main__":
    main()
