"""Validation-only Ray Tune searches with experiment-level plateau stopping."""
from __future__ import annotations

import fcntl
import json
import math
import os
import socket
from pathlib import Path
from typing import Callable

import pandas as pd
import ray
from ray import tune
from ray.tune import FailureConfig, RunConfig, TuneConfig
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search import ConcurrencyLimiter
from ray.tune.search.optuna import OptunaSearch


class PlateauStopper(tune.Stopper, tune.Callback):
    """Stop after the running best stagnates across a window of completed trials."""

    def __init__(self, metric="objective", mode="max", window=40, delta=0.005):
        if mode not in ("min", "max") or window < 1 or delta < 0:
            raise ValueError("mode must be min/max, window positive, and delta nonnegative")
        self.metric = metric
        self.mode = mode
        self.window = window
        self.delta = delta
        self._trial_best = {}
        self._completed = set()
        self._best_history = []

    def __call__(self, trial_id, result):
        value = result.get(self.metric)
        if value is not None and math.isfinite(value):
            value = value if self.mode == "max" else -value
            self._trial_best[trial_id] = max(self._trial_best.get(trial_id, -math.inf), value)
        if result.get("done"):
            self._complete(trial_id)
        return False

    # When PLATEAU_SHARED_LOG names a file (set by run_search), finished trials of every host searching the same
    # space are appended to it and the window counts them all, so two Sparks share one stopping rule.
    def _complete(self, trial_id):
        if trial_id in self._completed or trial_id not in self._trial_best:
            return
        self._completed.add(trial_id)
        log = os.environ.get("PLATEAU_SHARED_LOG")
        if log:
            with open(log, "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(json.dumps({"id": f"{socket.gethostname()}:{trial_id}", "best": self._trial_best[trial_id]}) + "\n")
                fcntl.flock(f, fcntl.LOCK_UN)
            return
        previous = self._best_history[-1] if self._best_history else -math.inf
        self._best_history.append(max(previous, self._trial_best[trial_id]))

    def history(self) -> list[float]:
        log = os.environ.get("PLATEAU_SHARED_LOG")
        if not log:
            return self._best_history
        if not os.path.exists(log):
            return []
        seen, out, best = set(), [], -math.inf
        with open(log) as f:
            for line in f:
                r = json.loads(line)
                if r["id"] not in seen:
                    seen.add(r["id"])
                    best = max(best, r["best"])
                    out.append(best)
        return out

    def on_step_begin(self, iteration, trials, **info):
        # A restored experiment unpickles this object as it was when the search started (empty history), so the
        # plateau window would restart from zero. Rebuild it once from the trials that already finished.
        if getattr(self, "_seeded", False):
            return
        self._seeded = True
        sign = 1 if self.mode == "max" else -1
        done = [t for t in trials if t.status == "TERMINATED" and t.trial_id not in self._completed]
        for t in sorted(done, key=lambda t: (t.last_result or {}).get("timestamp", 0)):
            best = (t.metric_analysis or {}).get(self.metric, {}).get(self.mode)
            if best is None or not math.isfinite(best):
                continue
            self._trial_best[t.trial_id] = max(self._trial_best.get(t.trial_id, -math.inf), sign * best)
            self._complete(t.trial_id)
        h = self.history()
        if h:
            print(f"PlateauStopper: {len(h)} finished trials in the window history, best {sign * h[-1]:.4f}", flush=True)

    def on_trial_result(self, iteration, trials, trial, result, **info):
        # After a restore the callback and the stopper are separate copies; this copy needs the results as well.
        self(trial.trial_id, result)

    def on_trial_complete(self, iteration, trials, trial, **info):
        # ASHA marks pruned trials done after the stopper sees their final report.
        self._complete(trial.trial_id)

    def stop_all(self):
        # A restored search unpickles its original window; run_search's current one wins (PLATEAU_WINDOW).
        window = int(os.environ.get("PLATEAU_WINDOW", self.window))
        h = self.history()
        return len(h) >= window and h[-1] - h[-window] < self.delta


def run_search(name: str, trainable: Callable[[dict], None], space: dict, storage: Path | str,
               metric: str = "objective", mode: str = "max", concurrency: int = 4, gpu_per_trial: float = 0.25,
               max_t: int = 60, grace: int = 4, window: int = 40, delta: float = 0.005,
               points_to_evaluate: list[dict] | None = None, max_trials: int = 10_000,
               evaluated_rewards: list[float] | None = None, seed: int = 0,
               shared_log: Path | str | None = None) -> tuple[dict, pd.DataFrame]:
    """Run or restore a search; choose the best successful trial's best reported iteration."""
    storage = Path(storage).resolve()
    storage.mkdir(parents=True, exist_ok=True)      # both Sparks share it over NFS; Ray's own create races there
    path = storage / name
    # Ray restores the stopper from its checkpoint but the callback from run_config, so after a restart they are
    # two objects; a file-backed history keeps them (and both Sparks) on one stopping rule.
    shared_log = shared_log or storage / f"{name}.plateau.jsonl"
    if not ray.is_initialized():
        ray.init(num_gpus=1, runtime_env={"env_vars": {"PYTHONPATH": str(Path(__file__).resolve().parents[1])}})
    trainable = tune.with_resources(trainable, {"gpu": gpu_per_trial, "cpu": 2})
    if tune.Tuner.can_restore(str(path)):
        tuner = tune.Tuner.restore(str(path), trainable=trainable, resume_errored=True)
    else:
        stopper = PlateauStopper(metric, mode, window, delta)
        search = OptunaSearch(metric=metric, mode=mode, seed=seed, points_to_evaluate=points_to_evaluate,
                              evaluated_rewards=evaluated_rewards)
        tuner = tune.Tuner(
            trainable,
            param_space=space,
            tune_config=TuneConfig(
                search_alg=ConcurrencyLimiter(search, max_concurrent=concurrency),
                scheduler=ASHAScheduler(metric=metric, mode=mode, time_attr="training_iteration",
                                        max_t=max_t, grace_period=grace),
                num_samples=max_trials,
            ),
            run_config=RunConfig(name=name, storage_path=str(storage), stop=stopper, callbacks=[stopper],
                                 failure_config=FailureConfig(max_failures=1)),
        )
    if shared_log:
        os.environ["PLATEAU_SHARED_LOG"] = str(shared_log)
    os.environ["PLATEAU_WINDOW"] = str(window)
    try:
        results = tuner.fit()
    finally:
        os.environ.pop("PLATEAU_SHARED_LOG", None)
        os.environ.pop("PLATEAU_WINDOW", None)
    frame = results.get_dataframe(filter_metric=metric, filter_mode=mode)
    reported = set(frame.get("trial_id", []))
    missing = [{"trial_id": result.metrics.get("trial_id"), "logdir": result.path, metric: math.nan,
                **pd.json_normalize({"config": result.config}, sep="/").iloc[0].to_dict()}
               for result in results if result.metrics.get("trial_id") not in reported]
    if missing:
        frame = pd.concat([frame, pd.DataFrame(missing)], ignore_index=True)
    successful = {result.metrics["trial_id"]: result.config for result in results
                  if result.error is None and "trial_id" in result.metrics}
    if frame.empty or metric not in frame:
        raise RuntimeError(f"Search {name!r} produced no finite successful {metric!r} result")
    candidates = frame[frame["trial_id"].isin(successful) & frame[metric].map(math.isfinite)]
    if candidates.empty:
        raise RuntimeError(f"Search {name!r} produced no finite successful {metric!r} result")
    index = candidates[metric].idxmax() if mode == "max" else candidates[metric].idxmin()
    best_row = candidates.loc[index]
    best = dict(successful[best_row["trial_id"]])
    (path / "best.json").write_text(json.dumps({"config": best, metric: float(best_row[metric])}, indent=2))
    return best, frame
