"""Validation-only Ray Tune searches with experiment-level plateau stopping."""
from __future__ import annotations

import json
import math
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

    def _complete(self, trial_id):
        if trial_id in self._completed or trial_id not in self._trial_best:
            return
        self._completed.add(trial_id)
        previous = self._best_history[-1] if self._best_history else -math.inf
        self._best_history.append(max(previous, self._trial_best[trial_id]))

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
        if self._best_history:
            print(f"PlateauStopper: history rebuilt from {len(self._best_history)} finished trials, "
                  f"best {sign * self._best_history[-1]:.4f}", flush=True)

    def on_trial_complete(self, iteration, trials, trial, **info):
        # ASHA marks pruned trials done after the stopper sees their final report.
        self._complete(trial.trial_id)

    def stop_all(self):
        return (len(self._best_history) >= self.window
                and self._best_history[-1] - self._best_history[-self.window] < self.delta)


def run_search(name: str, trainable: Callable[[dict], None], space: dict, storage: Path | str,
               metric: str = "objective", mode: str = "max", concurrency: int = 4, gpu_per_trial: float = 0.25,
               max_t: int = 60, grace: int = 4, window: int = 40, delta: float = 0.005,
               points_to_evaluate: list[dict] | None = None, max_trials: int = 10_000) -> tuple[dict, pd.DataFrame]:
    """Run or restore a search; choose the best successful trial's best reported iteration."""
    storage = Path(storage).resolve()
    path = storage / name
    if not ray.is_initialized():
        ray.init(num_gpus=1, runtime_env={"env_vars": {"PYTHONPATH": str(Path(__file__).resolve().parents[1])}})
    trainable = tune.with_resources(trainable, {"gpu": gpu_per_trial, "cpu": 2})
    if tune.Tuner.can_restore(str(path)):
        tuner = tune.Tuner.restore(str(path), trainable=trainable, resume_errored=True)
    else:
        stopper = PlateauStopper(metric, mode, window, delta)
        search = OptunaSearch(metric=metric, mode=mode, seed=0, points_to_evaluate=points_to_evaluate)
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
    results = tuner.fit()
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
