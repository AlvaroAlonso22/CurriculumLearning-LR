"""Experimentos a partir de un YAML: estrategias × semillas, en paralelo, con resultados en CSV.

Estructura del YAML (ver ``configs/``)::

    name: reverse_curriculum
    seeds: 10                 # número de semillas (0..9) o lista explícita
    budget_steps: 200000      # mismo presupuesto para todas las estrategias
    eval_every: 2000
    threshold: 0.8            # umbral para time-to-threshold...
    threshold_relative: true  # ...como fracción del éxito óptimo del objetivo
    eval_tasks: all           # all | target | [lista]
    task_defaults: {slip: 0.0, max_steps: 100}
    tasks: [...]              # ver tasks.py
    target: dificil
    encoder: {type: position}
    agent: {type: q_learning, alpha: 0.1, gamma: 0.99, epsilon: {...}}
    strategies:
      - {name: Directo, type: direct}
      - {name: Estático, type: static, order: [facil, medio, dificil], episodes_per_task: 300}
      - {name: Sin transferencia, type: static, ..., agent: {reset_q_on_switch: true}}

Las semillas son comunes a todas las estrategias (números aleatorios comunes): la semilla
``k`` inicializa igual el agente y los entornos en todas, así las comparaciones son pareadas.

Salida en ``results/<name>/``: ``config.yaml``, ``tasks.csv`` (dificultad de cada nivel),
``evals.csv``, ``episodes.csv.gz``, ``metrics.csv`` (por ejecución) y ``summary.csv``.
"""

from __future__ import annotations

import copy
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

from .agents import make_agent
from .curricula import make_curriculum
from .difficulty import difficulty_table
from .envs.encoders import make_encoder
from .metrics import metrics_table, summarize
from .tasks import Task, build_tasks
from .training import train

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("name", Path(path).stem)
    return cfg


def seeds_of(cfg: dict[str, Any]) -> list[int]:
    s = cfg.get("seeds", 5)
    return list(range(s)) if isinstance(s, int) else [int(x) for x in s]


def tasks_of(cfg: dict[str, Any]) -> dict[str, Task]:
    return build_tasks(cfg["tasks"], cfg.get("task_defaults"))


def strategy_names(cfg: dict[str, Any]) -> list[str]:
    names = [s.get("name", s["type"]) for s in cfg["strategies"]]
    if len(set(names)) != len(names):
        raise ValueError(f"nombres de estrategia repetidos: {names}")
    return names


def threshold_of(cfg: dict[str, Any], task_df: pd.DataFrame) -> float:
    """Umbral absoluto de éxito para *time-to-threshold*. Con ``threshold_relative: true``
    (por defecto) ``threshold`` es una fracción del éxito **óptimo** del objetivo: con
    resbalamiento ni la política óptima llega siempre, y un 0.8 absoluto podría ser
    inalcanzable."""
    thr = float(cfg.get("threshold", 0.8))
    if cfg.get("threshold_relative", True):
        p_opt = float(task_df.loc[task_df["task"] == cfg["target"], "p_optimal"].iloc[0])
        thr *= p_opt
    return thr


def run_single(cfg: dict[str, Any], strategy_index: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Una ejecución (estrategia, semilla). Función de módulo para poder usarla en paralelo."""
    tasks = tasks_of(cfg)
    strat = cfg["strategies"][strategy_index]
    name = strat.get("name", strat["type"])
    agent_spec = {**cfg["agent"], **strat.get("agent", {})}
    agent_ss, env_ss, cur_ss = np.random.SeedSequence(seed).spawn(3)
    agent = make_agent(agent_spec, seed=agent_ss)
    curriculum = make_curriculum(strat, list(tasks), cfg["target"], np.random.default_rng(cur_ss))
    encoder = make_encoder(cfg.get("encoder"))
    t0 = time.perf_counter()
    res = train(agent, curriculum, tasks, cfg["target"], encoder, int(cfg["budget_steps"]),
                int(cfg["eval_every"]), seed=env_ss, eval_tasks=cfg.get("eval_tasks", "all"),
                log_episodes=cfg.get("log_episodes", True))
    meta = {**res.meta, "strategy": name, "seed": seed, "seconds": time.perf_counter() - t0}
    for df in (res.evals, res.episodes):
        df.insert(0, "seed", seed)
        df.insert(0, "strategy", name)
    return res.evals, res.episodes, meta


@dataclass
class ExperimentResult:
    config: dict
    tasks: pd.DataFrame
    evals: pd.DataFrame
    episodes: pd.DataFrame
    metrics: pd.DataFrame
    summary: pd.DataFrame
    out_dir: Optional[Path]


def run_experiment(cfg: dict[str, Any], out_dir: str | Path | None = "auto", n_jobs: int = 1,
                   verbose: bool = True) -> ExperimentResult:
    """Ejecuta todas las estrategias × semillas. ``out_dir="auto"`` → ``results/<name>``;
    ``None`` → no guarda nada."""
    cfg = copy.deepcopy(cfg)
    names = strategy_names(cfg)
    seeds = seeds_of(cfg)
    tasks = tasks_of(cfg)
    if cfg["target"] not in tasks:
        raise ValueError(f"target '{cfg['target']}' no está entre las tareas {list(tasks)}")
    task_df = difficulty_table(tasks)

    jobs = [(i, s) for i in range(len(names)) for s in seeds]
    if verbose:
        print(f"[{cfg['name']}] {len(names)} estrategias × {len(seeds)} semillas = {len(jobs)} ejecuciones, "
              f"{cfg['budget_steps']:,} pasos cada una, n_jobs={n_jobs}")
    results: dict[tuple[int, int], tuple] = {}
    t0 = time.perf_counter()
    if n_jobs == 1:
        for i, s in jobs:
            results[(i, s)] = run_single(cfg, i, s)
            if verbose:
                _progress(len(results), len(jobs), results[(i, s)][2], t0)
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            futures = {pool.submit(run_single, cfg, i, s): (i, s) for i, s in jobs}
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()
                if verbose:
                    _progress(len(results), len(jobs), results[futures[fut]][2], t0)

    ordered = [results[j] for j in jobs]
    evals = pd.concat([r[0] for r in ordered], ignore_index=True)
    episodes = pd.concat([r[1] for r in ordered], ignore_index=True)
    metrics = metrics_table(evals, cfg["target"], threshold_of(cfg, task_df))
    metrics = metrics.merge(pd.DataFrame([r[2] for r in ordered])[["strategy", "seed", "episodes", "seconds"]],
                            on=["strategy", "seed"])
    summary = summarize(metrics.drop(columns=["seconds"]))

    path = None
    if out_dir is not None:
        path = RESULTS_DIR / cfg["name"] if out_dir == "auto" else Path(out_dir)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        task_df.to_csv(path / "tasks.csv", index=False)
        evals.to_csv(path / "evals.csv", index=False)
        episodes.to_csv(path / "episodes.csv.gz", index=False)
        metrics.to_csv(path / "metrics.csv", index=False)
        summary.to_csv(path / "summary.csv", index=False)
        if verbose:
            print(f"Resultados en {path}")
    return ExperimentResult(cfg, task_df, evals, episodes, metrics, summary, path)


def load_results(path: str | Path) -> ExperimentResult:
    path = Path(path)
    if not path.exists() and (RESULTS_DIR / str(path)).exists():
        path = RESULTS_DIR / str(path)
    cfg = load_config(path / "config.yaml")
    read = lambda name: pd.read_csv(path / name) if (path / name).exists() else pd.DataFrame()
    return ExperimentResult(cfg, read("tasks.csv"), read("evals.csv"), read("episodes.csv.gz"),
                            read("metrics.csv"), read("summary.csv"), path)


def _progress(done: int, total: int, meta: dict, t0: float) -> None:
    elapsed = time.perf_counter() - t0
    print(f"  [{done:>3}/{total}] {meta['strategy']:<22} seed={meta['seed']:<3} "
          f"{meta['seconds']:6.1f}s  (total {elapsed:6.1f}s)", flush=True)
