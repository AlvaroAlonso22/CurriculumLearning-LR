"""Medida de la dificultad de un nivel y generación de mapas con una dificultad dada.

Idea central
------------
Con recompensa dispersa, lo difícil no es *ejecutar* el camino sino *descubrirlo*. Antes de
la primera recompensa, Q-learning con la tabla a cero es exactamente un paseo aleatorio, así
que el número esperado de episodios hasta el primer éxito es ``1 / p_rand``, donde
``p_rand`` es la probabilidad de que la política uniforme llegue a la meta dentro del
horizonte del episodio. Proponemos como dificultad de exploración

    D_exp = log10(1 / p_rand)        ("órdenes de magnitud de episodios al azar")

que se calcula **exactamente** (cadena de Markov, ver ``envs/dynamics.py``) y combina de
forma natural todos los mandos: tamaño, agujeros, distancia, resbalamiento y horizonte.

Se complementa con ``p_opt``, la probabilidad de éxito de la política óptima en ese
horizonte (el techo: con mucho resbalamiento y agujeros, ni el óptimo llega siempre).

Para tener además una "fórmula" legible en función de los mandos, ``fit_difficulty_formula``
ajusta por mínimos cuadrados ``D_exp ≈ w · mandos + b`` sobre muchos mapas generados (ver
``experiments/difficulty_study.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from .envs.dynamics import optimal_success_probability, random_success_probability
from .envs.generator import generate_layout
from .tasks import Task

P_FLOOR = 1e-15  # para que log10 no explote en mapas imposibles al azar


def exploration_difficulty(p_random: float) -> float:
    return float(np.log10(1.0 / max(p_random, P_FLOOR)))


def difficulty_report(task: Task) -> dict[str, Any]:
    """Indicadores de dificultad de una tarea (todos exactos, sin simular)."""
    p_rand = random_success_probability(task.layout, task.slip, task.max_steps, task.starts)
    p_opt = optimal_success_probability(task.layout, task.slip, task.max_steps, task.starts)
    return {
        **task.summary(),
        "side": max(task.layout.nrow, task.layout.ncol),
        "shortest_path": task.layout.shortest_path_length,
        "p_random": p_rand,
        "p_optimal": p_opt,
        "exploration_difficulty": exploration_difficulty(p_rand),
        "expected_random_episodes": 1.0 / max(p_rand, P_FLOOR),
    }


def difficulty_table(tasks: dict[str, Task] | Sequence[Task]) -> pd.DataFrame:
    items = tasks.values() if isinstance(tasks, dict) else tasks
    return pd.DataFrame([difficulty_report(t) for t in items])


# --------------------------------------------------------------------------- fórmula
DEFAULT_FEATURES = ("side", "hole_density", "slip", "start_distance")


@dataclass
class DifficultyFormula:
    features: tuple[str, ...]
    coef: np.ndarray
    intercept: float
    r2: float
    target: str = "exploration_difficulty"

    def predict(self, rows: pd.DataFrame | dict[str, float]) -> np.ndarray:
        df = pd.DataFrame([rows]) if isinstance(rows, dict) else rows
        return df[list(self.features)].to_numpy(float) @ self.coef + self.intercept

    def __str__(self) -> str:
        terms = " ".join(f"{'+' if w >= 0 else '-'} {abs(w):.3f}·{f}" for f, w in zip(self.features, self.coef))
        return f"{self.target} ≈ {self.intercept:.3f} {terms}   (R² = {self.r2:.3f})"


def fit_difficulty_formula(df: pd.DataFrame, features: Sequence[str] = DEFAULT_FEATURES,
                           target: str = "exploration_difficulty") -> DifficultyFormula:
    """Regresión lineal de ``target`` sobre los mandos (mínimos cuadrados)."""
    data = df[[*features, target]].replace([np.inf, -np.inf], np.nan).dropna()
    X = np.column_stack([data[list(features)].to_numpy(float), np.ones(len(data))])
    y = data[target].to_numpy(float)
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ w
    r2 = 1.0 - resid.var() / y.var() if y.var() > 0 else 1.0
    return DifficultyFormula(tuple(features), w[:-1], float(w[-1]), float(r2), target)


# --------------------------------------------------------------------------- generación
def sample_task(rng: np.random.Generator, *, sizes: Sequence[int] = (4, 6, 8, 10, 12),
                hole_density: tuple[float, float] = (0.0, 0.3), slip: tuple[float, float] = (0.0, 0.4),
                max_steps_factor: float = 4.0, name: str = "sample") -> Task:
    """Tarea aleatoria con los mandos muestreados uniformemente en los rangos dados.
    ``max_steps = max_steps_factor · lado²`` salvo que se fije otra cosa después."""
    side = int(rng.choice(sizes))
    layout = generate_layout(side, float(rng.uniform(*hole_density)), rng=rng)
    return Task(name, layout, slip=round(float(rng.uniform(*slip)), 3),
                max_steps=int(max_steps_factor * side * side))


def generate_task_with_difficulty(target: float, tol: float = 0.25, *, rng: np.random.Generator | int | None = None,
                                  max_tries: int = 2000, min_p_optimal: float = 0.5,
                                  name: Optional[str] = None, **sample_kwargs) -> tuple[Task, dict[str, Any]]:
    """Muestreo por rechazo: genera tareas hasta que ``|D_exp - target| <= tol`` y el óptimo
    tenga al menos ``min_p_optimal`` de éxito (para que el nivel sea resoluble)."""
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    for _ in range(max_tries):
        task = sample_task(rng, name=name or f"D{target:g}", **sample_kwargs)
        rep = difficulty_report(task)
        if abs(rep["exploration_difficulty"] - target) <= tol and rep["p_optimal"] >= min_p_optimal:
            return task, rep
    raise RuntimeError(f"no se ha encontrado una tarea con dificultad {target} ± {tol}")
