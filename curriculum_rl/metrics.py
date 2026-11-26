"""Métricas de transferencia (Taylor y Stone, 2009; Narvekar et al., 2020) sobre el nivel
objetivo, en sus dos versiones:

* **fuerte** (``_strong``): eje x = pasos totales, incluidos los de niveles intermedios.
* **débil** (``_weak``): eje x = pasos en el nivel objetivo (lo demás es coste hundido).

=========================  ===========================================================
``jumpstart``              Éxito voraz al empezar a entrenar en el objetivo.
``time_to_threshold_*``    Primer x con éxito ≥ umbral (NaN si no se alcanza: censurado).
``asymptotic``             Éxito medio en el último ``final_frac`` del entrenamiento.
``auc_*``                  Área bajo la curva de éxito normalizada a [0, 1] (*total reward*).
``final``                  Éxito en la última evaluación.
=========================  ===========================================================
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def _col(target: str) -> str:
    return f"success_{target}"


def strong_curve(evals: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
    """(pasos totales, éxito) usando solo las evaluaciones periódicas."""
    df = evals[evals["trigger"] == "periodic"].sort_values("total_steps")
    return df["total_steps"].to_numpy(float), df[_col(target)].to_numpy(float)


def weak_curve(evals: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
    """(pasos en el objetivo, éxito) desde que se entra por primera vez en el objetivo."""
    df = evals.reset_index(drop=True)  # las filas están en orden cronológico
    entered = np.flatnonzero((df["task"] == target).to_numpy())
    if len(entered) == 0:
        return np.array([]), np.array([])
    df = df.iloc[entered[0]:]
    return df["target_steps"].to_numpy(float), df[_col(target)].to_numpy(float)


def time_to_threshold(x: np.ndarray, y: np.ndarray, threshold: float) -> float:
    hit = np.flatnonzero(y >= threshold)
    return float(x[hit[0]]) if len(hit) else float("nan")


def area_under_curve(x: np.ndarray, y: np.ndarray, x_max: float | None = None) -> float:
    """Área (trapecios) normalizada por la longitud del eje: 1 = éxito perfecto desde el inicio."""
    if len(x) < 2:
        return float("nan")
    x_max = float(x[-1]) if x_max is None else float(x_max)
    span = x_max - float(x[0])
    return float(np.trapezoid(y, x) / span) if span > 0 else float("nan")


def jumpstart(evals: pd.DataFrame, target: str) -> float:
    rows = evals[evals["task"] == target].sort_values("total_steps")
    return float(rows[_col(target)].iloc[0]) if len(rows) else float("nan")


def run_metrics(evals: pd.DataFrame, target: str, threshold: float = 0.8,
                final_frac: float = 0.1) -> dict[str, float]:
    xs, ys = strong_curve(evals, target)
    xw, yw = weak_curve(evals, target)
    n_last = max(1, int(round(final_frac * len(ys))))
    return {
        "jumpstart": jumpstart(evals, target),
        "time_to_threshold_strong": time_to_threshold(xs, ys, threshold),
        "time_to_threshold_weak": time_to_threshold(xw, yw, threshold),
        "asymptotic": float(np.mean(ys[-n_last:])),
        "auc_strong": area_under_curve(xs, ys),
        "auc_weak": area_under_curve(xw, yw),
        "final": float(ys[-1]),
        "target_steps": float(evals["target_steps"].max()),
    }


def metrics_table(evals: pd.DataFrame, target: str, threshold: float = 0.8,
                  by: Sequence[str] = ("strategy", "seed"), final_frac: float = 0.1) -> pd.DataFrame:
    """Métricas de cada ejecución (una fila por estrategia y semilla)."""
    rows = []
    for key, df in evals.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **run_metrics(df, target, threshold, final_frac)})
    return pd.DataFrame(rows)


def mean_ci(values: Iterable[float], confidence: float = 0.95) -> tuple[float, float, int]:
    """Media e semiancho del IC (t de Student), ignorando NaN."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(v[0]), float("nan"), 1
    half = stats.t.ppf((1 + confidence) / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(v.mean()), float(half), n


def summarize(metrics: pd.DataFrame, by: str = "strategy", confidence: float = 0.95) -> pd.DataFrame:
    """Media ± IC por estrategia. Para ``time_to_threshold`` el IC es solo sobre las semillas
    que alcanzan el umbral; ``reached_*`` indica qué fracción lo alcanzó (censura)."""
    rows = []
    value_cols = [c for c in metrics.columns if c not in (by, "seed")]
    for key, df in metrics.groupby(by, sort=False):
        row = {by: key, "n_runs": len(df)}
        for c in value_cols:
            m, h, _ = mean_ci(df[c], confidence)
            row[c], row[f"{c}_ci"] = m, h
        for c in ("time_to_threshold_strong", "time_to_threshold_weak"):
            if c in df:
                row[f"reached_{c.removeprefix('time_to_threshold_')}"] = float(np.isfinite(df[c]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def curve_on_grid(x: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Valor de una curva escalonada en los puntos de ``grid`` (último valor con x ≤ g).
    NaN antes del primer punto. Sirve para promediar curvas débiles, cuyo eje no está
    alineado entre ejecuciones."""
    if len(x) == 0:
        return np.full(len(grid), np.nan)
    idx = np.searchsorted(x, grid, side="right") - 1
    out = np.where(idx >= 0, y[np.clip(idx, 0, len(y) - 1)], np.nan)
    return np.where(grid <= x[-1], out, np.nan)


def aggregate_curves(evals: pd.DataFrame, target: str, kind: str = "strong", n_points: int = 200,
                     by: str = "strategy", confidence: float = 0.95) -> pd.DataFrame:
    """Curva media ± IC por estrategia, en formato largo (``strategy, x, mean, ci, n``)."""
    out = []
    for strat, df in evals.groupby(by, sort=False):
        runs = [g for _, g in df.groupby("seed")]
        curves = [strong_curve(g, target) if kind == "strong" else weak_curve(g, target) for g in runs]
        x_max = max((c[0][-1] for c in curves if len(c[0])), default=0.0)
        if kind == "strong":
            grid = np.unique(np.concatenate([c[0] for c in curves]))
        else:
            grid = np.linspace(0, x_max, n_points)
        Y = np.vstack([curve_on_grid(*c, grid) for c in curves])
        for j, g in enumerate(grid):
            m, h, n = mean_ci(Y[:, j], confidence)
            out.append({by: strat, "x": g, "mean": m, "ci": h, "n": n})
    return pd.DataFrame(out)
