"""Gráficas para la memoria: mapas de los niveles, curvas de aprendizaje y métricas.

Colores: paleta categórica fija (validada para daltonismo) asignada **por estrategia** en el
orden de la configuración, así cada estrategia tiene el mismo color en todas las figuras.
"""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from .envs.layout import ACTION_DELTAS
from .metrics import aggregate_curves
from .tasks import Task

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# Colores de casilla: hielo, agujero, pared, meta.
CELL_COLORS = ListedColormap(["#eaf2fb", "#1f3b5c", "#8c8b86", "#1baf7a"])
CELL_CODE = {"F": 0, "S": 0, "H": 1, "W": 2, "G": 3}


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    })


def colors_for(names: Sequence[str]) -> dict[str, str]:
    if len(names) > len(PALETTE):
        raise ValueError(f"máximo {len(PALETTE)} estrategias por figura; agrupa o usa varias figuras")
    return {n: PALETTE[i] for i, n in enumerate(names)}


# --------------------------------------------------------------------------- mapas
def plot_layout(task: Task, ax: Optional[plt.Axes] = None, policy: Optional[np.ndarray] = None,
                values: Optional[np.ndarray] = None, show_starts: bool = True, title: Optional[str] = None) -> plt.Axes:
    """Mapa del nivel. ``values`` (S,) colorea el hielo por valor; ``policy`` (S, A) dibuja
    la acción más probable con una flecha."""
    ax = ax or plt.gca()
    L = task.layout
    codes = np.vectorize(CELL_CODE.get)(L.grid)
    ax.imshow(codes, cmap=CELL_COLORS, vmin=0, vmax=3)
    if values is not None:
        v = np.ma.masked_where(codes != 0, values.reshape(L.shape))
        ax.imshow(v, cmap="Blues", alpha=0.85, vmin=0, vmax=max(1e-9, float(np.nanmax(values))))
    starts = task.starts
    if show_starts:
        for r, c in starts:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="#eb6834", lw=1.4))
    ax.text(L.start[1], L.start[0], "S", ha="center", va="center", fontsize=8, color=TEXT, weight="bold")
    for r, c in L.goals:
        ax.text(c, r, "G", ha="center", va="center", fontsize=8, color="white", weight="bold")
    if policy is not None:
        for s in range(L.n_cells):
            r, c = L.cell(s)
            if L.at((r, c)) in "FS":
                dr, dc = ACTION_DELTAS[int(np.argmax(policy[s]))]
                ax.arrow(c - 0.22 * dc, r - 0.22 * dr, 0.3 * dc, 0.3 * dr, head_width=0.18,
                         head_length=0.14, fc=TEXT, ec=TEXT, lw=0.6, length_includes_head=True)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_color(MUTED)
    ax.set_title(title or f"{task.name}  ({L.nrow}×{L.ncol}, slip={task.slip:g})")
    return ax


def plot_tasks(tasks: dict[str, Task], ncols: int = 4, size: float = 2.4) -> plt.Figure:
    n = len(tasks)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    for ax, task in zip(axes.ravel(), tasks.values()):
        plot_layout(task, ax)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- curvas
def plot_learning_curves(evals: pd.DataFrame, target: str, kind: str = "strong",
                         strategies: Optional[Sequence[str]] = None, ax: Optional[plt.Axes] = None,
                         threshold: Optional[float] = None, colors: Optional[dict[str, str]] = None) -> plt.Axes:
    """Éxito voraz en el objetivo (media ± IC 95 %) frente a pasos totales (``strong``) o
    pasos en el objetivo (``weak``)."""
    ax = ax or plt.gca()
    strategies = list(strategies or evals["strategy"].unique())
    colors = colors or colors_for(strategies)
    curves = aggregate_curves(evals[evals["strategy"].isin(strategies)], target, kind)
    for s in strategies:
        c = curves[curves["strategy"] == s]
        ci = c["ci"].fillna(0)
        ax.plot(c["x"], c["mean"], color=colors[s], label=s)
        ax.fill_between(c["x"], c["mean"] - ci, c["mean"] + ci, color=colors[s], alpha=0.15, lw=0)
    if threshold is not None:
        ax.axhline(threshold, color=MUTED, lw=0.8, ls="--")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("pasos totales de interacción" if kind == "strong" else "pasos en el nivel objetivo")
    ax.set_ylabel(f"P(éxito) en «{target}»")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    return ax


def plot_metric(summary: pd.DataFrame, metric: str, ax: Optional[plt.Axes] = None,
                colors: Optional[dict[str, str]] = None, label: Optional[str] = None) -> plt.Axes:
    """Barras horizontales de una métrica (media ± IC) por estrategia."""
    ax = ax or plt.gca()
    names = list(summary["strategy"])
    colors = colors or colors_for(names)
    y = np.arange(len(names))
    ax.barh(y, summary[metric], xerr=summary.get(f"{metric}_ci"), color=[colors[n] for n in names],
            height=0.6, error_kw={"ecolor": MUTED, "lw": 0.8, "capsize": 2})
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(label or metric)
    return ax


def plot_task_schedule(episodes: pd.DataFrame, task_order: Sequence[str], strategy: str,
                       seed: Optional[int] = None, ax: Optional[plt.Axes] = None,
                       n_bins: int = 50) -> plt.Axes:
    """Fracción de pasos dedicada a cada nivel a lo largo del entrenamiento (media sobre
    semillas, o una sola semilla). Útil para ver qué hacen Teacher-Student o el adaptativo."""
    ax = ax or plt.gca()
    df = episodes[episodes["strategy"] == strategy]
    if seed is not None:
        df = df[df["seed"] == seed]
    edges = np.linspace(0, df["total_steps"].max(), n_bins + 1)
    df = df.assign(bin=np.clip(np.digitize(df["total_steps"], edges) - 1, 0, n_bins - 1))
    frac = df.pivot_table(index="bin", columns="task", values="steps", aggfunc="sum").reindex(
        index=range(n_bins), columns=list(task_order)).fillna(0)
    frac = frac.div(frac.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    centers = (edges[:-1] + edges[1:]) / 2
    ax.stackplot(centers, frac.T.to_numpy(), labels=list(task_order),
                 colors=PALETTE[: len(task_order)], edgecolor="white", linewidth=0.5)
    ax.set_ylim(0, 1)
    ax.set_xlim(0, edges[-1])
    ax.set_xlabel("pasos totales de interacción")
    ax.set_ylabel("fracción de pasos")
    ax.set_title(strategy)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    return ax
