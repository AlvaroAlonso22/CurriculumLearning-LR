"""Modelo de transición del lago y cálculos exactos sobre él.

Como el entorno es un MDP tabular conocido, no hace falta simular para evaluar una
política: la probabilidad de llegar a la meta en ``H`` pasos se obtiene propagando la
distribución de estados ``H`` veces por la cadena de Markov que induce la política.
Esto da evaluaciones **exactas y sin ruido**, y es la base de la fórmula de dificultad.

Resbalar (``slip``): con probabilidad ``1 - slip`` el agente va hacia donde quería y con
``slip`` se desvía a una de las dos direcciones perpendiculares (mitad y mitad). El
``is_slippery=True`` de Gymnasium equivale a ``slip = 2/3``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np
from scipy import sparse

from .layout import GOAL, HOLE, N_ACTIONS, Cell, Layout


def action_outcomes(action: int, slip: float) -> list[tuple[int, float]]:
    """Distribución ``[(dirección_real, prob)]`` al elegir ``action``."""
    if not 0.0 <= slip <= 1.0:
        raise ValueError("slip debe estar en [0, 1]")
    if slip == 0.0:
        return [(action, 1.0)]
    out = [((action + 1) % 4, slip / 2), ((action - 1) % 4, slip / 2)]
    if slip < 1.0:
        out.insert(0, (action, 1.0 - slip))
    return out


@dataclass(frozen=True)
class TransitionModel:
    """``P[a]`` es una matriz dispersa ``(S, S)`` con ``P[a][s, s'] = p(s' | s, a)``.
    Los estados terminales (agujeros y metas) son absorbentes."""

    layout: Layout
    slip: float
    P: tuple[sparse.csr_matrix, ...]
    terminal: np.ndarray  # (S,) bool
    goal: np.ndarray      # (S,) bool
    hole: np.ndarray      # (S,) bool

    @property
    def n_states(self) -> int:
        return self.layout.n_cells

    def dense(self) -> np.ndarray:
        """Tensor denso ``(S, A, S)`` (solo para mapas pequeños / depuración)."""
        return np.stack([p.toarray() for p in self.P], axis=1)

    def policy_matrix(self, policy: np.ndarray) -> sparse.csr_matrix:
        """Matriz de la cadena ``P_pi[s, s'] = sum_a pi(a|s) p(s'|s,a)``."""
        out = sparse.csr_matrix((self.n_states, self.n_states))
        for a in range(N_ACTIONS):
            out = out + sparse.diags(policy[:, a]) @ self.P[a]
        return out.tocsr()


@lru_cache(maxsize=512)
def transition_model(layout: Layout, slip: float) -> TransitionModel:
    S = layout.n_cells
    terminal = np.zeros(S, dtype=bool)
    goal = np.zeros(S, dtype=bool)
    hole = np.zeros(S, dtype=bool)
    rows, cols, vals = [[] for _ in range(N_ACTIONS)], [[] for _ in range(N_ACTIONS)], [[] for _ in range(N_ACTIONS)]
    for s in range(S):
        cell = layout.cell(s)
        kind = layout.at(cell)
        goal[s] = kind == GOAL
        hole[s] = kind == HOLE
        terminal[s] = goal[s] or hole[s]
        for a in range(N_ACTIONS):
            if terminal[s]:
                rows[a].append(s); cols[a].append(s); vals[a].append(1.0)
                continue
            for d, p in action_outcomes(a, slip):
                rows[a].append(s); cols[a].append(layout.index(layout.move(cell, d))); vals[a].append(p)
    P = tuple(sparse.csr_matrix((vals[a], (rows[a], cols[a])), shape=(S, S)) for a in range(N_ACTIONS))
    return TransitionModel(layout, slip, P, terminal, goal, hole)


def start_distribution(layout: Layout, start_cells: Optional[Sequence[Cell]] = None) -> np.ndarray:
    """Distribución inicial: uniforme sobre ``start_cells`` (por defecto, la ``S``)."""
    cells = list(start_cells) if start_cells else [layout.start]
    d0 = np.zeros(layout.n_cells)
    for c in cells:
        d0[layout.index(c)] += 1.0 / len(cells)
    return d0


def uniform_policy(n_states: int) -> np.ndarray:
    return np.full((n_states, N_ACTIONS), 1.0 / N_ACTIONS)


def policy_success_probability(layout: Layout, slip: float, policy: np.ndarray, horizon: int,
                               start_cells: Optional[Sequence[Cell]] = None) -> float:
    """Probabilidad exacta de llegar a una meta en como mucho ``horizon`` pasos siguiendo
    ``policy`` (matriz ``(S, A)`` de probabilidades)."""
    model = transition_model(layout, slip)
    P_pi_T = model.policy_matrix(policy).T.tocsr()
    d = start_distribution(layout, start_cells)
    for _ in range(int(horizon)):
        d = P_pi_T @ d
    return float(d[model.goal].sum())


def random_success_probability(layout: Layout, slip: float, horizon: int,
                               start_cells: Optional[Sequence[Cell]] = None) -> float:
    """Probabilidad de que la política aleatoria uniforme llegue a la meta en un episodio.

    Es exactamente la probabilidad de éxito de un episodio de Q-learning con la tabla a
    cero y desempates aleatorios **antes de ver la primera recompensa** (con recompensa 0
    en todo lo demás, la tabla no cambia y el agente es un paseo aleatorio). Por tanto
    ``1 / p`` es el número esperado de episodios hasta el primer éxito.
    """
    return policy_success_probability(layout, slip, uniform_policy(layout.n_cells), horizon, start_cells)


def optimal_success_values(layout: Layout, slip: float, horizon: int) -> np.ndarray:
    """``V[s]`` = máxima probabilidad de llegar a la meta desde ``s`` en ``horizon`` pasos
    (iteración de valores de horizonte finito)."""
    model = transition_model(layout, slip)
    V = model.goal.astype(float)
    for _ in range(int(horizon)):
        Q = np.stack([model.P[a] @ V for a in range(N_ACTIONS)], axis=1)
        V = np.where(model.terminal, model.goal.astype(float), Q.max(axis=1))
    return V


def optimal_success_probability(layout: Layout, slip: float, horizon: int,
                                start_cells: Optional[Sequence[Cell]] = None) -> float:
    """Techo de rendimiento: lo mejor que puede hacer cualquier política en ese mapa."""
    return float(start_distribution(layout, start_cells) @ optimal_success_values(layout, slip, horizon))
