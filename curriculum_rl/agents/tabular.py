"""Agentes tabulares: Q-learning y SARSA con tabla en diccionario.

La tabla es un ``dict`` estado → ``np.ndarray`` de valores, así que funciona con cualquier
encoder *hashable* y crece solo con los estados visitados. La transferencia entre niveles
del curriculum es implícita: el mismo agente (y su tabla) sigue entrenando en el nivel
siguiente. Para ablaciones sin transferencia, ``reset_q_on_switch=True``.
"""

from __future__ import annotations

from typing import Any, Hashable, Optional

import numpy as np

from .base import Agent
from .schedules import Schedule


class TabularAgent(Agent):
    def __init__(self, n_actions: int = 4, alpha: float = 0.1, gamma: float = 0.99,
                 epsilon: Schedule | dict | float = 0.1, init_q: float = 0.0,
                 reset_epsilon_on_switch: bool = False, reset_q_on_switch: bool = False,
                 seed: Optional[int | np.random.SeedSequence] = None):
        self.n_actions = n_actions
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = Schedule.from_spec(epsilon)
        self.init_q = float(init_q)
        self.reset_epsilon_on_switch = reset_epsilon_on_switch
        self.reset_q_on_switch = reset_q_on_switch
        self.rng = np.random.default_rng(seed)
        self.q: dict[Hashable, np.ndarray] = {}
        self.t = 0            # pasos de aprendizaje totales
        self._t_eps0 = 0      # origen del calendario de ε (se mueve si se reinicia)
        self._n_switches = 0

    # ------------------------------------------------------------------ tabla
    def values(self, obs: Hashable) -> np.ndarray:
        q = self.q.get(obs)
        if q is None:
            q = np.full(self.n_actions, self.init_q)
            self.q[obs] = q
        return q

    def peek(self, obs: Hashable) -> np.ndarray:
        """Como ``values`` pero sin crear la entrada."""
        q = self.q.get(obs)
        return q if q is not None else np.full(self.n_actions, self.init_q)

    def _argmax(self, q: np.ndarray) -> int:
        best = np.flatnonzero(q == q.max())
        return int(best[0]) if len(best) == 1 else int(best[self.rng.integers(len(best))])

    @property
    def current_epsilon(self) -> float:
        return self.epsilon(self.t - self._t_eps0)

    def _select(self, obs: Hashable, explore: bool) -> int:
        if explore and self.rng.random() < self.current_epsilon:
            return int(self.rng.integers(self.n_actions))
        return self._argmax(self.peek(obs))

    # ------------------------------------------------------------------ interfaz
    def act(self, obs: Hashable, explore: bool = True) -> int:
        return self._select(obs, explore)

    def greedy_probs(self, obs: Hashable) -> np.ndarray:
        q = self.peek(obs)
        best = q == q.max()
        return best / best.sum()

    def on_task_switch(self, task: str) -> None:
        if self._n_switches > 0:  # el primer "cambio" es el inicio del entrenamiento
            if self.reset_epsilon_on_switch:
                self._t_eps0 = self.t
            if self.reset_q_on_switch:
                self.q.clear()
        self._n_switches += 1

    def stats(self) -> dict[str, float]:
        return {"epsilon": self.current_epsilon, "q_states": len(self.q)}

    def state_dict(self) -> dict[str, Any]:
        return {"q": {k: v.copy() for k, v in self.q.items()}, "t": self.t}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.q = {k: np.asarray(v, dtype=float).copy() for k, v in state["q"].items()}
        self.t = int(state.get("t", 0))


class QLearningAgent(TabularAgent):
    """Off-policy: ``Q(s,a) += α [r + γ max_a' Q(s',a') − Q(s,a)]``."""

    def observe(self, obs, action, reward, next_obs, terminated, truncated) -> None:
        q = self.values(obs)
        target = reward if terminated else reward + self.gamma * self.peek(next_obs).max()
        q[action] += self.alpha * (target - q[action])
        self.t += 1


class SarsaAgent(TabularAgent):
    """On-policy: ``Q(s,a) += α [r + γ Q(s',a') − Q(s,a)]`` con ``a'`` la acción que de verdad
    se ejecutará después (se elige aquí y ``act`` la devuelve en el paso siguiente)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending: Optional[tuple[Hashable, int]] = None

    def act(self, obs: Hashable, explore: bool = True) -> int:
        if explore and self._pending is not None and self._pending[0] == obs:
            a = self._pending[1]
            self._pending = None
            return a
        return self._select(obs, explore)

    def observe(self, obs, action, reward, next_obs, terminated, truncated) -> None:
        q = self.values(obs)
        if terminated:
            target = reward
            self._pending = None
        else:
            a2 = self._select(next_obs, explore=True)
            target = reward + self.gamma * self.peek(next_obs)[a2]
            self._pending = None if truncated else (next_obs, a2)
        q[action] += self.alpha * (target - q[action])
        self.t += 1

    def end_episode(self) -> None:
        self._pending = None


AGENTS = {"q_learning": QLearningAgent, "sarsa": SarsaAgent}


def make_agent(spec: dict, seed=None, n_actions: int = 4) -> Agent:
    """``{"type": "q_learning", "alpha": 0.1, "gamma": 0.99, "epsilon": {...}}``."""
    spec = dict(spec)
    kind = spec.pop("type", "q_learning")
    if kind not in AGENTS:
        raise ValueError(f"agente desconocido '{kind}'. Opciones: {sorted(AGENTS)}")
    return AGENTS[kind](n_actions=n_actions, seed=seed, **spec)
