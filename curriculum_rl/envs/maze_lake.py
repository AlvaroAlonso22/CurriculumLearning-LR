"""Entorno Gymnasium: Frozen Lake con mapa, resbalamiento, horizonte e inicio configurables.

Diferencias con ``FrozenLake-v1``:

* ``slip`` continuo en ``[0, 1]`` (Gymnasium solo da ``success_rate`` con resbalón simétrico,
  que es el caso particular ``slip = 1 - success_rate``).
* Paredes ``W`` opcionales.
* Varios estados iniciales posibles (``start_cells``), necesario para el *reverse curriculum*:
  el mismo mapa con salidas cada vez más lejos de la meta.
* Recompensas configurables (``RewardSpec``) y truncado por ``max_steps`` integrado.
* Implementación en Python puro con transiciones precalculadas: es varias veces más rápido
  que ``gym.make("FrozenLake-v1")`` con sus *wrappers*, lo que importa con millones de pasos.

La observación es el índice de casilla ``s = fila * ncol + columna`` (como en Gymnasium). La
representación que ve el agente la decide un ``StateEncoder`` (ver ``encoders.py``), no el
entorno: así el mismo entorno sirve para Q-learning tabular y para DQN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .dynamics import action_outcomes
from .layout import GOAL, HOLE, N_ACTIONS, Cell, Layout


@dataclass(frozen=True)
class RewardSpec:
    """Recompensa al **entrar** en una casilla, más ``step`` en cada paso.

    Por defecto es la de Frozen Lake (recompensa dispersa: 1 en la meta, 0 en el resto).
    """

    goal: float = 1.0
    hole: float = 0.0
    step: float = 0.0


class MazeLakeEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, layout: Layout | str | Sequence[str], slip: float = 0.0,
                 max_steps: Optional[int] = 100, rewards: RewardSpec = RewardSpec(),
                 start_cells: Optional[Sequence[Cell]] = None, render_mode: Optional[str] = None):
        self.layout = Layout.from_any(layout)
        self.slip = float(slip)
        self.max_steps = max_steps
        self.rewards = rewards
        self.render_mode = render_mode
        L = self.layout
        self.observation_space = spaces.Discrete(L.n_cells)
        self.action_space = spaces.Discrete(N_ACTIONS)

        starts = list(start_cells) if start_cells else [L.start]
        for c in starts:
            if L.is_terminal(c) or L.at(c) == "W":
                raise ValueError(f"casilla de inicio no válida: {c} = '{L.at(c)}'")
        self.start_states = [L.index(c) for c in starts]

        # Tablas precalculadas (listas de Python: más rápidas que numpy para acceso escalar).
        self._terminal = [L.at(L.cell(s)) in (HOLE, GOAL) for s in range(L.n_cells)]
        self._goal = [L.at(L.cell(s)) == GOAL for s in range(L.n_cells)]
        enter = {GOAL: rewards.goal, HOLE: rewards.hole}
        self._enter_reward = [enter.get(L.at(L.cell(s)), 0.0) + rewards.step for s in range(L.n_cells)]
        self._outcomes: list[list[tuple[tuple[float, ...], tuple[int, ...]]]] = []
        for s in range(L.n_cells):
            per_action = []
            for a in range(N_ACTIONS):
                merged: dict[int, float] = {}
                for d, p in action_outcomes(a, self.slip):
                    s2 = L.index(L.move(L.cell(s), d))
                    merged[s2] = merged.get(s2, 0.0) + p
                nxt = tuple(merged)
                cum = tuple(np.cumsum([merged[k] for k in nxt]))
                per_action.append((cum, nxt))
            self._outcomes.append(per_action)

        self.s: int = self.start_states[0]
        self.t: int = 0

    # ------------------------------------------------------------------ API Gymnasium
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        super().reset(seed=seed)
        if options and "start" in options:
            self.s = self.layout.index(tuple(options["start"]))
        elif len(self.start_states) == 1:
            self.s = self.start_states[0]
        else:
            self.s = self.start_states[int(self.np_random.integers(len(self.start_states)))]
        self.t = 0
        return self.s, {}

    def step(self, action: int):
        cum, nxt = self._outcomes[self.s][int(action)]
        if len(nxt) == 1:
            s2 = nxt[0]
        else:
            u = self.np_random.random()
            i = 0
            while i < len(nxt) - 1 and u >= cum[i]:
                i += 1
            s2 = nxt[i]
        self.s = s2
        self.t += 1
        terminated = self._terminal[s2]
        truncated = (not terminated) and self.max_steps is not None and self.t >= self.max_steps
        return s2, self._enter_reward[s2], terminated, truncated, {"success": self._goal[s2]}

    def render(self) -> str:
        return self.layout.render(agent=self.layout.cell(self.s))
