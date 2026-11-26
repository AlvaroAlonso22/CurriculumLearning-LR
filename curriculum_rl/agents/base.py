"""Interfaz común de agentes (tabulares ahora, DQN más adelante).

El bucle de entrenamiento solo usa estos métodos, así que añadir un agente nuevo (p. ej.
DQN con ``EgocentricEncoder``) no requiere tocar ni los currículos ni el bucle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Agent(ABC):
    n_actions: int

    @abstractmethod
    def act(self, obs: Any, explore: bool = True) -> int:
        """Acción para ``obs``; con ``explore=False``, la voraz."""

    @abstractmethod
    def observe(self, obs: Any, action: int, reward: float, next_obs: Any,
                terminated: bool, truncated: bool) -> None:
        """Una transición: aquí ocurre el aprendizaje."""

    @abstractmethod
    def greedy_probs(self, obs: Any) -> np.ndarray:
        """Política voraz como distribución (uniforme entre acciones empatadas). Se usa para
        la evaluación exacta. No debe modificar el estado del agente."""

    def on_task_switch(self, task: str) -> None:
        """Aviso del currículo al cambiar de nivel (p. ej. para reiniciar ε)."""

    def end_episode(self) -> None:
        """Fin de episodio (por terminal, truncado o fin de presupuesto)."""

    def stats(self) -> dict[str, float]:
        """Valores para el log (ε actual, tamaño de la tabla...)."""
        return {}
