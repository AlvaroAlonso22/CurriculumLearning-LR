"""Interfaz de un currículo (secuenciador de tareas).

En cada episodio el bucle pregunta ``select(ctx)`` qué nivel toca y, al acabar, informa
con ``update(result, ctx)``. El contexto permite a los currículos adaptativos consultar el
rendimiento voraz exacto de cualquier nivel (``ctx.evaluate(nombre)``) sin gastar pasos de
interacción.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np


@dataclass
class EpisodeResult:
    task: str
    episode: int        # índice global del episodio
    steps: int          # pasos de este episodio
    total_steps: int    # pasos acumulados tras el episodio
    ret: float          # retorno sin descontar
    success: bool


@dataclass
class CurriculumContext:
    total_steps: int
    budget: int
    episode: int
    evaluate: Callable[[str], float]  # probabilidad de éxito voraz exacta en un nivel

    @property
    def progress(self) -> float:
        return self.total_steps / self.budget if self.budget else 1.0


class Curriculum(ABC):
    kind: str = "base"

    def __init__(self, tasks: Sequence[str], target: str, rng: np.random.Generator | None = None):
        if target not in tasks:
            raise ValueError(f"el nivel objetivo '{target}' no está entre las tareas {list(tasks)}")
        self.tasks = list(tasks)
        self.target = target
        self.rng = rng if rng is not None else np.random.default_rng()

    @abstractmethod
    def select(self, ctx: CurriculumContext) -> str:
        """Nivel del próximo episodio."""

    def update(self, result: EpisodeResult, ctx: CurriculumContext) -> None:
        """Resultado del episodio que se acaba de jugar."""

    def info(self) -> dict[str, Any]:
        """Estado interno para el log (opcional)."""
        return {}

    def _check(self, names: Sequence[str]) -> list[str]:
        unknown = [n for n in names if n not in self.tasks]
        if unknown:
            raise ValueError(f"{self.kind}: niveles desconocidos {unknown}; disponibles {self.tasks}")
        return list(names)
