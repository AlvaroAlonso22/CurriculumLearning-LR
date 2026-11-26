"""Calendarios para ε (o α): constante, lineal o exponencial en número de pasos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np


@dataclass(frozen=True)
class Schedule:
    kind: str = "constant"   # "constant" | "linear" | "exponential"
    start: float = 0.1
    end: float = 0.1
    steps: int = 1           # pasos hasta llegar a ``end``

    def __post_init__(self) -> None:
        if self.kind not in ("constant", "linear", "exponential"):
            raise ValueError(f"tipo de calendario desconocido: {self.kind}")
        if self.kind == "exponential" and (self.start <= 0 or self.end <= 0):
            raise ValueError("el calendario exponencial necesita start, end > 0")

    def __call__(self, t: int) -> float:
        if self.kind == "constant":
            return self.start
        frac = min(1.0, t / max(1, self.steps))
        if self.kind == "linear":
            return self.start + (self.end - self.start) * frac
        return float(self.start * (self.end / self.start) ** frac)

    @classmethod
    def from_spec(cls, spec: Union["Schedule", dict, float, int]) -> "Schedule":
        if isinstance(spec, Schedule):
            return spec
        if isinstance(spec, (int, float, np.floating)):
            return cls("constant", float(spec), float(spec))
        return cls(**spec)
