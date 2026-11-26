"""Representaciones del estado (respuesta al comentario del profesor).

El índice de casilla de Gymnasium (0..15 en 4x4, 0..63 en 8x8) cambia de significado al
cambiar el tamaño del mapa, así que una tabla Q no se puede transferir entre tamaños. Aquí
el entorno devuelve siempre el índice de casilla y un *encoder* lo traduce a lo que ve el
agente. Cuatro opciones, de menos a más generalización:

=================  ============================  =========================================
Encoder            Estado                        Transferencia entre niveles
=================  ============================  =========================================
``position``       ``(fila, col)``               Solo si los niveles comparten mapa/tamaño
                                                 (p. ej. *reverse curriculum*). Markoviano.
``goal_relative``  ``(Δfila, Δcol)`` a la meta    Entre tamaños: "a 3 abajo y 2 a la derecha"
                   (opcionalmente recortado)     significa lo mismo en cualquier mapa. Markoviano
                                                 en un mapa fijo si no se recorta.
``local_view``     vecindario k×k + dirección    Entre mapas distintos: ve agujeros cercanos.
                   (o desplazamiento) a la meta  Puede ser **no markoviano** (aliasing).
``egocentric``     vector one-hot del vecindario Igual que ``local_view`` pero vectorial, de
                   + desplazamiento normalizado  dimensión fija: para DQN.
=================  ============================  =========================================

Todos los encoders son funciones deterministas de (mapa, casilla), así que se precalculan
una vez por mapa (``table``) y en el bucle de entrenamiento solo se indexa una lista.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Hashable

import numpy as np

from .layout import GOAL, HOLE, WALL, Cell, Layout

# Códigos de casilla para las vistas locales.
FREE, HOLE_CODE, WALL_CODE, GOAL_CODE = 0, 1, 2, 3


def _cell_code(layout: Layout, cell: Cell) -> int:
    if not layout.in_bounds(cell):
        return WALL_CODE
    ch = layout.at(cell)
    return {HOLE: HOLE_CODE, WALL: WALL_CODE, GOAL: GOAL_CODE}.get(ch, FREE)


def _goal_offset(layout: Layout, cell: Cell) -> tuple[int, int]:
    """Desplazamiento a la meta más cercana (Manhattan)."""
    g = min(layout.goals, key=lambda g: abs(g[0] - cell[0]) + abs(g[1] - cell[1]))
    return g[0] - cell[0], g[1] - cell[1]


class StateEncoder(ABC):
    """``encode(layout, cell)`` → observación del agente.

    ``tabular = True`` si la observación es *hashable* (clave de una tabla Q)."""

    tabular: bool = True

    def __init__(self) -> None:
        self._cache: dict[Layout, list[Any]] = {}

    @abstractmethod
    def encode(self, layout: Layout, cell: Cell) -> Any: ...

    def table(self, layout: Layout) -> list[Any]:
        """Observación de cada estado ``s`` del mapa (cacheada)."""
        if layout not in self._cache:
            self._cache[layout] = [self.encode(layout, layout.cell(s)) for s in range(layout.n_cells)]
        return self._cache[layout]

    @property
    def name(self) -> str:
        return type(self).__name__

    def __getstate__(self) -> dict:  # no serializar la caché entre procesos
        state = self.__dict__.copy()
        state["_cache"] = {}
        return state


class PositionEncoder(StateEncoder):
    name = "position"

    def encode(self, layout: Layout, cell: Cell) -> Hashable:
        return (int(cell[0]), int(cell[1]))


class GoalRelativeEncoder(StateEncoder):
    name = "goal_relative"

    def __init__(self, clip: int | None = None):
        super().__init__()
        self.clip = clip

    def encode(self, layout: Layout, cell: Cell) -> Hashable:
        dr, dc = _goal_offset(layout, cell)
        if self.clip is not None:
            dr, dc = int(np.clip(dr, -self.clip, self.clip)), int(np.clip(dc, -self.clip, self.clip))
        return (dr, dc)


class LocalViewEncoder(StateEncoder):
    """Vecindario ``(2·radius+1)²`` (sin la casilla central) + información de la meta.

    ``goal``: ``"sign"`` → (signo Δfila, signo Δcol); ``"offset"`` → desplazamiento recortado
    a ``±goal_clip``; ``"none"`` → nada.
    """

    name = "local_view"

    def __init__(self, radius: int = 1, goal: str = "sign", goal_clip: int = 3):
        super().__init__()
        if goal not in ("sign", "offset", "none"):
            raise ValueError("goal debe ser 'sign', 'offset' o 'none'")
        self.radius, self.goal, self.goal_clip = radius, goal, goal_clip

    def encode(self, layout: Layout, cell: Cell) -> Hashable:
        r0, c0 = cell
        k = self.radius
        view = tuple(_cell_code(layout, (r0 + dr, c0 + dc))
                     for dr in range(-k, k + 1) for dc in range(-k, k + 1) if (dr, dc) != (0, 0))
        if self.goal == "none":
            return view
        dr, dc = _goal_offset(layout, cell)
        if self.goal == "sign":
            g = (int(np.sign(dr)), int(np.sign(dc)))
        else:
            g = (int(np.clip(dr, -self.goal_clip, self.goal_clip)), int(np.clip(dc, -self.goal_clip, self.goal_clip)))
        return view + g


class EgocentricEncoder(StateEncoder):
    """Vector ``float32`` de dimensión fija ``3·(2r+1)² + 2`` para aproximadores (DQN):
    canales one-hot (agujero, pared/fuera, meta) del vecindario + desplazamiento a la meta
    normalizado por el lado del mapa."""

    name = "egocentric"
    tabular = False

    def __init__(self, radius: int = 2):
        super().__init__()
        self.radius = radius

    @property
    def dim(self) -> int:
        return 3 * (2 * self.radius + 1) ** 2 + 2

    def encode(self, layout: Layout, cell: Cell) -> np.ndarray:
        k = self.radius
        side = 2 * k + 1
        chans = np.zeros((3, side, side), dtype=np.float32)
        for i, dr in enumerate(range(-k, k + 1)):
            for j, dc in enumerate(range(-k, k + 1)):
                code = _cell_code(layout, (cell[0] + dr, cell[1] + dc))
                if code != FREE:
                    chans[code - 1, i, j] = 1.0
        dr, dc = _goal_offset(layout, cell)
        scale = max(layout.nrow, layout.ncol) - 1 or 1
        return np.concatenate([chans.ravel(), np.array([dr / scale, dc / scale], dtype=np.float32)])


ENCODERS = {
    "position": PositionEncoder,
    "goal_relative": GoalRelativeEncoder,
    "local_view": LocalViewEncoder,
    "egocentric": EgocentricEncoder,
}


def make_encoder(spec: dict | str | None) -> StateEncoder:
    """``{"type": "local_view", "radius": 1, "goal": "sign"}`` o simplemente ``"position"``."""
    spec = {"type": spec} if isinstance(spec, str) else dict(spec or {"type": "position"})
    kind = spec.pop("type")
    if kind not in ENCODERS:
        raise ValueError(f"encoder desconocido '{kind}'. Opciones: {sorted(ENCODERS)}")
    return ENCODERS[kind](**spec)
