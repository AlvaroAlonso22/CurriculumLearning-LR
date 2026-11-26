"""Mapas tipo Frozen Lake / laberinto.

Casillas
--------
``S`` inicio · ``F`` hielo · ``H`` agujero (terminal, sin recompensa) · ``G`` meta (terminal)
``W`` pared (no se puede entrar: el agente se queda donde está; no existe en Gymnasium,
pero permite construir laberintos "de verdad").

Acciones (mismo orden que Gymnasium): 0 = ←, 1 = ↓, 2 = →, 3 = ↑.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import cached_property
from typing import Iterable, Sequence, Union

import numpy as np

LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
N_ACTIONS = 4
ACTION_DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0))
ACTION_ARROWS = ("←", "↓", "→", "↑")

START, FROZEN, HOLE, GOAL, WALL = "S", "F", "H", "G", "W"
VALID_CELLS = frozenset("SFHGW")

Cell = tuple[int, int]

PRESET_MAPS: dict[str, list[str]] = {
    "4x4": ["SFFF", "FHFH", "FFFH", "HFFG"],
    "8x8": ["SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF",
            "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG"],
}


@dataclass(frozen=True)
class Layout:
    """Mapa inmutable (y por tanto *hashable*: se puede usar como clave de caché).

    Los estados se numeran como en Gymnasium: ``s = fila * ncol + columna``.
    """

    rows: tuple[str, ...]

    def __post_init__(self) -> None:
        rows = tuple(str(r) for r in self.rows)
        object.__setattr__(self, "rows", rows)
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("el mapa debe ser rectangular y no vacío")
        bad = set("".join(rows)) - VALID_CELLS
        if bad:
            raise ValueError(f"casillas no válidas en el mapa: {sorted(bad)}")
        if sum(r.count(START) for r in rows) != 1:
            raise ValueError("el mapa necesita exactamente una 'S'")
        if not any(GOAL in r for r in rows):
            raise ValueError("el mapa necesita al menos una 'G'")

    # ------------------------------------------------------------------ construcción
    @classmethod
    def from_any(cls, spec: Union["Layout", str, Sequence[str]]) -> "Layout":
        """Acepta un ``Layout``, el nombre de un mapa predefinido (``"4x4"``, ``"8x8"``),
        un texto con una fila por línea o una lista de filas."""
        if isinstance(spec, Layout):
            return spec
        if isinstance(spec, str):
            if spec in PRESET_MAPS:
                return cls(tuple(PRESET_MAPS[spec]))
            return cls(tuple(line.strip() for line in spec.strip().splitlines() if line.strip()))
        return cls(tuple(spec))

    def with_cells(self, changes: dict[Cell, str]) -> "Layout":
        grid = [list(r) for r in self.rows]
        for (r, c), ch in changes.items():
            grid[r][c] = ch
        return Layout(tuple("".join(r) for r in grid))

    def with_start(self, cell: Cell) -> "Layout":
        """Mismo mapa con la ``S`` movida a ``cell`` (la antigua pasa a ser hielo)."""
        if self.at(cell) not in (FROZEN, START):
            raise ValueError(f"no se puede poner el inicio en {cell}: es '{self.at(cell)}'")
        return self.with_cells({self.start: FROZEN, cell: START})

    # ------------------------------------------------------------------ geometría
    @property
    def nrow(self) -> int:
        return len(self.rows)

    @property
    def ncol(self) -> int:
        return len(self.rows[0])

    @property
    def shape(self) -> tuple[int, int]:
        return self.nrow, self.ncol

    @property
    def n_cells(self) -> int:
        return self.nrow * self.ncol

    @cached_property
    def grid(self) -> np.ndarray:
        return np.array([list(r) for r in self.rows])

    def index(self, cell: Cell) -> int:
        return cell[0] * self.ncol + cell[1]

    def cell(self, index: int) -> Cell:
        return divmod(int(index), self.ncol)

    def at(self, cell: Cell) -> str:
        return self.rows[cell[0]][cell[1]]

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.nrow and 0 <= cell[1] < self.ncol

    def cells_of(self, kind: str) -> tuple[Cell, ...]:
        return tuple((r, c) for r, row in enumerate(self.rows) for c, ch in enumerate(row) if ch == kind)

    @cached_property
    def start(self) -> Cell:
        return self.cells_of(START)[0]

    @cached_property
    def goals(self) -> tuple[Cell, ...]:
        return self.cells_of(GOAL)

    @cached_property
    def holes(self) -> tuple[Cell, ...]:
        return self.cells_of(HOLE)

    @cached_property
    def walls(self) -> tuple[Cell, ...]:
        return self.cells_of(WALL)

    @property
    def hole_density(self) -> float:
        """Fracción de agujeros sobre las casillas que no son pared, inicio ni meta."""
        free = self.n_cells - len(self.walls) - 1 - len(self.goals)
        return len(self.holes) / free if free > 0 else 0.0

    def is_terminal(self, cell: Cell) -> bool:
        return self.at(cell) in (HOLE, GOAL)

    def move(self, cell: Cell, direction: int) -> Cell:
        """Movimiento determinista: los bordes y las paredes dejan al agente donde está."""
        dr, dc = ACTION_DELTAS[direction]
        nxt = (cell[0] + dr, cell[1] + dc)
        if not self.in_bounds(nxt) or self.at(nxt) == WALL:
            return cell
        return nxt

    # ------------------------------------------------------------------ distancias
    @cached_property
    def goal_distances(self) -> np.ndarray:
        """Distancia BFS (sin resbalar) de cada casilla a la meta más cercana, sin pasar
        por agujeros ni paredes. ``inf`` si no hay camino. Matriz ``(nrow, ncol)``."""
        dist = np.full(self.shape, np.inf)
        queue: deque[Cell] = deque()
        for g in self.goals:
            dist[g] = 0
            queue.append(g)
        while queue:
            cur = queue.popleft()
            for dr, dc in ACTION_DELTAS:
                nxt = (cur[0] + dr, cur[1] + dc)
                if self.in_bounds(nxt) and self.at(nxt) not in (HOLE, WALL, GOAL) and dist[nxt] == np.inf:
                    dist[nxt] = dist[cur] + 1
                    queue.append(nxt)
        return dist

    @property
    def shortest_path_length(self) -> float:
        return float(self.goal_distances[self.start])

    @property
    def is_solvable(self) -> bool:
        return np.isfinite(self.shortest_path_length)

    def cells_at_distance(self, d_min: int, d_max: int | None = None) -> list[Cell]:
        """Casillas no terminales a distancia BFS de la meta en ``[d_min, d_max]``."""
        d_max = d_min if d_max is None else d_max
        dist = self.goal_distances
        return [(r, c) for r in range(self.nrow) for c in range(self.ncol)
                if self.at((r, c)) in (FROZEN, START) and d_min <= dist[r, c] <= d_max]

    # ------------------------------------------------------------------ texto
    def __str__(self) -> str:
        return "\n".join(self.rows)

    def render(self, agent: Cell | None = None, marks: Iterable[Cell] = ()) -> str:
        marks = set(marks)
        out = []
        for r, row in enumerate(self.rows):
            line = []
            for c, ch in enumerate(row):
                if agent == (r, c):
                    line.append("@")
                elif (r, c) in marks and ch in (FROZEN, START):
                    line.append("*")
                else:
                    line.append(ch)
            out.append("".join(line))
        return "\n".join(out)
