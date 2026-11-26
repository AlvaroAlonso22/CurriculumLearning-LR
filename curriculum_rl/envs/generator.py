"""Generación de mapas aleatorios **resolubles** con los mandos de dificultad del lago.

Mandos (los que sugiere el profesor): tamaño, densidad de agujeros, distancia inicio-meta
y resbalamiento (este último es del entorno, no del mapa). Opcionalmente, paredes.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from .layout import FROZEN, GOAL, HOLE, START, WALL, Cell, Layout

CellSpec = Union[Cell, str, None]


def _as_rng(rng: Union[np.random.Generator, int, None]) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _shape(size: Union[int, tuple[int, int]]) -> tuple[int, int]:
    return (size, size) if isinstance(size, (int, np.integer)) else (int(size[0]), int(size[1]))


def generate_layout(size: Union[int, tuple[int, int]], hole_density: float = 0.2, *,
                    rng: Union[np.random.Generator, int, None] = None,
                    start: CellSpec = (0, 0), goal: CellSpec = "corner",
                    min_distance: Optional[int] = None, max_distance: Optional[int] = None,
                    wall_density: float = 0.0, max_tries: int = 10_000) -> Layout:
    """Mapa aleatorio con camino garantizado de ``S`` a ``G``.

    Parámetros
    ----------
    size          : lado (cuadrado) o ``(filas, columnas)``.
    hole_density  : fracción de casillas libres (sin contar S y G) que son agujeros.
    start, goal   : casilla, ``"random"`` o, para la meta, ``"corner"`` (esquina opuesta a
                    (0, 0), como en Frozen Lake).
    min_distance, max_distance : restricción sobre la longitud del camino más corto (BFS).
    wall_density  : fracción de casillas libres que son paredes (0 = Frozen Lake clásico).
    """
    rng = _as_rng(rng)
    nrow, ncol = _shape(size)
    n_cells = nrow * ncol
    if not 0 <= hole_density + wall_density < 1:
        raise ValueError("hole_density + wall_density debe estar en [0, 1)")

    for _ in range(max_tries):
        s = (int(rng.integers(nrow)), int(rng.integers(ncol))) if start == "random" else tuple(start)
        if goal == "corner":
            g = (nrow - 1, ncol - 1)
        elif goal == "random":
            g = (int(rng.integers(nrow)), int(rng.integers(ncol)))
        else:
            g = tuple(goal)
        if s == g:
            continue
        grid = np.full((nrow, ncol), FROZEN)
        grid[s], grid[g] = START, GOAL
        free = [i for i in range(n_cells) if divmod(i, ncol) not in (s, g)]
        n_holes = int(round(hole_density * len(free)))
        n_walls = int(round(wall_density * len(free)))
        chosen = rng.permutation(free)[: n_holes + n_walls]
        for k, idx in enumerate(chosen):
            grid[divmod(int(idx), ncol)] = HOLE if k < n_holes else WALL
        layout = Layout(tuple("".join(r) for r in grid))
        d = layout.shortest_path_length
        if not np.isfinite(d):
            continue
        if (min_distance is not None and d < min_distance) or (max_distance is not None and d > max_distance):
            continue
        return layout
    raise RuntimeError("no se ha encontrado un mapa con esas restricciones; relaja densidad o distancias")


def reverse_curriculum_starts(layout: Layout, distances: list[Union[int, tuple[int, int]]]) -> list[list[Cell]]:
    """Para cada distancia (o rango ``(d_min, d_max)``) devuelve las casillas de inicio a esa
    distancia BFS de la meta. Base del *reverse curriculum* (Florensa et al., 2017):
    el mapa es siempre el mismo y solo se aleja la salida."""
    out = []
    for d in distances:
        lo, hi = (d, d) if isinstance(d, (int, np.integer)) else d
        cells = layout.cells_at_distance(int(lo), int(hi))
        if not cells:
            raise ValueError(f"no hay casillas a distancia {d} de la meta")
        out.append(cells)
    return out
