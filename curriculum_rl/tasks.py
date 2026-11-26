"""Tareas (= niveles del curriculum) y su construcción a partir de la configuración.

Una ``Task`` es un MDP concreto: mapa + resbalamiento + horizonte + recompensas + casillas
de salida. Las tareas se describen en el YAML del experimento; ``build_tasks`` admite:

.. code-block:: yaml

    tasks:
      - name: dificil                      # mapa generado (semilla fija → siempre el mismo)
        generate: {size: 10, hole_density: 0.2, seed: 7, min_distance: 18}
        slip: 0.1
        max_steps: 150
      - name: facil                        # mismo mapa, salida a distancia 4 de la meta
        from: dificil                      # (reverse curriculum)
        start_distance: 4                  # o [3, 5] para un rango
      - name: clasico
        map: 8x8                           # mapa predefinido o lista de filas
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Optional

from .envs.generator import generate_layout
from .envs.layout import Cell, Layout
from .envs.maze_lake import MazeLakeEnv, RewardSpec


@dataclass(frozen=True)
class Task:
    name: str
    layout: Layout
    slip: float = 0.0
    max_steps: int = 100
    rewards: RewardSpec = field(default_factory=RewardSpec)
    start_cells: Optional[tuple[Cell, ...]] = None

    @property
    def starts(self) -> tuple[Cell, ...]:
        return self.start_cells or (self.layout.start,)

    def make_env(self) -> MazeLakeEnv:
        return MazeLakeEnv(self.layout, slip=self.slip, max_steps=self.max_steps,
                           rewards=self.rewards, start_cells=self.start_cells)

    def summary(self) -> dict[str, Any]:
        """Descripción básica (los indicadores de dificultad están en ``difficulty.py``)."""
        dist = self.layout.goal_distances
        start_d = [float(dist[c]) for c in self.starts]
        return {
            "task": self.name,
            "nrow": self.layout.nrow,
            "ncol": self.layout.ncol,
            "n_holes": len(self.layout.holes),
            "hole_density": round(self.layout.hole_density, 4),
            "slip": self.slip,
            "max_steps": self.max_steps,
            "n_starts": len(self.starts),
            "start_distance": sum(start_d) / len(start_d),
        }


def _layout_from_spec(spec: dict[str, Any]) -> Layout:
    if "map" in spec:
        return Layout.from_any(spec["map"])
    gen = dict(spec["generate"])
    size = gen.pop("size")
    seed = gen.pop("seed", None)
    for key in ("start", "goal"):
        if isinstance(gen.get(key), list):
            gen[key] = tuple(gen[key])
    return generate_layout(size, rng=seed, **gen)


def build_task(spec: dict[str, Any], defaults: Optional[dict[str, Any]] = None,
               existing: Optional[dict[str, Task]] = None) -> Task:
    # Los valores por defecto no pisan lo heredado con ``from``.
    spec = dict(spec) if "from" in spec else {**(defaults or {}), **spec}
    existing = existing or {}
    if "name" not in spec:
        raise ValueError(f"tarea sin nombre: {spec}")
    if "from" in spec:
        base = existing.get(spec["from"])
        if base is None:
            raise ValueError(f"'{spec['name']}' deriva de '{spec['from']}', que no está definida antes")
        task = replace(base, name=spec["name"])
    elif "map" in spec or "generate" in spec:
        task = Task(spec["name"], _layout_from_spec(spec))
    else:
        raise ValueError(f"la tarea '{spec['name']}' necesita 'map', 'generate' o 'from'")

    changes: dict[str, Any] = {}
    for key in ("slip", "max_steps"):
        if key in spec:
            changes[key] = type(getattr(task, key))(spec[key])
    if "rewards" in spec:
        changes["rewards"] = RewardSpec(**spec["rewards"])
    if "start" in spec:
        changes["layout"] = task.layout.with_start(tuple(spec["start"]))
        changes["start_cells"] = None
    if "start_distance" in spec:
        d = spec["start_distance"]
        lo, hi = (d, d) if isinstance(d, int) else d
        cells = (changes.get("layout") or task.layout).cells_at_distance(lo, hi)
        if not cells:
            raise ValueError(f"'{spec['name']}': no hay casillas a distancia {d} de la meta")
        changes["start_cells"] = tuple(cells)
    return replace(task, **changes) if changes else task


def build_tasks(specs: list[dict[str, Any]], defaults: Optional[dict[str, Any]] = None) -> dict[str, Task]:
    """Construye las tareas en orden (una puede derivar de otra anterior con ``from``)."""
    tasks: dict[str, Task] = {}
    for spec in specs:
        task = build_task(spec, defaults, tasks)
        if task.name in tasks:
            raise ValueError(f"tarea duplicada: {task.name}")
        tasks[task.name] = task
    return tasks
