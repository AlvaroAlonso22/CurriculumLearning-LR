"""Estrategias de secuenciación comparadas en el estudio.

=====================  =====================================================================
``direct``             Todo el presupuesto en el nivel objetivo (línea base).
``static``             Orden fijo; se pasa al siguiente nivel tras N episodios (o pasos).
``anti``               Igual que ``static`` con el orden invertido (control del orden).
``adaptive``           Se sube de nivel cuando el éxito supera un umbral (en entrenamiento
                       sobre una ventana, o voraz exacto).
``teacher_student``    Matiisen et al. (2017), algoritmo *Window*: el profesor elige el nivel
                       cuya curva de aprendizaje tiene mayor pendiente en valor absoluto.
``random``             Cada episodio en un nivel al azar (control).
``progression``        Bassich et al. (2020): la dificultad crece con una función (lineal o
                       exponencial) del progreso del presupuesto.
=====================  =====================================================================

En todas, tras el último nivel de la secuencia se sigue en él hasta agotar el presupuesto.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Optional, Sequence

import numpy as np

from .base import Curriculum, CurriculumContext, EpisodeResult


class Direct(Curriculum):
    kind = "direct"

    def select(self, ctx: CurriculumContext) -> str:
        return self.target


class _Staged(Curriculum):
    """Base de los currículos que recorren una secuencia de etapas."""

    def __init__(self, tasks, target, rng=None, *, order: Sequence[str], final_task: Optional[str] = None):
        super().__init__(tasks, target, rng)
        stages = self._check(order)
        if final_task is not None and final_task != stages[-1]:
            stages.append(self._check([final_task])[0])
        self.stages = stages
        self.stage = 0

    @property
    def current(self) -> str:
        return self.stages[self.stage]

    @property
    def last_stage(self) -> bool:
        return self.stage >= len(self.stages) - 1

    def advance(self) -> None:
        if not self.last_stage:
            self.stage += 1
            self._on_advance()

    def _on_advance(self) -> None:
        pass

    def select(self, ctx: CurriculumContext) -> str:
        return self.current

    def info(self) -> dict[str, Any]:
        return {"stage": self.stage}


class Static(_Staged):
    """``episodes_per_task`` (o ``steps_per_task``): entero o lista, una entrada por etapa
    salvo la última, que dura hasta el final."""

    kind = "static"

    def __init__(self, tasks, target, rng=None, *, order: Sequence[str],
                 episodes_per_task: int | Sequence[int] | None = None,
                 steps_per_task: int | Sequence[int] | None = None, final_task: Optional[str] = None):
        super().__init__(tasks, target, rng, order=order, final_task=final_task)
        if (episodes_per_task is None) == (steps_per_task is None):
            raise ValueError("static: indica exactamente uno de episodes_per_task o steps_per_task")
        self.unit = "episodes" if episodes_per_task is not None else "steps"
        n = episodes_per_task if episodes_per_task is not None else steps_per_task
        n_bounded = len(self.stages) - 1
        self.limits = [int(n)] * n_bounded if np.isscalar(n) else [int(x) for x in n]
        if len(self.limits) < n_bounded:
            raise ValueError(f"static: hacen falta {n_bounded} duraciones, hay {len(self.limits)}")
        self.count = 0

    def update(self, result: EpisodeResult, ctx: CurriculumContext) -> None:
        if self.last_stage:
            return
        self.count += 1 if self.unit == "episodes" else result.steps
        if self.count >= self.limits[self.stage]:
            self.count = 0
            self.advance()


class Anti(Static):
    """Anti-curriculum: el mismo ``order`` recorrido al revés (difícil → fácil)."""

    kind = "anti"

    def __init__(self, tasks, target, rng=None, *, order: Sequence[str], **kwargs):
        super().__init__(tasks, target, rng, order=list(reversed(list(order))), **kwargs)


class Adaptive(_Staged):
    """Sube de nivel cuando el éxito en el nivel actual alcanza ``threshold``.

    ``measure="train"``: tasa de éxito de los últimos ``window`` episodios de entrenamiento
    (con exploración). ``measure="greedy"``: probabilidad de éxito voraz exacta, comprobada
    cada ``check_every`` episodios. ``max_episodes_per_task`` evita atascarse en un nivel.
    """

    kind = "adaptive"

    def __init__(self, tasks, target, rng=None, *, order: Sequence[str], threshold: float = 0.8,
                 window: int = 50, measure: str = "train", check_every: int = 10,
                 max_episodes_per_task: Optional[int] = None, final_task: Optional[str] = None):
        super().__init__(tasks, target, rng, order=order, final_task=final_task)
        if measure not in ("train", "greedy"):
            raise ValueError("adaptive: measure debe ser 'train' o 'greedy'")
        self.threshold, self.window, self.measure = threshold, window, measure
        self.check_every, self.max_episodes = check_every, max_episodes_per_task
        self.recent: deque[bool] = deque(maxlen=window)
        self.episodes_in_stage = 0

    def _on_advance(self) -> None:
        self.recent.clear()
        self.episodes_in_stage = 0

    def update(self, result: EpisodeResult, ctx: CurriculumContext) -> None:
        if self.last_stage:
            return
        self.episodes_in_stage += 1
        self.recent.append(result.success)
        if self.measure == "train":
            ready = len(self.recent) == self.window and np.mean(self.recent) >= self.threshold
        else:
            ready = self.episodes_in_stage % self.check_every == 0 and ctx.evaluate(self.current) >= self.threshold
        if ready or (self.max_episodes is not None and self.episodes_in_stage >= self.max_episodes):
            self.advance()


class TeacherStudent(Curriculum):
    """Teacher-Student Curriculum Learning, algoritmo *Window* (Matiisen et al., 2017).

    El profesor trabaja por bloques de ``block`` episodios. Al final de cada bloque anota la
    puntuación del nivel entrenado (éxito medio del bloque o éxito voraz exacto) y estima la
    pendiente de su curva con una regresión sobre las últimas ``window`` puntuaciones.
    Elige el nivel con mayor ``|pendiente|`` (progreso u olvido), con exploración ε-voraz.
    Los niveles con menos de dos puntuaciones se prueban primero.
    """

    kind = "teacher_student"

    def __init__(self, tasks, target, rng=None, *, task_pool: Optional[Sequence[str]] = None,
                 block: int = 10, window: int = 10, epsilon: float = 0.1, score: str = "train"):
        super().__init__(tasks, target, rng)
        if score not in ("train", "greedy"):
            raise ValueError("teacher_student: score debe ser 'train' o 'greedy'")
        self.pool = self._check(task_pool) if task_pool else list(self.tasks)
        self.block, self.epsilon, self.score = block, epsilon, score
        self.history: dict[str, deque[tuple[int, float]]] = {t: deque(maxlen=window) for t in self.pool}
        self.current: Optional[str] = None
        self.remaining = 0
        self.block_successes: list[bool] = []
        self.n_blocks = 0

    def slopes(self) -> dict[str, float]:
        out = {}
        for t, h in self.history.items():
            if len(h) < 2:
                out[t] = np.inf
            else:
                x, y = np.array(h, dtype=float).T
                out[t] = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else 0.0
        return out

    def _choose(self) -> str:
        slopes = self.slopes()
        untried = [t for t, s in slopes.items() if np.isinf(s)]
        if untried:
            return untried[int(self.rng.integers(len(untried)))]
        if self.rng.random() < self.epsilon:
            return self.pool[int(self.rng.integers(len(self.pool)))]
        mags = np.array([abs(slopes[t]) for t in self.pool])
        best = np.flatnonzero(mags == mags.max())
        return self.pool[int(best[self.rng.integers(len(best))])]

    def select(self, ctx: CurriculumContext) -> str:
        if self.remaining <= 0:
            self.current = self._choose()
            self.remaining = self.block
            self.block_successes = []
        return self.current

    def update(self, result: EpisodeResult, ctx: CurriculumContext) -> None:
        self.block_successes.append(result.success)
        self.remaining -= 1
        if self.remaining <= 0:
            s = float(np.mean(self.block_successes)) if self.score == "train" else ctx.evaluate(self.current)
            self.history[self.current].append((self.n_blocks, s))
            self.n_blocks += 1

    def info(self) -> dict[str, Any]:
        return {"blocks": self.n_blocks}


class RandomMix(Curriculum):
    kind = "random"

    def __init__(self, tasks, target, rng=None, *, task_pool: Optional[Sequence[str]] = None,
                 weights: Optional[Sequence[float]] = None):
        super().__init__(tasks, target, rng)
        self.pool = self._check(task_pool) if task_pool else list(self.tasks)
        w = np.ones(len(self.pool)) if weights is None else np.asarray(weights, dtype=float)
        self.p = w / w.sum()

    def select(self, ctx: CurriculumContext) -> str:
        return self.pool[int(self.rng.choice(len(self.pool), p=self.p))]


class Progression(Curriculum):
    """Función de progresión (Bassich et al., 2020) sobre una secuencia ordenada de niveles.

    El progreso ``x = pasos / (horizon · presupuesto)`` se transforma con ``f(x)`` y se elige
    el nivel ``floor(f(x) · n)``. ``function="linear"``: ``f(x) = x``;
    ``"exponential"``: ``f(x) = (e^{k x} − 1) / (e^k − 1)`` (lento al principio si ``k > 0``).
    """

    kind = "progression"

    def __init__(self, tasks, target, rng=None, *, order: Sequence[str], function: str = "linear",
                 k: float = 3.0, horizon: float = 0.8):
        super().__init__(tasks, target, rng)
        if function not in ("linear", "exponential"):
            raise ValueError("progression: function debe ser 'linear' o 'exponential'")
        self.order = self._check(order)
        self.function, self.k, self.horizon = function, k, horizon

    def f(self, x: float) -> float:
        x = min(1.0, max(0.0, x))
        if self.function == "linear" or self.k == 0:
            return x
        return (np.exp(self.k * x) - 1) / (np.exp(self.k) - 1)

    def select(self, ctx: CurriculumContext) -> str:
        x = ctx.total_steps / (self.horizon * ctx.budget) if ctx.budget else 1.0
        idx = min(len(self.order) - 1, int(self.f(x) * len(self.order)))
        return self.order[idx]


CURRICULA = {c.kind: c for c in (Direct, Static, Anti, Adaptive, TeacherStudent, RandomMix, Progression)}


def make_curriculum(spec: dict, tasks: Sequence[str], target: str, rng: np.random.Generator | None = None) -> Curriculum:
    """``{"type": "adaptive", "order": [...], "threshold": 0.8}``. Las claves ``name`` y
    ``agent`` (sobrescrituras del agente) se ignoran aquí."""
    params = {k: v for k, v in spec.items() if k not in ("type", "name", "agent")}
    kind = spec.get("type")
    if kind not in CURRICULA:
        raise ValueError(f"currículo desconocido '{kind}'. Opciones: {sorted(CURRICULA)}")
    return CURRICULA[kind](tasks, target, rng, **params)
