"""Evaluación de la política voraz de un agente en una tarea.

* ``evaluate_exact``: probabilidad exacta de éxito dentro de ``max_steps`` (cadena de Markov
  inducida por la política voraz; desempates uniformes). Sin ruido y sin gastar pasos, así
  que se puede evaluar a menudo y en todos los niveles (útil para medir olvido).
* ``evaluate_monte_carlo``: simulación clásica, para validar la exacta o para agentes cuya
  política dependa de algo más que la casilla.

Ninguna de las dos cuenta como interacción de entrenamiento.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .agents.base import Agent
from .envs.dynamics import policy_success_probability
from .envs.encoders import StateEncoder
from .envs.layout import N_ACTIONS
from .tasks import Task


def greedy_policy_matrix(agent: Agent, task: Task, encoder: StateEncoder) -> np.ndarray:
    """Matriz ``(S, A)`` de la política voraz del agente sobre las casillas del mapa."""
    table = encoder.table(task.layout)
    pi = np.empty((task.layout.n_cells, N_ACTIONS))
    for s, obs in enumerate(table):
        pi[s] = agent.greedy_probs(obs)
    return pi


def evaluate_exact(agent: Agent, task: Task, encoder: StateEncoder) -> float:
    pi = greedy_policy_matrix(agent, task, encoder)
    return policy_success_probability(task.layout, task.slip, pi, task.max_steps, task.starts)


def evaluate_monte_carlo(agent: Agent, task: Task, encoder: StateEncoder, episodes: int = 100,
                         seed: int | None = None) -> dict[str, float]:
    env = task.make_env()
    table = encoder.table(task.layout)
    rng = np.random.default_rng(seed)
    successes, returns, lengths = [], [], []
    for _ in range(episodes):
        s, _ = env.reset(seed=int(rng.integers(2**31)))
        ret, done, n = 0.0, False, 0
        while not done:
            probs = agent.greedy_probs(table[s])
            a = int(rng.choice(N_ACTIONS, p=probs))
            s, r, term, trunc, info = env.step(a)
            ret += r
            n += 1
            done = term or trunc
        successes.append(info["success"])
        returns.append(ret)
        lengths.append(n)
    return {"success": float(np.mean(successes)), "return": float(np.mean(returns)),
            "length": float(np.mean(lengths))}


class Evaluator:
    """Evalúa un agente en las tareas por nombre (``evaluator(agent, "dificil")``)."""

    def __init__(self, tasks: dict[str, Task], encoder: StateEncoder):
        self.tasks = tasks
        self.encoder = encoder

    def __call__(self, agent: Agent, task: str) -> float:
        return evaluate_exact(agent, self.tasks[task], self.encoder)

    def all(self, agent: Agent, names: list[str] | None = None) -> dict[str, Any]:
        return {n: self(agent, n) for n in (names or list(self.tasks))}
