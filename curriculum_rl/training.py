"""Bucle de entrenamiento con presupuesto de pasos y evaluación periódica.

Contabilidad (lo que permite medir transferencia débil y fuerte):

* ``total_steps``: pasos de interacción en **todos** los niveles → eje de la transferencia
  fuerte (comparación justa con el entrenamiento directo).
* ``target_steps``: pasos solo en el nivel objetivo → eje de la transferencia débil (los
  niveles intermedios son coste hundido).

Evaluaciones (filas de ``evals``), todas con la política voraz y exactas:

* ``trigger="periodic"``: en ``0, eval_every, 2·eval_every, …, budget`` (alineadas entre
  semillas y estrategias, para promediar curvas).
* ``trigger="switch"``: justo antes del primer episodio tras cada cambio de nivel. La
  primera vez que se entra al objetivo da el *jumpstart*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .agents.base import Agent
from .curricula.base import Curriculum, CurriculumContext, EpisodeResult
from .envs.encoders import StateEncoder
from .evaluation import Evaluator
from .tasks import Task


@dataclass
class RunResult:
    evals: pd.DataFrame
    episodes: pd.DataFrame
    meta: dict = field(default_factory=dict)


def train(agent: Agent, curriculum: Curriculum, tasks: dict[str, Task], target: str,
          encoder: StateEncoder, budget_steps: int, eval_every: int,
          seed: Optional[int | np.random.SeedSequence] = None, eval_tasks: str | list[str] = "all",
          log_episodes: bool = True) -> RunResult:
    """Entrena ``agent`` siguiendo ``curriculum`` hasta gastar ``budget_steps`` pasos.

    ``eval_tasks``: ``"all"`` (todos los niveles; permite estudiar olvido), ``"target"`` o
    una lista de nombres.
    """
    if target not in tasks:
        raise ValueError(f"objetivo '{target}' no está en las tareas")
    eval_names = list(tasks) if eval_tasks == "all" else [target] if eval_tasks == "target" else list(eval_tasks)
    if target not in eval_names:
        eval_names.insert(0, target)

    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    env_seeds = ss.spawn(len(tasks))
    envs = {name: task.make_env() for name, task in tasks.items()}
    for (name, env), es in zip(envs.items(), env_seeds):
        env.reset(seed=int(es.generate_state(1)[0]))
    obs_tables = {name: encoder.table(task.layout) for name, task in tasks.items()}
    evaluator = Evaluator(tasks, encoder)

    total_steps = target_steps = episode = 0
    current: Optional[str] = None
    eval_rows: list[dict] = []
    ep_rows: list[dict] = []

    def ctx() -> CurriculumContext:
        return CurriculumContext(total_steps, budget_steps, episode, lambda n: evaluator(agent, n))

    def record(trigger: str) -> None:
        row = {"total_steps": total_steps, "target_steps": target_steps, "episode": episode,
               "task": current, "trigger": trigger}
        for n in eval_names:
            row[f"success_{n}"] = evaluator(agent, n)
        row.update(agent.stats())
        eval_rows.append(row)

    record("periodic")
    next_eval = eval_every

    while total_steps < budget_steps:
        name = curriculum.select(ctx())
        if name != current:
            current = name
            agent.on_task_switch(name)
            record("switch")
        env, table = envs[name], obs_tables[name]
        s, _ = env.reset()
        obs = table[s]
        ep_ret, ep_len, success = 0.0, 0, False
        is_target = name == target
        while True:
            a = agent.act(obs)
            s2, r, term, trunc, info = env.step(a)
            obs2 = table[s2]
            agent.observe(obs, a, r, obs2, term, trunc)
            total_steps += 1
            target_steps += is_target
            ep_len += 1
            ep_ret += r
            if total_steps >= next_eval:
                record("periodic")
                next_eval += eval_every
            if term or trunc or total_steps >= budget_steps:
                success = bool(info["success"])
                break
            obs = obs2
        agent.end_episode()
        result = EpisodeResult(name, episode, ep_len, total_steps, ep_ret, success)
        episode += 1
        curriculum.update(result, ctx())
        if log_episodes:
            ep_rows.append({"episode": result.episode, "task": name, "steps": ep_len,
                            "total_steps": total_steps, "return": ep_ret, "success": success})

    if eval_rows[-1]["total_steps"] != total_steps or eval_rows[-1]["trigger"] != "periodic":
        record("periodic")

    return RunResult(pd.DataFrame(eval_rows), pd.DataFrame(ep_rows),
                     {"episodes": episode, "total_steps": total_steps, "target_steps": target_steps})
