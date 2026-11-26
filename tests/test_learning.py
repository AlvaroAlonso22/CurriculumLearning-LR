import numpy as np
import pandas as pd
import pytest

from curriculum_rl.agents import QLearningAgent, SarsaAgent, Schedule, make_agent
from curriculum_rl.curricula import CurriculumContext, EpisodeResult, make_curriculum
from curriculum_rl.difficulty import difficulty_report, fit_difficulty_formula
from curriculum_rl.envs import make_encoder
from curriculum_rl.evaluation import evaluate_exact, evaluate_monte_carlo
from curriculum_rl.metrics import (area_under_curve, curve_on_grid, run_metrics, summarize,
                                   time_to_threshold)
from curriculum_rl.tasks import build_tasks
from curriculum_rl.training import train

SPECS = [
    {"name": "hard", "generate": {"size": 6, "hole_density": 0.15, "seed": 1, "min_distance": 10}, "max_steps": 60},
    {"name": "mid", "from": "hard", "start_distance": [5, 6]},
    {"name": "easy", "from": "hard", "start_distance": [1, 2]},
]
TASKS = build_tasks(SPECS)
NAMES = list(TASKS)
AGENT = {"type": "q_learning", "alpha": 0.2, "gamma": 0.95,
         "epsilon": {"kind": "linear", "start": 1.0, "end": 0.05, "steps": 15000}}


def ctx(steps=0, budget=1000, evaluate=lambda n: 0.0):
    return CurriculumContext(steps, budget, 0, evaluate)


def ep(task, success=True, steps=5):
    return EpisodeResult(task, 0, steps, 0, float(success), success)


# ----------------------------------------------------------------------------- tareas
def test_build_tasks_from_and_start_distance():
    assert TASKS["easy"].layout == TASKS["hard"].layout
    d = TASKS["hard"].layout.goal_distances
    assert all(1 <= d[c] <= 2 for c in TASKS["easy"].starts)
    assert TASKS["mid"].max_steps == 60


def test_difficulty_increases_along_reverse_curriculum():
    D = [difficulty_report(TASKS[n])["exploration_difficulty"] for n in ("easy", "mid", "hard")]
    assert D[0] < D[1] < D[2]


def test_fit_formula_recovers_linear_relation():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
    df["exploration_difficulty"] = 2 * df["a"] - 0.5 * df["b"] + 1
    f = fit_difficulty_formula(df, features=("a", "b"))
    assert f.coef == pytest.approx([2, -0.5]) and f.intercept == pytest.approx(1) and f.r2 == pytest.approx(1)


# ----------------------------------------------------------------------------- agentes
def test_schedules():
    lin = Schedule("linear", 1.0, 0.0, 10)
    assert lin(0) == 1.0 and lin(5) == pytest.approx(0.5) and lin(20) == 0.0
    exp = Schedule("exponential", 1.0, 0.01, 100)
    assert exp(100) == pytest.approx(0.01) and exp(50) == pytest.approx(0.1)


@pytest.mark.parametrize("cls", [QLearningAgent, SarsaAgent])
def test_tabular_agents_solve_small_map(cls):
    agent = cls(alpha=0.2, gamma=0.95, epsilon=Schedule("linear", 1.0, 0.05, 15000), seed=0)
    cur = make_curriculum({"type": "direct"}, NAMES, "hard")
    res = train(agent, cur, TASKS, "hard", make_encoder("position"), 30000, 5000, seed=0)
    assert res.evals["success_hard"].iloc[-1] > 0.9


def test_greedy_probs_ties_and_no_side_effects():
    agent = QLearningAgent(seed=0)
    assert np.allclose(agent.greedy_probs((0, 0)), 0.25)
    assert len(agent.q) == 0  # evaluar no crea entradas
    agent.values((0, 0))[2] = 1.0
    assert agent.greedy_probs((0, 0)).tolist() == [0, 0, 1, 0]


def test_reset_q_on_switch():
    agent = make_agent({**AGENT, "reset_q_on_switch": True}, seed=0)
    agent.on_task_switch("a")
    agent.values((0, 0))[0] = 1
    agent.on_task_switch("a")      # el primer cambio no borra; el segundo sí
    assert len(agent.q) == 0


def test_exact_evaluation_matches_monte_carlo():
    agent = make_agent(AGENT, seed=0)
    cur = make_curriculum({"type": "direct"}, NAMES, "hard")
    train(agent, cur, TASKS, "hard", make_encoder("position"), 6000, 6000, seed=0)
    enc = make_encoder("position")
    exact = evaluate_exact(agent, TASKS["mid"], enc)
    mc = evaluate_monte_carlo(agent, TASKS["mid"], enc, episodes=4000, seed=0)["success"]
    assert mc == pytest.approx(exact, abs=0.03)


# ----------------------------------------------------------------------------- currículos
def test_static_and_anti():
    cur = make_curriculum({"type": "static", "order": ["easy", "mid", "hard"], "episodes_per_task": 2}, NAMES, "hard")
    seq = []
    for _ in range(7):
        t = cur.select(ctx()); seq.append(t); cur.update(ep(t), ctx())
    assert seq == ["easy", "easy", "mid", "mid", "hard", "hard", "hard"]
    anti = make_curriculum({"type": "anti", "order": ["easy", "mid", "hard"], "episodes_per_task": 1}, NAMES, "hard")
    seq = []
    for _ in range(4):
        t = anti.select(ctx()); seq.append(t); anti.update(ep(t), ctx())
    assert seq == ["hard", "mid", "easy", "easy"]


def test_static_by_steps_and_final_task():
    cur = make_curriculum({"type": "anti", "order": ["easy", "hard"], "steps_per_task": [10, 10],
                           "final_task": "hard"}, NAMES, "hard")
    seq = []
    for _ in range(6):
        t = cur.select(ctx()); seq.append(t); cur.update(ep(t, steps=5), ctx())
    assert seq == ["hard", "hard", "easy", "easy", "hard", "hard"]


def test_adaptive_train_and_greedy():
    cur = make_curriculum({"type": "adaptive", "order": ["easy", "hard"], "threshold": 0.5, "window": 4}, NAMES, "hard")
    for s in (False, True, True, False):
        cur.update(ep("easy", s), ctx())
    assert cur.select(ctx()) == "hard"
    cur2 = make_curriculum({"type": "adaptive", "order": ["easy", "hard"], "measure": "greedy", "check_every": 2},
                           NAMES, "hard")
    c = ctx(evaluate=lambda n: 0.9)
    cur2.update(ep("easy"), c)
    assert cur2.select(c) == "easy"
    cur2.update(ep("easy"), c)
    assert cur2.select(c) == "hard"


def test_teacher_student_tries_all_then_follows_slope():
    cur = make_curriculum({"type": "teacher_student", "block": 1, "window": 5, "epsilon": 0.0}, NAMES, "hard",
                          np.random.default_rng(0))
    progress = {"easy": [0, 1, 1, 1, 1, 1, 1, 1], "mid": [0, 0.5, 1, 1, 1, 1, 1, 1], "hard": [0, 0, 0, 0, 0, 0, 0, 0]}
    counts = {n: 0 for n in NAMES}
    for _ in range(12):
        t = cur.select(ctx())
        i = min(counts[t], 7)
        counts[t] += 1
        cur.update(ep(t, bool(progress[t][i] > 0.5)), ctx())
    assert all(counts[n] >= 2 for n in NAMES)


def test_random_and_progression():
    rnd = make_curriculum({"type": "random"}, NAMES, "hard", np.random.default_rng(0))
    assert {rnd.select(ctx()) for _ in range(100)} == set(NAMES)
    prog = make_curriculum({"type": "progression", "order": ["easy", "mid", "hard"], "horizon": 1.0}, NAMES, "hard")
    picks = [prog.select(ctx(steps=s, budget=300)) for s in (0, 99, 100, 250, 300)]
    assert picks == ["easy", "easy", "mid", "hard", "hard"]


# ----------------------------------------------------------------------------- bucle y métricas
def test_train_budget_and_bookkeeping():
    cur = make_curriculum({"type": "static", "order": ["easy", "mid", "hard"], "episodes_per_task": 20}, NAMES, "hard")
    res = train(make_agent(AGENT, seed=0), cur, TASKS, "hard", make_encoder("position"), 5000, 1000, seed=0)
    ev, eps = res.evals, res.episodes
    assert eps["steps"].sum() == 5000 == ev["total_steps"].max()
    periodic = ev[ev["trigger"] == "periodic"]["total_steps"].tolist()
    assert periodic == [0, 1000, 2000, 3000, 4000, 5000]
    assert ev["target_steps"].max() == eps.loc[eps["task"] == "hard", "steps"].sum()
    assert list(ev[ev["trigger"] == "switch"]["task"]) == ["easy", "mid", "hard"]


def test_direct_has_equal_axes():
    res = train(make_agent(AGENT, seed=0), make_curriculum({"type": "direct"}, NAMES, "hard"), TASKS, "hard",
                make_encoder("position"), 3000, 1000, seed=0)
    assert (res.evals["total_steps"] == res.evals["target_steps"]).all()
    m = run_metrics(res.evals, "hard")
    # Con la tabla a cero la política voraz desempata al azar: jumpstart = paseo aleatorio.
    assert m["jumpstart"] == pytest.approx(difficulty_report(TASKS["hard"])["p_random"])


def test_metric_helpers():
    x, y = np.array([0, 10, 20, 30.]), np.array([0, 0.5, 0.9, 1.0])
    assert time_to_threshold(x, y, 0.8) == 20
    assert np.isnan(time_to_threshold(x, y, 1.1))
    assert area_under_curve(np.array([0, 1.]), np.array([1, 1.])) == pytest.approx(1)
    assert curve_on_grid(x, y, np.array([5, 10, 31])).tolist()[:2] == [0, 0.5]
    df = pd.DataFrame({"strategy": ["a", "a", "b"], "seed": [0, 1, 0], "final": [0.5, 0.7, 1.0],
                       "time_to_threshold_strong": [10, np.nan, 5]})
    s = summarize(df)
    assert s.loc[s.strategy == "a", "final"].item() == pytest.approx(0.6)
    assert s.loc[s.strategy == "a", "reached_strong"].item() == pytest.approx(0.5)
