import numpy as np
import pytest

from curriculum_rl.envs import (DOWN, LEFT, RIGHT, UP, Layout, MazeLakeEnv, RewardSpec, action_outcomes,
                                generate_layout, make_encoder, optimal_success_probability,
                                policy_success_probability, random_success_probability, transition_model)

CORRIDOR = Layout.from_any(["SFFG"])


def test_layout_parsing_and_validation():
    L = Layout.from_any("4x4")
    assert L.shape == (4, 4) and L.start == (0, 0) and L.goals == ((3, 3),)
    assert L.cell(L.index((2, 3))) == (2, 3)
    with pytest.raises(ValueError):
        Layout.from_any(["SFF", "FG"])          # no rectangular
    with pytest.raises(ValueError):
        Layout.from_any(["FFF", "FFG"])         # sin S
    with pytest.raises(ValueError):
        Layout.from_any(["SXF", "FFG"])         # casilla inválida


def test_moves_bounds_and_walls():
    L = Layout.from_any(["SWF", "FFG"])
    assert L.move((0, 0), RIGHT) == (0, 0)      # pared
    assert L.move((0, 0), UP) == (0, 0)         # borde
    assert L.move((0, 0), DOWN) == (1, 0)


def test_goal_distances_avoid_holes():
    L = Layout.from_any(["SHF", "FFF", "FHG"])
    assert L.shortest_path_length == 4
    assert np.isinf(L.goal_distances[0, 1])     # agujero
    assert set(L.cells_at_distance(1)) == {(1, 2)}


def test_action_outcomes_sum_to_one():
    for slip in (0.0, 0.2, 2 / 3, 1.0):
        for a in range(4):
            assert sum(p for _, p in action_outcomes(a, slip)) == pytest.approx(1.0)


def test_transition_rows_are_distributions():
    model = transition_model(Layout.from_any("8x8"), 0.3)
    for P in model.P:
        assert np.allclose(np.asarray(P.sum(axis=1)).ravel(), 1.0)


def test_env_deterministic_corridor():
    env = MazeLakeEnv(CORRIDOR, slip=0.0, max_steps=10)
    s, _ = env.reset(seed=0)
    assert s == 0
    for expected in (1, 2):
        s, r, term, trunc, info = env.step(RIGHT)
        assert (s, r, term, info["success"]) == (expected, 0.0, False, False)
    s, r, term, trunc, info = env.step(RIGHT)
    assert (s, r, term, trunc, info["success"]) == (3, 1.0, True, False, True)


def test_env_truncation_and_rewards():
    env = MazeLakeEnv(CORRIDOR, max_steps=2, rewards=RewardSpec(step=-0.1))
    env.reset(seed=0)
    _, r, term, trunc, _ = env.step(LEFT)
    assert r == pytest.approx(-0.1) and not term and not trunc
    _, _, term, trunc, _ = env.step(LEFT)
    assert trunc and not term


def test_env_slip_frequencies_match_model():
    env = MazeLakeEnv(["FFF", "FSF", "FFG"], slip=0.4, max_steps=None)
    env.reset(seed=1)
    counts = {}
    for _ in range(20000):
        env.s = 4
        s2, *_ = env.step(RIGHT)
        counts[s2] = counts.get(s2, 0) + 1
    # derecha (5) 0.6, arriba (1) 0.2, abajo (7) 0.2
    assert counts[5] / 20000 == pytest.approx(0.6, abs=0.02)
    assert counts[1] / 20000 == pytest.approx(0.2, abs=0.02)


def test_env_multiple_starts():
    env = MazeLakeEnv(["SFFG"], start_cells=[(0, 0), (0, 1)])
    env.reset(seed=0)
    seen = {env.reset()[0] for _ in range(50)}
    assert seen == {0, 1}


def test_exact_probabilities_on_corridor():
    # Política "siempre derecha": éxito con horizonte >= 3, fracaso con 2.
    right = np.zeros((4, 4)); right[:, RIGHT] = 1
    assert policy_success_probability(CORRIDOR, 0.0, right, 3) == pytest.approx(1.0)
    assert policy_success_probability(CORRIDOR, 0.0, right, 2) == pytest.approx(0.0)
    assert optimal_success_probability(CORRIDOR, 0.0, 3) == pytest.approx(1.0)
    # Política aleatoria, meta a 1 paso, horizonte 1: 1/4.
    assert random_success_probability(Layout.from_any(["SG"]), 0.0, 1) == pytest.approx(0.25)


def test_exact_matches_monte_carlo_random_policy():
    L = Layout.from_any("4x4")
    p = random_success_probability(L, 2 / 3, 50)
    env = MazeLakeEnv(L, slip=2 / 3, max_steps=50)
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    wins = 0
    n = 20000
    for _ in range(n):
        env.reset()
        while True:
            _, _, term, trunc, info = env.step(int(rng.integers(4)))
            if term or trunc:
                wins += info["success"]
                break
    assert wins / n == pytest.approx(p, abs=0.01)


def test_generator_is_solvable_and_reproducible():
    a = generate_layout(8, 0.25, rng=3, min_distance=14)
    b = generate_layout(8, 0.25, rng=3, min_distance=14)
    assert a == b and a.is_solvable and a.shortest_path_length >= 14
    assert len(a.holes) == round(0.25 * 62)


def test_encoders():
    small, big = generate_layout(5, 0.1, rng=0), generate_layout(9, 0.1, rng=0)
    pos = make_encoder("position")
    assert pos.table(small)[7] == (1, 2)
    rel = make_encoder({"type": "goal_relative"})
    # La casilla vecina a la meta tiene la misma representación en ambos tamaños.
    assert rel.encode(small, (4, 3)) == rel.encode(big, (8, 7)) == (0, 1)
    lv = make_encoder({"type": "local_view", "radius": 1, "goal": "sign"})
    obs = lv.encode(small, (0, 0))
    assert len(obs) == 8 + 2 and hash(obs) is not None
    ego = make_encoder({"type": "egocentric", "radius": 2})
    v = ego.encode(big, (0, 0))
    assert v.shape == (ego.dim,) and v.dtype == np.float32 and not ego.tabular
