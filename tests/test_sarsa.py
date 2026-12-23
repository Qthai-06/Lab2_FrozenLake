"""Unit tests cho thuật toán SARSA (WP3.1 — src/sarsa.py)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import evaluate_policy, load_config, make_env, validate_train_result  # noqa: E402
from src.sarsa import train_sarsa  # noqa: E402


def test_sarsa_deterministic_4x4_reaches_100_percent() -> None:
    env = make_env(map_name="4x4", is_slippery=False, seed=42)
    try:
        res = train_sarsa(
            env,
            {
                "num_episodes": 3000,
                "alpha": 0.1,
                "gamma": 0.99,
                "epsilon_decay": 0.998,
                "seed": 42,
            },
        )
        assert res["algorithm"] == "sarsa"
        assert validate_train_result(res, n_states=16, n_actions=4)

        eval_res = evaluate_policy(env, res["Q"], num_episodes=100, seed=42)
        assert eval_res["win_rate"] == 1.0
        assert eval_res["hole_rate"] == 0.0
        assert eval_res["timeout_rate"] == 0.0
    finally:
        env.close()


def test_sarsa_reproducibility_with_same_seed() -> None:
    cfg = load_config()
    short_cfg = {**cfg["training"], "num_episodes": 500, "seed": 42}

    env1 = make_env(map_name="4x4", is_slippery=True, seed=42)
    env2 = make_env(map_name="4x4", is_slippery=True, seed=42)
    try:
        res1 = train_sarsa(env1, short_cfg)
        res2 = train_sarsa(env2, short_cfg)
    finally:
        env1.close()
        env2.close()

    assert validate_train_result(res1, n_states=16, n_actions=4)
    np.testing.assert_array_equal(res1["Q"], res2["Q"])
    assert res1["rewards"] == res2["rewards"]
    assert res1["outcomes"] == res2["outcomes"]
    assert res1["epsilons"] == res2["epsilons"]
    assert res1["steps"] == res2["steps"]


def test_sarsa_truncation_outcome_separated_from_hole() -> None:
    env = make_env(map_name="4x4", is_slippery=False, seed=42)
    try:
        # Từ ô 0 không có bước nào rơi hố hoặc chạm đích trong đúng 1 bước -> phải là truncated
        res = train_sarsa(
            env,
            {"num_episodes": 20, "max_steps_per_episode": 1, "seed": 42},
        )
        assert validate_train_result(res, n_states=16, n_actions=4)
        assert all(out == "truncated" for out in res["outcomes"])
        assert all(st == 1 for st in res["steps"])
    finally:
        env.close()


def test_sarsa_slippery_nested_config_learns_policy() -> None:
    cfg = load_config()
    env = make_env(
        map_name=cfg["environment"]["map_name"],
        is_slippery=True,
        seed=cfg["environment"]["seed"],
        max_episode_steps=cfg["training"]["max_steps_per_episode"],
    )
    try:
        res = train_sarsa(env, cfg)
        assert res["algorithm"] == "sarsa"
        assert validate_train_result(res, n_states=16, n_actions=4)

        eval_res = evaluate_policy(env, res["Q"], num_episodes=500, seed=42)
        total_rate = eval_res["win_rate"] + eval_res["hole_rate"] + eval_res["timeout_rate"]
        assert total_rate == pytest.approx(1.0)
        assert eval_res["win_rate"] > 0.5
    finally:
        env.close()
