"""Unit tests cho các module dùng chung WP1.1 (src/utils.py và src/contract.py)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract import (  # noqa: E402
    build_train_result,
    generate_mock_train_result,
    load_train_result_json,
    save_episodes_csv,
    save_summary_csv,
    save_train_result_json,
    validate_train_result,
)
from src.utils import (  # noqa: E402
    FIGURES_DIR,
    LOGS_DIR,
    MOCK_LOGS_DIR,
    OUTPUTS_DIR,
    REPORT_PATH,
    classify_outcome,
    epsilon_greedy,
    evaluate_policy,
    extract_train_params,
    greedy_action,
    load_config,
    make_env,
    moving_average,
    set_seed,
)


def test_load_config() -> None:
    cfg = load_config()
    assert cfg["environment"]["env_id"] == "FrozenLake-v1"
    assert cfg["environment"]["map_name"] == "4x4"
    assert "epsilon_decay_values" in cfg["experiments"]


def test_extract_train_params_nested_and_flat() -> None:
    cfg = load_config()
    nested = extract_train_params(cfg)
    flat = extract_train_params({"alpha": 0.25, "num_episodes": 500, "seed": 99})

    assert nested["alpha"] == 0.1
    assert nested["num_episodes"] == 10000
    assert nested["seed"] == 42

    assert flat["alpha"] == 0.25
    assert flat["num_episodes"] == 500
    assert flat["seed"] == 99
    assert set(nested.keys()) == set(flat.keys())


@pytest.mark.parametrize("map_name,expected_states", [("4x4", 16), ("8x8", 64)])
def test_make_env_and_5_tuple_api(map_name: str, expected_states: int) -> None:
    env = make_env(map_name=map_name, is_slippery=True, seed=42)
    try:
        obs, info = env.reset(seed=42)
        assert isinstance(obs, (int, np.integer))
        assert isinstance(info, dict)
        assert env.observation_space.n == expected_states
        assert env.action_space.n == 4

        step_out = env.step(0)
        assert len(step_out) == 5
        next_obs, reward, terminated, truncated, step_info = step_out
        assert isinstance(next_obs, (int, np.integer))
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(step_info, dict)
    finally:
        env.close()


def test_set_seed_reproducibility() -> None:
    env1 = make_env(seed=123)
    rng1 = set_seed(123, env=env1)
    seq1 = [int(rng1.integers(4)) for _ in range(10)]
    env1.close()

    env2 = make_env(seed=123)
    rng2 = set_seed(123, env=env2)
    seq2 = [int(rng2.integers(4)) for _ in range(10)]
    env2.close()

    assert seq1 == seq2


def test_classify_outcome() -> None:
    assert classify_outcome(1.0, True, False) == "win"
    assert classify_outcome(0.0, True, False) == "hole"
    assert classify_outcome(0.0, False, True) == "truncated"
    assert classify_outcome(0.0, False, False) == "ongoing"


def test_epsilon_greedy_exploration_and_tie_breaking() -> None:
    env = make_env(seed=42)
    try:
        rng = set_seed(42, env=env)
        q_zero = np.zeros((16, 4), dtype=float)

        actions_explore = {
            epsilon_greedy(q_zero, 0, epsilon=1.0, env=env, rng=rng) for _ in range(120)
        }
        assert actions_explore == {0, 1, 2, 3}

        actions_greedy_tie = {
            epsilon_greedy(q_zero, 0, epsilon=0.0, env=env, rng=rng) for _ in range(120)
        }
        assert actions_greedy_tie == {0, 1, 2, 3}

        # Đảm bảo không dùng np.isclose làm mờ giá trị nhỏ hợp lệ (vd 1e-11)
        q_tiny = np.zeros((16, 4), dtype=float)
        q_tiny[0, 2] = 1e-11
        chosen = {
            epsilon_greedy(q_tiny, 0, epsilon=0.0, env=env, rng=rng) for _ in range(30)
        }
        assert chosen == {2}

        with pytest.raises(ValueError):
            epsilon_greedy(q_zero, 0, epsilon=-0.1, env=env)
        with pytest.raises(ValueError):
            epsilon_greedy(q_zero, 0, epsilon=1.5, env=env)
    finally:
        env.close()


def test_greedy_action_validation() -> None:
    q = np.array([[0.0, 0.5, 0.5, 0.1]])
    assert greedy_action(q, 0, tie_break="first") == 1
    with pytest.raises(ValueError):
        greedy_action(q, 0, tie_break="invalid")


def test_evaluate_policy_rates_and_determinism() -> None:
    env = make_env(map_name="4x4", is_slippery=True, seed=42)
    try:
        mock_res = generate_mock_train_result(algorithm="q_learning", num_episodes=200, seed=42)
        res1 = evaluate_policy(env, mock_res["Q"], num_episodes=100, seed=42)
        res2 = evaluate_policy(env, mock_res["Q"], num_episodes=100, seed=42)

        assert res1 == res2
        total_rate = res1["win_rate"] + res1["hole_rate"] + res1["timeout_rate"]
        assert total_rate == pytest.approx(1.0)
        assert res1["win_rate"] > 0.5
        assert res1["avg_steps"] > 0
    finally:
        env.close()


def test_moving_average_modes_and_edge_cases() -> None:
    assert moving_average([], window=5).size == 0

    short = moving_average([1.0, 3.0, 5.0], window=10, mode="same_length")
    np.testing.assert_allclose(short, [1.0, 2.0, 3.0])

    exact = moving_average([1.0, 2.0, 3.0], window=3, mode="same_length")
    np.testing.assert_allclose(exact, [1.0, 1.5, 2.0])

    long_same = moving_average([1.0, 2.0, 3.0, 4.0, 5.0], window=3, mode="same_length")
    np.testing.assert_allclose(long_same, [1.0, 1.5, 2.0, 3.0, 4.0])

    long_valid = moving_average([1.0, 2.0, 3.0, 4.0, 5.0], window=3, mode="valid")
    np.testing.assert_allclose(long_valid, [2.0, 3.0, 4.0])

    short_valid = moving_average([2.0, 4.0], window=5, mode="valid")
    np.testing.assert_allclose(short_valid, [3.0])

    with pytest.raises(ValueError):
        moving_average([1.0, 2.0], window=0)


def test_contract_validation_and_io_roundtrip(tmp_path: Path) -> None:
    res = build_train_result(
        Q=np.zeros((16, 4)),
        rewards=[0.0, 1.0],
        outcomes=["hole", "win"],
        epsilons=[1.0, 0.5],
        steps=[5, 12],
        algorithm="q_learning",
        config={"alpha": 0.1},
    )
    assert validate_train_result(res, n_states=16, n_actions=4)

    json_path = save_train_result_json(res, tmp_path / "res.json")
    loaded = load_train_result_json(json_path)
    assert isinstance(loaded["Q"], np.ndarray)
    np.testing.assert_allclose(loaded["Q"], res["Q"])
    assert loaded["outcomes"] == ["hole", "win"]

    ep_csv = save_episodes_csv(res, tmp_path / "episodes.csv")
    assert ep_csv.exists()
    assert "episode,reward,outcome,epsilon,steps" in ep_csv.read_text(encoding="utf-8")

    sum_csv = save_summary_csv([{"algorithm": "q_learning", "win_rate": 0.5}], tmp_path / "sum.csv")
    assert sum_csv.exists()

    # Kiểm tra các trường hợp không hợp lệ
    bad_outcome = dict(res, outcomes=["hole", "invalid_label"])
    with pytest.raises(ValueError):
        validate_train_result(bad_outcome)

    bad_len = dict(res, epsilons=[1.0])
    with pytest.raises(ValueError):
        validate_train_result(bad_len)

    bad_q = dict(res, Q=np.zeros((16, 3)))
    with pytest.raises(ValueError):
        validate_train_result(bad_q, n_states=16, n_actions=4)


def test_committed_mock_files_valid() -> None:
    assert OUTPUTS_DIR == ROOT / "outputs"
    assert LOGS_DIR == OUTPUTS_DIR / "logs"
    assert MOCK_LOGS_DIR == LOGS_DIR / "mock"
    assert FIGURES_DIR == OUTPUTS_DIR / "figures"
    assert REPORT_PATH == OUTPUTS_DIR / "report.md"

    mock_dir = MOCK_LOGS_DIR
    expected_jsons = (
        "mock_q_learning_4x4.json",
        "mock_sarsa_4x4.json",
        "mock_decay_0.99.json",
        "mock_decay_0.999.json",
        "mock_decay_0.9995.json",
    )
    for filename in expected_jsons:
        loaded = load_train_result_json(mock_dir / filename)
        assert validate_train_result(loaded, n_states=16, n_actions=4)
        assert len(loaded["rewards"]) == 2000

    mock_q = load_train_result_json(mock_dir / "mock_q_learning_4x4.json")
    mock_s = load_train_result_json(mock_dir / "mock_sarsa_4x4.json")
    env = make_env(map_name="4x4", is_slippery=True, seed=42)
    try:
        eval_q = evaluate_policy(env, mock_q["Q"], num_episodes=500, seed=42)
        eval_s = evaluate_policy(env, mock_s["Q"], num_episodes=500, seed=42)
        assert eval_s["hole_rate"] < eval_q["hole_rate"]
    finally:
        env.close()

    assert (mock_dir / "mock_summary.csv").exists()
    assert REPORT_PATH.exists()
