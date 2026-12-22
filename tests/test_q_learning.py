"""Unit test nhanh cho WP2.1 — Q-Learning (Lê Minh Tân).

Hàm train_q_learning hiện được viết trong notebooks/01-exploration.ipynb
(cell id "cell-07-qlearning-impl"), nên test sẽ đọc đúng cell đó và thực thi
trong một namespace có sẵn các hàm dùng chung của gói src.
Lệnh run: .\.venv\Scripts\python.exe -m pytest tests\test_q_learning.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import src
from src import evaluate_policy, make_env, validate_train_result

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "01-exploration.ipynb"
QLEARNING_CELL_ID = "cell-07-qlearning-impl"


def _load_train_q_learning():
    """Nạp hàm train_q_learning từ cell WP2.1 của notebook.
    - Input:
        + (không có): đọc file notebooks/01-exploration.ipynb.
    - Output:
        + train_q_learning: Hàm huấn luyện Q-Learning, chữ ký train_q_learning(env, config, verbose=False, log_every=1000).
    """
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell = next((c for c in nb["cells"] if c.get("id") == QLEARNING_CELL_ID), None)
    if cell is None:
        raise LookupError(f"Không tìm thấy cell {QLEARNING_CELL_ID!r} trong {NOTEBOOK_PATH.name}")

    namespace = {"np": np, **{name: getattr(src, name) for name in src.__all__}}
    exec(compile("".join(cell["source"]), f"{NOTEBOOK_PATH.name}::{QLEARNING_CELL_ID}", "exec"), namespace)
    return namespace["train_q_learning"]


train_q_learning = _load_train_q_learning()

FAST_CONFIG = {
    "num_episodes": 3000,
    "max_steps_per_episode": 100,
    "alpha": 0.1,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_min": 0.01,
    "epsilon_decay": 0.9995,
    "seed": 42,
}


@pytest.fixture(scope="module")
def deterministic_result():
    """Huấn luyện 1 lần trên 4x4 không trơn, dùng chung cho các test trong module."""
    env = make_env(map_name="4x4", is_slippery=False, seed=42, max_episode_steps=100)
    result = train_q_learning(env, FAST_CONFIG)
    yield env, result
    env.close()


def test_deterministic_map_reaches_full_win_rate(deterministic_result):
    env, result = deterministic_result
    metrics = evaluate_policy(env, result["Q"], num_episodes=100, seed=42)
    assert metrics["win_rate"] == 1.0
    assert metrics["avg_steps"] == 6.0  # Đường đi ngắn nhất trên bản đồ 4x4


def test_result_matches_group_contract(deterministic_result):
    _, result = deterministic_result
    assert validate_train_result(result, n_states=16, n_actions=4)
    assert result["algorithm"] == "q_learning"
    assert len(result["rewards"]) == FAST_CONFIG["num_episodes"]
    assert result["epsilons"][0] == 1.0
    assert min(result["epsilons"]) >= FAST_CONFIG["epsilon_min"]

    # Kiểm tra thêm trên môi trường trơn (ngẫu nhiên) theo đề bài
    slippery_env = make_env(map_name="4x4", is_slippery=True, seed=42, max_episode_steps=100)
    slippery_result = train_q_learning(slippery_env, {**FAST_CONFIG, "num_episodes": 500})
    slippery_env.close()
    assert validate_train_result(slippery_result, n_states=16, n_actions=4)


def test_same_seed_is_reproducible():
    config = {**FAST_CONFIG, "num_episodes": 500}
    results = []
    for _ in range(2):
        env = make_env(map_name="4x4", is_slippery=True, seed=42, max_episode_steps=100)
        results.append(train_q_learning(env, config))
        env.close()

    first, second = results
    np.testing.assert_array_equal(first["Q"], second["Q"])
    assert first["rewards"] == second["rewards"]
    assert first["outcomes"] == second["outcomes"]
    assert first["steps"] == second["steps"]
