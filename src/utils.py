"""Các hàm tiện ích dùng chung cho Lab 2 — FrozenLake (WP1.1)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import gymnasium as gym
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "hyperparameters.yaml"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
MOCK_LOGS_DIR = LOGS_DIR / "mock"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORT_PATH = OUTPUTS_DIR / "report.md"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Đọc file cấu hình siêu tham số YAML cho bài Lab 2."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"File cấu hình không hợp lệ (cần dạng mapping): {path}")
    return data


def extract_train_params(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Chuẩn hóa tham số huấn luyện từ dict YAML lồng nhau hoặc dict phẳng.

    Giúp WP2.1, WP3.1 và WP4 truyền config kiểu nào cũng không bị KeyError.
    """
    cfg = dict(config) if config is not None else {}
    train_sec = cfg.get("training") if isinstance(cfg.get("training"), Mapping) else cfg
    env_sec = cfg.get("environment") if isinstance(cfg.get("environment"), Mapping) else {}

    seed_val = train_sec.get("seed", cfg.get("seed", env_sec.get("seed", 42)))
    return {
        "num_episodes": int(train_sec.get("num_episodes", 10000)),
        "max_steps_per_episode": int(train_sec.get("max_steps_per_episode", 100)),
        "alpha": float(train_sec.get("alpha", 0.1)),
        "gamma": float(train_sec.get("gamma", 0.99)),
        "epsilon_start": float(train_sec.get("epsilon_start", 1.0)),
        "epsilon_min": float(train_sec.get("epsilon_min", 0.01)),
        "epsilon_decay": float(train_sec.get("epsilon_decay", 0.9995)),
        "seed": int(seed_val) if seed_val is not None else None,
    }


def set_seed(seed: int = 42, env: gym.Env | None = None) -> np.random.Generator:
    """Cố định seed cho random, numpy (và không gian hành động/trạng thái của env nếu có)."""
    random.seed(seed)
    np.random.seed(seed)
    if env is not None:
        env.reset(seed=seed)
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(seed)
        if hasattr(env.observation_space, "seed"):
            env.observation_space.seed(seed)
    return np.random.default_rng(seed)


def make_env(
    map_name: str = "4x4",
    is_slippery: bool = True,
    render_mode: str | None = None,
    max_episode_steps: int | None = None,
    seed: int | None = None,
) -> gym.Env:
    """Khởi tạo môi trường FrozenLake-v1 thống nhất cho toàn nhóm."""
    kwargs: dict[str, Any] = {
        "map_name": map_name,
        "is_slippery": is_slippery,
    }
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps

    env = gym.make("FrozenLake-v1", **kwargs)
    if seed is not None:
        set_seed(seed, env=env)
    return env


def classify_outcome(reward: float, terminated: bool, truncated: bool) -> str:
    """Phân loại kết cục bước cuối episode: 'win', 'hole', 'truncated', hoặc 'ongoing'."""
    if reward > 0:
        return "win"
    if terminated:
        return "hole"
    if truncated:
        return "truncated"
    return "ongoing"


def greedy_action(
    Q: np.ndarray,
    state: int,
    tie_break: str = "first",
    rng: np.random.Generator | None = None,
) -> int:
    """Chọn hành động tối ưu theo Q[state], hỗ trợ phá hòa 'first' hoặc 'random'."""
    if tie_break not in ("first", "random"):
        raise ValueError(f"tie_break phải là 'first' hoặc 'random', nhận được: {tie_break!r}")

    q_row = np.asarray(Q[state], dtype=float)
    if tie_break == "first":
        return int(np.argmax(q_row))

    max_val = float(np.max(q_row))
    best_actions = np.flatnonzero(q_row == max_val)
    if rng is not None:
        return int(rng.choice(best_actions))
    return int(np.random.choice(best_actions))


def epsilon_greedy(
    Q: np.ndarray,
    state: int,
    epsilon: float,
    env: gym.Env | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    """Chọn hành động theo chính sách epsilon-greedy với tie-breaking ngẫu nhiên."""
    if not 0.0 <= float(epsilon) <= 1.0:
        raise ValueError(f"epsilon phải nằm trong [0.0, 1.0], nhận được: {epsilon}")

    q_arr = np.asarray(Q)
    if q_arr.ndim != 2:
        raise ValueError(f"Q phải là mảng 2 chiều (n_states, n_actions), nhận shape={q_arr.shape}")

    n_actions = int(q_arr.shape[1])
    if env is not None and hasattr(env.action_space, "n"):
        env_actions = int(env.action_space.n)
        if env_actions != n_actions:
            raise ValueError(
                f"Số hành động không khớp giữa Q ({n_actions}) và env ({env_actions})"
            )

    rand_val = float(rng.random()) if rng is not None else float(np.random.random())
    if rand_val < float(epsilon):
        if rng is not None:
            return int(rng.integers(n_actions))
        return int(np.random.randint(n_actions))

    return greedy_action(q_arr, state, tie_break="random", rng=rng)


def evaluate_policy(
    env: gym.Env,
    Q: np.ndarray,
    num_episodes: int = 1000,
    seed: int | None = 42,
    tie_break: str = "first",
) -> dict[str, float | int]:
    """Đánh giá chính sách tham lam (epsilon = 0) qua nhiều episode.

    Trả về win_rate, hole_rate, timeout_rate (tổng bằng 1.0), avg_steps, avg_reward.
    """
    if num_episodes < 1:
        raise ValueError(f"num_episodes phải >= 1, nhận được: {num_episodes}")

    eval_rng = np.random.default_rng(seed)
    wins = 0
    holes = 0
    timeouts = 0
    total_steps = 0
    total_reward = 0.0

    for ep in range(num_episodes):
        state, _ = env.reset(seed=seed if (seed is not None and ep == 0) else None)
        terminated = False
        truncated = False
        ep_reward = 0.0
        ep_steps = 0
        last_reward = 0.0

        while not (terminated or truncated):
            action = greedy_action(Q, int(state), tie_break=tie_break, rng=eval_rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            last_reward = float(reward)
            ep_reward += last_reward
            ep_steps += 1
            state = next_state

        outcome = classify_outcome(last_reward, bool(terminated), bool(truncated))
        if outcome == "win":
            wins += 1
        elif outcome == "hole":
            holes += 1
        elif outcome == "truncated":
            timeouts += 1

        total_steps += ep_steps
        total_reward += ep_reward

    return {
        "win_rate": wins / num_episodes,
        "hole_rate": holes / num_episodes,
        "timeout_rate": timeouts / num_episodes,
        "avg_steps": total_steps / num_episodes,
        "avg_reward": total_reward / num_episodes,
        "num_episodes": num_episodes,
    }


def moving_average(
    values: Sequence[float] | np.ndarray,
    window: int = 100,
    mode: str = "same_length",
) -> np.ndarray:
    """Tính trung bình trượt 1D dùng np.cumsum.

    - mode='same_length' (mặc định): giữ nguyên độ dài N bằng trung bình tích lũy ở đoạn đầu.
    - mode='valid': cắt còn N - window + 1 (nếu 0 < N < window trả về trung bình toàn mảng).
    """
    if window < 1:
        raise ValueError(f"window phải >= 1, nhận được: {window}")
    if mode not in ("same_length", "valid"):
        raise ValueError(f"mode phải là 'same_length' hoặc 'valid', nhận được: {mode!r}")

    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"values phải là mảng 1 chiều, nhận shape={arr.shape}")

    n = arr.size
    if n == 0:
        return np.array([], dtype=float)

    cumsum = np.cumsum(arr, dtype=float)

    if mode == "same_length":
        if n <= window:
            return cumsum / np.arange(1, n + 1, dtype=float)
        head = cumsum[:window] / np.arange(1, window + 1, dtype=float)
        tail = (cumsum[window:] - cumsum[:-window]) / float(window)
        return np.concatenate((head, tail))

    if n < window:
        return np.array([float(arr.mean())], dtype=float)

    padded = np.concatenate(([0.0], cumsum))
    return (padded[window:] - padded[:-window]) / float(window)
