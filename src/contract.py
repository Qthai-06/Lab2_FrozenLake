"""Chuẩn giao tiếp dữ liệu (Interface Contract), I/O và sinh dữ liệu mẫu (Mock Data) cho WP1.1."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

VALID_OUTCOMES = ("win", "hole", "truncated")
ACTION_NAMES = {0: "LEFT", 1: "DOWN", 2: "RIGHT", 3: "UP"}
ACTION_ARROWS = {0: "←", 1: "↓", 2: "→", 3: "↑"}
REQUIRED_RESULT_KEYS = ("Q", "rewards", "outcomes", "epsilons")


def build_train_result(
    *,
    Q: np.ndarray,
    rewards: Sequence[float],
    outcomes: Sequence[str],
    epsilons: Sequence[float],
    steps: Sequence[int] | None = None,
    algorithm: str = "unknown",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Đóng gói và kiểm tra hợp lệ kết quả huấn luyện theo chuẩn chung của nhóm."""
    n_episodes = len(rewards)
    result: dict[str, Any] = {
        "algorithm": str(algorithm),
        "Q": np.asarray(Q, dtype=float),
        "rewards": [float(r) for r in rewards],
        "outcomes": [str(o) for o in outcomes],
        "epsilons": [float(e) for e in epsilons],
        "steps": [int(s) for s in steps] if steps is not None else [0] * n_episodes,
        "config": dict(config) if config is not None else {},
    }
    validate_train_result(result)
    return result


def validate_train_result(
    result: Mapping[str, Any],
    n_states: int | None = None,
    n_actions: int = 4,
) -> bool:
    """Kiểm tra dict kết quả huấn luyện có khớp schema và kiểu dữ liệu chuẩn không."""
    if not isinstance(result, Mapping):
        raise TypeError("Kết quả huấn luyện phải là dict/Mapping.")

    missing = [k for k in REQUIRED_RESULT_KEYS if k not in result]
    if missing:
        raise ValueError(f"Thiếu khóa bắt buộc trong kết quả huấn luyện: {missing}")

    q_arr = np.asarray(result["Q"], dtype=float)
    if q_arr.ndim != 2:
        raise ValueError(f"Q phải là mảng 2D, nhận shape={q_arr.shape}")
    if not np.all(np.isfinite(q_arr)):
        raise ValueError("Q chứa giá trị NaN hoặc Inf.")
    if q_arr.shape[1] != n_actions:
        raise ValueError(f"Q phải có {n_actions} cột hành động, nhận shape={q_arr.shape}")
    if n_states is not None and q_arr.shape[0] != n_states:
        raise ValueError(f"Q phải có {n_states} trạng thái, nhận shape={q_arr.shape}")

    rewards = result["rewards"]
    outcomes = result["outcomes"]
    epsilons = result["epsilons"]
    n_ep = len(rewards)
    if not (len(outcomes) == n_ep and len(epsilons) == n_ep):
        raise ValueError(
            f"Độ dài không khớp: rewards={n_ep}, outcomes={len(outcomes)}, epsilons={len(epsilons)}"
        )

    if "steps" in result and len(result["steps"]) != n_ep:
        raise ValueError(
            f"Độ dài steps ({len(result['steps'])}) phải bằng số episode ({n_ep})."
        )

    invalid_outcomes = {o for o in outcomes if o not in VALID_OUTCOMES}
    if invalid_outcomes:
        raise ValueError(
            f"outcomes chứa nhãn không hợp lệ {invalid_outcomes}; hợp lệ: {VALID_OUTCOMES}"
        )

    if any(not (0.0 <= float(eps) <= 1.0) for eps in epsilons):
        raise ValueError("Mọi giá trị trong epsilons phải nằm trong [0.0, 1.0].")

    return True


def save_train_result_json(result: Mapping[str, Any], filepath: str | Path) -> Path:
    """Lưu kết quả huấn luyện (đã validate) ra file JSON."""
    validate_train_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "algorithm": str(result.get("algorithm", "unknown")),
        "Q": np.asarray(result["Q"], dtype=float).tolist(),
        "rewards": [float(r) for r in result["rewards"]],
        "outcomes": [str(o) for o in result["outcomes"]],
        "epsilons": [float(e) for e in result["epsilons"]],
        "steps": [int(s) for s in result.get("steps", [0] * len(result["rewards"]))],
        "config": dict(result.get("config", {})),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_train_result_json(filepath: str | Path) -> dict[str, Any]:
    """Đọc file JSON kết quả huấn luyện và chuyển Q về np.ndarray."""
    path = Path(filepath)
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    return build_train_result(
        Q=np.asarray(raw["Q"], dtype=float),
        rewards=raw["rewards"],
        outcomes=raw["outcomes"],
        epsilons=raw["epsilons"],
        steps=raw.get("steps"),
        algorithm=raw.get("algorithm", "unknown"),
        config=raw.get("config", {}),
    )


def save_episodes_csv(result: Mapping[str, Any], filepath: str | Path) -> Path:
    """Xuất log từng episode (episode, reward, outcome, epsilon, steps) ra file CSV."""
    validate_train_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    rewards = result["rewards"]
    outcomes = result["outcomes"]
    epsilons = result["epsilons"]
    steps = result.get("steps", [0] * len(rewards))

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "outcome", "epsilon", "steps"])
        for idx, (r, out, eps, st) in enumerate(zip(rewards, outcomes, epsilons, steps), start=1):
            writer.writerow([idx, r, out, eps, st])
    return path


def save_summary_csv(rows: Sequence[Mapping[str, Any]], filepath: str | Path) -> Path:
    """Xuất bảng tổng hợp kết quả nhiều lần chạy thực nghiệm ra CSV."""
    if not rows:
        raise ValueError("rows không được rỗng khi ghi summary CSV.")
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _build_synthetic_q_table(
    algorithm: str,
    map_name: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Tạo Q-table giả lập (không chạy thuật toán học thật) để test trực quan hóa."""
    if map_name == "4x4":
        n_states = 16
        holes = {5, 7, 11, 12}
        goal = 15
        if algorithm == "sarsa":
            # Chính sách thận trọng né mép hố (tỉ lệ rơi hố thấp, đi nhiều bước hơn)
            preferred_q = {
                0: 0, 1: 3, 2: 3, 3: 3,
                4: 0, 6: 0, 8: 3, 9: 1,
                10: 0, 13: 2, 14: 1,
            }
        else:
            # Chính sách đi tắt sát mép hố ở nhánh trên/phải (đường ngắn hơn nhưng dễ trượt xuống hố hơn SARSA)
            preferred_q = {
                0: 0, 1: 3, 2: 1, 3: 3,
                4: 0, 6: 0, 8: 3, 9: 1,
                10: 0, 13: 2, 14: 2,
            }
    elif map_name == "8x8":
        n_states = 64
        holes = {19, 29, 35, 41, 42, 46, 49, 52, 54, 59}
        goal = 63
        preferred_q = {}
    else:
        raise ValueError(f"map_name không hỗ trợ: {map_name!r} (chỉ hỗ trợ '4x4' hoặc '8x8')")

    side = int(np.sqrt(n_states))
    Q = np.zeros((n_states, 4), dtype=float)
    for s in range(n_states):
        if s in holes or s == goal:
            continue
        row, col = divmod(s, side)
        dist = (side - 1 - row) + (side - 1 - col)
        base_val = max(0.05, 0.85 * (0.88 ** dist))
        best_a = preferred_q.get(s, 2 if col <= row else 1)
        for a in range(4):
            jitter = float(rng.uniform(0.005, 0.03))
            Q[s, a] = round(base_val + jitter if a == best_a else base_val * 0.65 + jitter, 4)

    return Q


def generate_mock_train_result(
    algorithm: str = "q_learning",
    num_episodes: int = 2000,
    map_name: str = "4x4",
    is_slippery: bool = True,
    epsilon_decay: float = 0.999,
    seed: int = 42,
) -> dict[str, Any]:
    """Sinh dữ liệu giả lập chuẩn schema cho WP5 viết trước code vẽ biểu đồ và Heatmap."""
    rng = np.random.default_rng(seed)
    Q = _build_synthetic_q_table(algorithm=algorithm, map_name=map_name, rng=rng)

    rewards: list[float] = []
    outcomes: list[str] = []
    epsilons: list[float] = []
    steps: list[int] = []

    epsilon = 1.0
    epsilon_min = 0.01
    if epsilon_decay <= 0.992:
        # Mô phỏng decay quá nhanh -> ngừng khám phá sớm, hội tụ dưới tối ưu
        target_win_prob = 0.36 if is_slippery else 0.55
    else:
        target_win_prob = 0.72 if is_slippery else 0.95
        if algorithm == "sarsa" and is_slippery:
            target_win_prob = 0.75

    for ep in range(num_episodes):
        progress = 1.0 / (1.0 + np.exp(-8.0 * ((ep / max(1, num_episodes)) - 0.35)))
        p_win = min(0.98, max(0.02, target_win_prob * progress * (1.0 - 0.6 * epsilon)))

        if float(rng.random()) < p_win:
            rewards.append(1.0)
            outcomes.append("win")
            steps.append(int(rng.integers(10, 35)))
        else:
            rewards.append(0.0)
            if float(rng.random()) < 0.92:
                outcomes.append("hole")
                steps.append(int(rng.integers(4, 22)))
            else:
                outcomes.append("truncated")
                steps.append(100)

        epsilons.append(round(epsilon, 6))
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    return build_train_result(
        Q=Q,
        rewards=rewards,
        outcomes=outcomes,
        epsilons=epsilons,
        steps=steps,
        algorithm=algorithm,
        config={
            "map_name": map_name,
            "is_slippery": is_slippery,
            "num_episodes": num_episodes,
            "epsilon_decay": epsilon_decay,
            "seed": seed,
            "is_mock": True,
        },
    )
