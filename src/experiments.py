"""WP4.1 & WP4.2 — Nguyễn Vĩnh Phú: Thực nghiệm so sánh Q-Learning vs SARSA,
thử nghiệm epsilon_decay và các case lỗi siêu tham số trên FrozenLake-v1.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src import (LOGS_DIR, evaluate_policy, extract_train_params, load_config, make_env, moving_average, save_summary_csv, save_train_result_json,)
from src.q_learning import train_q_learning
from src.sarsa import train_sarsa


def _run_single_experiment(
    *, experiment_name: str, 
    algorithm: str, map_name: str,
    is_slippery: bool, train_params: Mapping[str, Any], 
    eval_episodes: int, output_filename: str,
    logs_dir: Path, note: str = "", verbose: bool = False,) -> dict[str, Any]:
    
    """Chạy huấn luyện 1 cấu hình, đánh giá tách bạch 3 kết cục và lưu log JSON."""
    seed = train_params.get("seed", 42)
    max_steps = int(train_params.get("max_steps_per_episode", 100))

    env = make_env(map_name=map_name, is_slippery=is_slippery, max_episode_steps=max_steps, seed=seed,)
    try:
        if algorithm == "q_learning":
            result = train_q_learning(env, config=train_params, verbose=verbose)
        elif algorithm == "sarsa":
            result = train_sarsa(env, config=train_params, verbose=verbose)
        else:
            raise ValueError(f"Thuật toán không hỗ trợ: {algorithm!r}")

        # Gắn thêm metadata môi trường & tên thí nghiệm vào config của JSON
        result["config"].update(
            {
                "experiment_name": experiment_name,
                "map_name": map_name,
                "is_slippery": is_slippery,
                "is_mock": False,
                "note": note,
            }
        )

        # Đánh giá chính sách tham lam (epsilon = 0) tách bạch 3 kết cục: win / hole / truncated
        eval_metrics = evaluate_policy(env, result["Q"], num_episodes=eval_episodes, seed=seed,)
    finally:
        env.close()

    rewards = result["rewards"]
    train_last1000_win_rate = float(np.mean(rewards[-1000:])) if rewards else 0.0
    train_ma100_std = float(np.std(moving_average(rewards, window=100))) if rewards else 0.0

    json_path = save_train_result_json(result, logs_dir / output_filename)
    if verbose:
        print(
            f"[DONE] {experiment_name:<28} | eval_win={eval_metrics['win_rate']:.3f} "
            f"| train_last1000={train_last1000_win_rate:.3f} "
            f"| ma100_std={train_ma100_std:.4f} "
            f"| hole={eval_metrics['hole_rate']:.3f} "
            f"| timeout={eval_metrics['timeout_rate']:.3f} -> {json_path.name}"
        )

    return {
        "experiment_name": experiment_name,
        "algorithm": algorithm,
        "map_name": map_name,
        "is_slippery": is_slippery,
        "alpha": float(train_params["alpha"]),
        "gamma": float(train_params["gamma"]),
        "epsilon_min": float(train_params["epsilon_min"]),
        "epsilon_decay": float(train_params["epsilon_decay"]),
        "episodes": int(train_params["num_episodes"]),
        "win_rate": round(float(eval_metrics["win_rate"]), 4),
        "hole_rate": round(float(eval_metrics["hole_rate"]), 4),
        "timeout_rate": round(float(eval_metrics["timeout_rate"]), 4),
        "avg_steps": round(float(eval_metrics["avg_steps"]), 2),
        "train_last1000_win_rate": round(train_last1000_win_rate, 4),
        "train_ma100_std": round(train_ma100_std, 4),
        "is_mock": False,
        "log_file": output_filename,
        "note": note,
    }


def run_wp41_comparison(config: Mapping[str, Any], logs_dir: Path = LOGS_DIR, include_8x8: bool = False, verbose: bool = True,) -> list[dict[str, Any]]:
    """WP4.1: Đối chiếu Q-Learning vs SARSA trên cùng siêu tham số (is_slippery=True)."""
    env_cfg = config.get("environment", {})
    eval_cfg = config.get("evaluation", {})
    base_params = extract_train_params(config)

    map_name = str(env_cfg.get("map_name", "4x4"))
    is_slippery = True
    eval_episodes = int(eval_cfg.get("eval_episodes", 1000))

    summary_rows: list[dict[str, Any]] = []

    # 1. Q-Learning 4x4 slippery
    summary_rows.append(
        _run_single_experiment(
            experiment_name="q_learning_4x4_slippery",
            algorithm="q_learning",
            map_name=map_name,
            is_slippery=is_slippery,
            train_params=copy.deepcopy(base_params),
            eval_episodes=eval_episodes,
            output_filename="q_learning_4x4_slippery.json",
            logs_dir=logs_dir,
            note="WP4.1 baseline Q-Learning (4x4, is_slippery=True)",
            verbose=verbose,
        )
    )

    # 2. SARSA 4x4 slippery (cùng siêu tham số & seed)
    summary_rows.append(
        _run_single_experiment(
            experiment_name="sarsa_4x4_slippery",
            algorithm="sarsa",
            map_name=map_name,
            is_slippery=is_slippery,
            train_params=copy.deepcopy(base_params),
            eval_episodes=eval_episodes,
            output_filename="sarsa_4x4_slippery.json",
            logs_dir=logs_dir,
            note="WP4.1 baseline SARSA (4x4, is_slippery=True)",
            verbose=verbose,
        )
    )

    # Tùy chọn mở rộng map 8x8 (tăng số episode và max_steps để đủ hội tụ)
    if include_8x8:
        params_8x8 = copy.deepcopy(base_params)
        params_8x8["num_episodes"] = max(20000, int(base_params["num_episodes"]) * 2)
        params_8x8["max_steps_per_episode"] = 200
        params_8x8["epsilon_decay"] = 0.9998

        for algo in ("q_learning", "sarsa"):
            exp_name = f"{algo}_8x8_slippery"
            summary_rows.append(
                _run_single_experiment(
                    experiment_name=exp_name,
                    algorithm=algo,
                    map_name="8x8",
                    is_slippery=True,
                    train_params=copy.deepcopy(params_8x8),
                    eval_episodes=eval_episodes,
                    output_filename=f"{exp_name}.json",
                    logs_dir=logs_dir,
                    note=f"WP4.1 mo rong {algo} (8x8, is_slippery=True)",
                    verbose=verbose,
                )
            )

    return summary_rows


def run_wp42_decay_and_failures(config: Mapping[str, Any], logs_dir: Path = LOGS_DIR, verbose: bool = True,) -> list[dict[str, Any]]:
    """WP4.2: Thử nghiệm các mức epsilon_decay (Câu 3) và case lỗi tham số (Câu 5)."""
    env_cfg = config.get("environment", {})
    exp_cfg = config.get("experiments", {})
    eval_cfg = config.get("evaluation", {})
    base_params = extract_train_params(config)

    map_name = str(env_cfg.get("map_name", "4x4"))
    is_slippery = True
    eval_episodes = int(eval_cfg.get("eval_episodes", 1000))
    decay_values = exp_cfg.get("epsilon_decay_values", [0.99, 0.999, 0.9995])

    summary_rows: list[dict[str, Any]] = []

    # 1. So sánh 3 mức epsilon_decay: nhanh (0.99), vừa (0.999), chậm (0.9995)
    for decay in decay_values:
        params = copy.deepcopy(base_params)
        params["epsilon_decay"] = float(decay)
        filename = f"decay_{decay}.json"
        summary_rows.append(
            _run_single_experiment(
                experiment_name=f"decay_{decay}",
                algorithm="q_learning",
                map_name=map_name,
                is_slippery=is_slippery,
                train_params=params,
                eval_episodes=eval_episodes,
                output_filename=filename,
                logs_dir=logs_dir,
                note=f"WP4.2 thu nghiem epsilon_decay={decay} (Cau 3)",
                verbose=verbose,
            )
        )

    # 2. Case lỗi 1 (Câu 5): Learning rate alpha quá lớn (0.9) -> Q-value dao động mạnh
    high_alpha_params = copy.deepcopy(base_params)
    high_alpha_params["alpha"] = 0.9
    summary_rows.append(
        _run_single_experiment(
            experiment_name="failure_high_alpha",
            algorithm="q_learning",
            map_name=map_name,
            is_slippery=is_slippery,
            train_params=high_alpha_params,
            eval_episodes=eval_episodes,
            output_filename="failure_high_alpha.json",
            logs_dir=logs_dir,
            note="WP4.2 case loi: alpha=0.9 qua lon gay dao dong Q-value (Cau 5)",
            verbose=verbose,
        )
    )

    # 3. Case lỗi 2 (Câu 5): Thiếu số episode huấn luyện (500 ep) -> chưa kịp hội tụ
    low_ep_params = copy.deepcopy(base_params)
    low_ep_params["num_episodes"] = 500
    summary_rows.append(
        _run_single_experiment(
            experiment_name="failure_low_episodes",
            algorithm="q_learning",
            map_name=map_name,
            is_slippery=is_slippery,
            train_params=low_ep_params,
            eval_episodes=eval_episodes,
            output_filename="failure_low_episodes.json",
            logs_dir=logs_dir,
            note="WP4.2 case loi: num_episodes=500 qua it, reward thua chua hoi tu (Cau 5)",
            verbose=verbose,
        )
    )

    # 4. Case lỗi 3 (Câu 3 & Câu 5): epsilon_min quá cao (0.5) -> khám phá mãi, không ổn định
    high_eps_params = copy.deepcopy(base_params)
    high_eps_params["epsilon_min"] = 0.5
    summary_rows.append(
        _run_single_experiment(
            experiment_name="failure_high_epsilon",
            algorithm="q_learning",
            map_name=map_name,
            is_slippery=is_slippery,
            train_params=high_eps_params,
            eval_episodes=eval_episodes,
            output_filename="failure_high_epsilon.json",
            logs_dir=logs_dir,
            note="WP4.2 case loi: epsilon_min=0.5 qua lon, hanh dong ngau nhien nhieu (Cau 3 & 5)",
            verbose=verbose,
        )
    )

    return summary_rows


def run_all_experiments(config_path: str | Path | None = None, logs_dir: Path = LOGS_DIR, include_8x8: bool = False, verbose: bool = True,) -> list[dict[str, Any]]:
    """Chạy toàn bộ thực nghiệm WP4.1 & WP4.2 và xuất bảng tổng hợp experiment_summary.csv."""
    config = load_config(config_path)
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=== WP4.1: So sánh Q-Learning vs SARSA (is_slippery=True) ===")
    rows_wp41 = run_wp41_comparison(config=config, logs_dir=logs_dir, include_8x8=include_8x8, verbose=verbose,)

    if verbose:
        print("\n=== WP4.2: Thử nghiệm epsilon_decay & Case lỗi tham số ===")
    rows_wp42 = run_wp42_decay_and_failures(config=config, logs_dir=logs_dir, verbose=verbose,)

    all_rows = rows_wp41 + rows_wp42
    summary_path = save_summary_csv(all_rows, logs_dir / "experiment_summary.csv")

    if verbose:
        print(f"\nĐã lưu bảng tổng hợp thực nghiệm tại: {summary_path}")
    return all_rows

if __name__ == "__main__":
    run_all_experiments(verbose=True)