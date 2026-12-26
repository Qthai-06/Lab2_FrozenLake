from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import (
    ACTION_ARROWS,
    FIGURES_DIR,
    LOGS_DIR,
    MOCK_LOGS_DIR,
    load_train_result_json,
    moving_average,
)

FROZENLAKE_4X4_DESC = [
    "SFFF",
    "FHFH",
    "FFFH",
    "HFFG",
]


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file log: {path}")
    return load_train_result_json(path)


def _extract_series(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_table = np.asarray(data["Q"], dtype=float)
    rewards = np.asarray(data["rewards"], dtype=float)
    epsilons = np.asarray(data.get("epsilons", []), dtype=float)
    return q_table, rewards, epsilons


def plot_learning_curve_comparison(
    q_data: dict[str, Any],
    sarsa_data: dict[str, Any],
    save_path: Path,
    window: int = 200,
) -> Path:
    _, q_rewards, _ = _extract_series(q_data)
    _, sarsa_rewards, _ = _extract_series(sarsa_data)

    w = min(window, max(1, len(q_rewards) // 10), max(1, len(sarsa_rewards) // 10))
    q_ma = moving_average(q_rewards, window=w)
    sarsa_ma = moving_average(sarsa_rewards, window=w)

    x_q = np.arange(w - 1, w - 1 + len(q_ma))
    x_s = np.arange(w - 1, w - 1 + len(sarsa_ma))

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    ax.plot(x_q, q_ma, label=f"Q-Learning (MA{w})", color="#1f77b4", linewidth=2.0)
    ax.plot(x_s, sarsa_ma, label=f"SARSA (MA{w})", color="#ff7f0e", linewidth=2.0)

    q_tail = float(np.mean(q_rewards[-1000:])) if len(q_rewards) >= 1000 else float(np.mean(q_rewards))
    s_tail = float(np.mean(sarsa_rewards[-1000:])) if len(sarsa_rewards) >= 1000 else float(np.mean(sarsa_rewards))
    ax.text(
        0.02,
        0.95,
        f"Train Win Rate (1000 ep cuối):\n• Q-Learning: {q_tail:.3f}\n• SARSA: {s_tail:.3f}",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
    )

    ax.set_title("Learning Curve Comparison: Q-Learning vs SARSA (FrozenLake 4x4, is_slippery=True)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel(f"Success Rate (Moving Average, window={w})", fontsize=11)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_epsilon_decay_comparison(
    decay_logs: dict[str, dict[str, Any]],
    save_path: Path,
    window: int = 200,
) -> Path:
    colors = {
        "0.99": "#d62728",
        "0.999": "#2ca02c",
        "0.9995": "#1f77b4",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    for label, data in decay_logs.items():
        _, rewards, epsilons = _extract_series(data)
        w = min(window, max(1, len(rewards) // 10))
        ma = moving_average(rewards, window=w)
        x_ma = np.arange(w - 1, w - 1 + len(ma))
        color = colors.get(label, None)

        axes[0].plot(x_ma, ma, label=f"decay = {label} (MA{w})", color=color, linewidth=2.0)

        if len(epsilons) > 0:
            axes[1].plot(np.arange(len(epsilons)), epsilons, label=f"decay = {label}", color=color, linewidth=2.0)

    axes[0].set_title("Learning Curve theo Epsilon Decay", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Episode", fontsize=10.5)
    axes[0].set_ylabel("Success Rate (Moving Average)", fontsize=10.5)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(loc="best", frameon=True)

    axes[1].set_title("Lịch sử suy giảm Epsilon (ε) theo Episode", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Episode", fontsize=10.5)
    axes[1].set_ylabel("Epsilon (ε)", fontsize=10.5)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(loc="best", frameon=True)

    fig.suptitle("Ảnh hưởng của tốc độ Epsilon Decay đến Exploration vs Exploitation", fontsize=13, fontweight="bold", y=1.02)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_failure_cases_diagnostics(
    baseline_data: dict[str, Any],
    failure_logs: dict[str, dict[str, Any]],
    save_path: Path,
    window: int = 100,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=150)

    all_cases: dict[str, dict[str, Any]] = {"Baseline (Q-Learning)": baseline_data}
    all_cases.update(failure_logs)

    palette = ["#1f77b4", "#d62728", "#9467bd", "#8c564b"]
    case_names: list[str] = []
    last1000_win_rates: list[float] = []
    ma_stds: list[float] = []

    for idx, (name, data) in enumerate(all_cases.items()):
        _, rewards, _ = _extract_series(data)
        w = min(window, max(1, len(rewards) // 5))
        ma = moving_average(rewards, window=w)
        x_ma = np.arange(w - 1, w - 1 + len(ma))
        color = palette[idx % len(palette)]

        linestyle = "-" if idx == 0 else "--"
        axes[0].plot(x_ma, ma, label=f"{name} (n={len(rewards)})", color=color, linewidth=1.9, linestyle=linestyle)

        tail = rewards[-1000:] if len(rewards) >= 1000 else rewards
        last1000_win_rates.append(float(np.mean(tail)))
        tail_ma = ma[-1000:] if len(ma) >= 1000 else ma
        ma_stds.append(float(np.std(tail_ma)))
        case_names.append(name.replace(" ", "\n"))

    axes[0].set_title(f"Training Learning Curve (MA{window}): Baseline vs Failure Cases", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Episode", fontsize=10.5)
    axes[0].set_ylabel("Success Rate (Moving Average)", fontsize=10.5)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(loc="upper right", fontsize=8.8, frameon=True)

    x_pos = np.arange(len(case_names))
    bar_width = 0.38
    bars1 = axes[1].bar(x_pos - bar_width / 2, last1000_win_rates, width=bar_width, label="Train Last-1000 Win Rate", color="#2ca02c")
    bars2 = axes[1].bar(x_pos + bar_width / 2, ma_stds, width=bar_width, label="Độ dao động std(MA100)", color="#ff7f0e")

    for bar in bars1:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    for bar in bars2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)

    axes[1].set_title("Chỉ số chẩn đoán trong lúc Train (Win Rate cuối & Độ dao động)", fontsize=11.5, fontweight="bold")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(case_names, fontsize=9)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle("Chẩn đoán các trường hợp lỗi siêu tham số (Failure Cases Diagnostics)", fontsize=13, fontweight="bold", y=1.02)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _draw_single_q_heatmap(ax: plt.Axes, q_table: np.ndarray, title: str, grid_desc: list[str] | None = None) -> Any:
    n_states = q_table.shape[0]
    side = int(round(np.sqrt(n_states)))
    max_q = np.max(q_table, axis=1).reshape((side, side))
    best_actions = np.argmax(q_table, axis=1).reshape((side, side))

    im = ax.imshow(max_q, cmap="YlGnBu", vmin=0.0, vmax=max(1.0, float(np.max(max_q))))

    for r in range(side):
        for c in range(side):
            val = max_q[r, c]
            cell_type = grid_desc[r][c] if (grid_desc and side == len(grid_desc)) else "F"
            text_color = "white" if val > 0.55 else "black"

            if cell_type == "H":
                label = "H\n(Hole)"
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=True, color="#e0e0e0", alpha=0.85))
                text_color = "#b71c1c"
            elif cell_type == "G":
                label = "G\n(Goal)"
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#2e7d32", linewidth=2.5))
                text_color = "#1b5e20"
            else:
                arrow = ACTION_ARROWS.get(int(best_actions[r, c]), "?")
                prefix = "S " if cell_type == "S" else ""
                label = f"{prefix}{arrow}\n{val:.2f}"

            ax.text(c, r, label, ha="center", va="center", color=text_color, fontsize=10, fontweight="bold")

    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xticks(np.arange(side))
    ax.set_yticks(np.arange(side))
    ax.set_xticks(np.arange(-0.5, side, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, side, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    return im


def plot_q_table_heatmap_policy(
    q_data: dict[str, Any],
    sarsa_data: dict[str, Any],
    save_path: Path,
) -> Path:
    q_table, _, _ = _extract_series(q_data)
    sarsa_table, _, _ = _extract_series(sarsa_data)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=150)
    desc = FROZENLAKE_4X4_DESC if q_table.shape[0] == 16 else None

    im1 = _draw_single_q_heatmap(axes[0], q_table, "Q-Learning: max Q(s,a) & Policy", grid_desc=desc)
    _draw_single_q_heatmap(axes[1], sarsa_table, "SARSA: max Q(s,a) & Policy", grid_desc=desc)

    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.86, pad=0.03)
    cbar.set_label("max Q(s, a)", fontsize=10.5)

    fig.suptitle("Q-Table Heatmap & Optimal Policy Comparison (FrozenLake 4x4, is_slippery=True)", fontsize=12.5, fontweight="bold", y=1.02)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_all_figures(
    logs_dir: Path | None = None,
    figures_dir: Path | None = None,
    use_mock: bool = False,
) -> list[Path]:
    src_dir = Path(logs_dir) if logs_dir is not None else (MOCK_LOGS_DIR if use_mock else LOGS_DIR)
    out_dir = Path(figures_dir) if figures_dir is not None else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = "mock_" if use_mock else ""
    q_file = src_dir / (f"{prefix}q_learning_4x4.json" if use_mock else "q_learning_4x4_slippery.json")
    sarsa_file = src_dir / (f"{prefix}sarsa_4x4.json" if use_mock else "sarsa_4x4_slippery.json")

    q_data = _load_json(q_file)
    sarsa_data = _load_json(sarsa_file)

    generated: list[Path] = []

    generated.append(
        plot_learning_curve_comparison(
            q_data=q_data,
            sarsa_data=sarsa_data,
            save_path=out_dir / "01_learning_curve_comparison.png",
        )
    )

    decay_logs = {
        "0.99": _load_json(src_dir / f"{prefix}decay_0.99.json"),
        "0.999": _load_json(src_dir / f"{prefix}decay_0.999.json"),
        "0.9995": _load_json(src_dir / f"{prefix}decay_0.9995.json"),
    }
    generated.append(
        plot_epsilon_decay_comparison(
            decay_logs=decay_logs,
            save_path=out_dir / "02_epsilon_decay_comparison.png",
        )
    )

    failure_files = {
        "High Alpha (α=0.9)": src_dir / "failure_high_alpha.json",
        "High Epsilon (ε_min=0.5)": src_dir / "failure_high_epsilon.json",
        "Low Episodes": src_dir / "failure_low_episodes.json",
    }
    available_failures = {
        label: _load_json(path) for label, path in failure_files.items() if path.exists()
    }
    if available_failures:
        generated.append(
            plot_failure_cases_diagnostics(
                baseline_data=q_data,
                failure_logs=available_failures,
                save_path=out_dir / "03_failure_cases_diagnostics.png",
            )
        )

    generated.append(
        plot_q_table_heatmap_policy(
            q_data=q_data,
            sarsa_data=sarsa_data,
            save_path=out_dir / "04_q_table_heatmap_policy.png",
        )
    )

    return generated


if __name__ == "__main__":
    paths = generate_all_figures()
    for p in paths:
        print(p)