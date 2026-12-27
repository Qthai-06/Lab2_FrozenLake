"""Unit tests cho pipeline thực nghiệm WP4.1 & WP4.2 (Nguyễn Vĩnh Phú — src/experiments.py)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import load_train_result_json, validate_train_result  # noqa: E402
from src.experiments import run_all_experiments  # noqa: E402


EXPECTED_LOGS = (
    "q_learning_4x4_slippery.json",
    "sarsa_4x4_slippery.json",
    "decay_0.99.json",
    "decay_0.999.json",
    "decay_0.9995.json",
    "failure_high_alpha.json",
    "failure_low_episodes.json",
    "failure_high_epsilon.json",
)


def test_run_all_experiments_outputs_valid_logs_and_summary(tmp_path: Path) -> None:
    """Chạy nhanh toàn bộ WP4 trên thư mục tạm để xác minh schema JSON & bất biến CSV."""
    fast_cfg = {
        "environment": {
            "env_id": "FrozenLake-v1",
            "map_name": "4x4",
            "is_slippery": True,
            "seed": 42,
        },
        "training": {
            "num_episodes": 60,
            "max_steps_per_episode": 50,
            "alpha": 0.1,
            "gamma": 0.99,
            "epsilon_start": 1.0,
            "epsilon_min": 0.01,
            "epsilon_decay": 0.9995,
        },
        "experiments": {
            "epsilon_decay_values": [0.99, 0.999, 0.9995],
        },
        "evaluation": {
            "eval_episodes": 20,
            "moving_avg_window": 10,
        },
    }

    cfg_path = tmp_path / "fast_hyperparameters.yaml"
    cfg_path.write_text(yaml.safe_dump(fast_cfg), encoding="utf-8")

    logs_dir = tmp_path / "logs"
    rows = run_all_experiments(
        config_path=cfg_path,
        logs_dir=logs_dir,
        include_8x8=False,
        verbose=False,
    )

    assert len(rows) == len(EXPECTED_LOGS)

    # 1. Kiểm tra đủ các file JSON và chuẩn schema nhóm
    for fname in EXPECTED_LOGS:
        json_path = logs_dir / fname
        assert json_path.exists(), f"Thiếu file log bắt buộc: {fname}"
        loaded = load_train_result_json(json_path)
        assert validate_train_result(loaded, n_states=16, n_actions=4)
        assert loaded["config"].get("is_mock") is False

    # 2. Kiểm tra file experiment_summary.csv và bất biến win + hole + timeout == 1.0
    summary_path = logs_dir / "experiment_summary.csv"
    assert summary_path.exists()
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))

    assert len(csv_rows) == len(EXPECTED_LOGS)
    for row in csv_rows:
        total_rate = (
            float(row["win_rate"])
            + float(row["hole_rate"])
            + float(row["timeout_rate"])
        )
        assert total_rate == pytest.approx(1.0, abs=1e-3)
        assert 0.0 <= float(row["train_last1000_win_rate"]) <= 1.0
        assert float(row["train_ma100_std"]) >= 0.0
        assert row["is_mock"] == "False"