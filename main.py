"""Entry point chạy toàn bộ pipeline Lab 2 — FrozenLake (Q-Learning & SARSA).

Cách dùng:
    python main.py --smoke-test   # Kiểm tra nhanh nền tảng WP1.1 & đường dẫn outputs/
    python main.py                # Chạy trọn bộ thực nghiệm (WP4) & vẽ biểu đồ (WP5) khi đã hoàn thiện
"""

from __future__ import annotations

import argparse
import importlib
import sys

from src import (
    FIGURES_DIR,
    LOGS_DIR,
    MOCK_LOGS_DIR,
    OUTPUTS_DIR,
    REPORT_PATH,
    load_config,
    load_train_result_json,
    make_env,
    validate_train_result,
)


def run_smoke_test() -> int:
    """Kiểm tra cấu hình, môi trường FrozenLake-v1 và bộ mock logs trong outputs/logs/mock/."""
    config = load_config()
    env_cfg = config["environment"]
    env = make_env(
        map_name=env_cfg["map_name"],
        is_slippery=env_cfg["is_slippery"],
        seed=env_cfg["seed"],
    )
    try:
        obs, _ = env.reset(seed=env_cfg["seed"])
        step_out = env.step(0)
        assert len(step_out) == 5, "Gymnasium API phải trả về 5 phần tử"
    finally:
        env.close()

    mock_files = (
        "mock_q_learning_4x4.json",
        "mock_sarsa_4x4.json",
        "mock_decay_0.99.json",
        "mock_decay_0.999.json",
        "mock_decay_0.9995.json",
    )
    for fname in mock_files:
        res = load_train_result_json(MOCK_LOGS_DIR / fname)
        validate_train_result(res, n_states=16, n_actions=4)

    print("WP1.1 Smoke Test PASS!")
    print(f"  Initial state: {obs}")
    print(f"  Outputs dir  : {OUTPUTS_DIR}")
    print(f"  Logs dir     : {LOGS_DIR}")
    print(f"  Mock logs    : {MOCK_LOGS_DIR} ({len(mock_files)} JSON files validated)")
    print(f"  Figures dir  : {FIGURES_DIR}")
    print(f"  Report path  : {REPORT_PATH}")
    return 0


def run_full_pipeline() -> int:
    """Điều phối chạy lần lượt WP4 (src/experiments.py) và WP5 (src/visualize.py)."""
    missing_modules: list[str] = []
    for mod_name in ("src.q_learning", "src.sarsa", "src.experiments", "src.visualize"):
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError:
            missing_modules.append(mod_name)

    if missing_modules:
        print("Chưa thể chạy full pipeline vì các module sau chưa được ghép vào src/:")
        for mod in missing_modules:
            print(f"  - {mod}")
        print("\nGợi ý: chạy `python main.py --smoke-test` để kiểm tra nền tảng WP1.1.")
        return 1

    experiments_mod = importlib.import_module("src.experiments")
    visualize_mod = importlib.import_module("src.visualize")

    if hasattr(experiments_mod, "run_all_experiments"):
        experiments_mod.run_all_experiments()
    else:
        print("Cảnh báo: src.experiments chưa định nghĩa hàm run_all_experiments().")

    if hasattr(visualize_mod, "generate_all_figures"):
        visualize_mod.generate_all_figures()
    else:
        print("Cảnh báo: src.visualize chưa định nghĩa hàm generate_all_figures().")

    print(f"Hoàn tất pipeline! Kiểm tra kết quả tại:\n  - Logs   : {LOGS_DIR}\n  - Figures: {FIGURES_DIR}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 2 FrozenLake — Pipeline Entry Point")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Chạy kiểm chứng nhanh môi trường WP1.1 và thư mục outputs/",
    )
    args = parser.parse_args()
    if args.smoke_test:
        return run_smoke_test()
    return run_full_pipeline()


if __name__ == "__main__":
    sys.exit(main())
