"""Entry point chạy toàn bộ pipeline Lab 2 — FrozenLake (Q-Learning & SARSA).

Cách dùng:
    python main.py --smoke-test   # Kiểm tra nhanh cấu hình, môi trường & đường dẫn outputs/
    python main.py                # Chạy trọn bộ thực nghiệm & vẽ 4 biểu đồ ra outputs/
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

    print("Smoke Test PASS!")
    print(f"  Initial state: {obs}")
    print(f"  Outputs dir  : {OUTPUTS_DIR}")
    print(f"  Logs dir     : {LOGS_DIR}")
    print(f"  Mock logs    : {MOCK_LOGS_DIR} ({len(mock_files)} JSON files validated)")
    print(f"  Figures dir  : {FIGURES_DIR}")
    print(f"  Report path  : {REPORT_PATH}")
    return 0


def run_full_pipeline() -> int:
    """Điều phối chạy lần lượt thực nghiệm (src/experiments.py) và trực quan hóa (src/visualize.py)."""
    missing_modules: list[str] = []
    missing_deps: list[tuple[str, str]] = []
    for mod_name in ("src.q_learning", "src.sarsa", "src.experiments", "src.visualize"):
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name:
                missing_modules.append(mod_name)
            else:
                missing_deps.append((mod_name, exc.name or str(exc)))

    if missing_modules:
        print("Chưa thể chạy full pipeline vì các module sau chưa có trong src/:")
        for mod in missing_modules:
            print(f"  - {mod}")
        print("\nGợi ý: chạy `python main.py --smoke-test` để kiểm tra cấu hình và môi trường.")
        return 1

    if missing_deps:
        print("Chưa thể chạy full pipeline vì thiếu thư viện phụ thuộc:")
        for mod, dep in missing_deps:
            print(f"  - {dep} (khi nạp {mod})")
        print("\nGợi ý: cài đặt lại bằng `pip install -r requirements.txt`.")
        return 1

    experiments_mod = importlib.import_module("src.experiments")
    visualize_mod = importlib.import_module("src.visualize")

    if not hasattr(experiments_mod, "run_all_experiments"):
        print("Lỗi: src.experiments chưa định nghĩa hàm run_all_experiments().")
        return 1
    if not hasattr(visualize_mod, "generate_all_figures"):
        print("Lỗi: src.visualize chưa định nghĩa hàm generate_all_figures().")
        return 1

    experiments_mod.run_all_experiments()
    visualize_mod.generate_all_figures()

    print(f"Hoàn tất pipeline! Kiểm tra kết quả tại:\n  - Logs   : {LOGS_DIR}\n  - Figures: {FIGURES_DIR}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 2 FrozenLake — Pipeline Entry Point")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Chạy kiểm chứng nhanh cấu hình, môi trường và thư mục outputs/",
    )
    args = parser.parse_args()
    if args.smoke_test:
        return run_smoke_test()
    return run_full_pipeline()


if __name__ == "__main__":
    sys.exit(main())
