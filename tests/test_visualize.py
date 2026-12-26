from pathlib import Path

from src import LOGS_DIR, MOCK_LOGS_DIR
from src.visualize import generate_all_figures


def test_generate_figures_from_mock(tmp_path: Path) -> None:
    paths = generate_all_figures(logs_dir=MOCK_LOGS_DIR, figures_dir=tmp_path, use_mock=True)
    assert len(paths) >= 3
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 0


def test_generate_figures_from_real_logs(tmp_path: Path) -> None:
    expected_files = {
        "01_learning_curve_comparison.png",
        "02_epsilon_decay_comparison.png",
        "03_failure_cases_diagnostics.png",
        "04_q_table_heatmap_policy.png",
    }
    paths = generate_all_figures(logs_dir=LOGS_DIR, figures_dir=tmp_path, use_mock=False)
    generated_names = {p.name for p in paths}

    assert expected_files.issubset(generated_names)
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 0