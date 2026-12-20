# Lab 2: Single-Agent Reinforcement Learning — FrozenLake (Q-Learning & SARSA)

> **Ngày tạo:** 2026-12-16 | **Cập nhật cấu trúc `outputs/`:** 2026-12-20  
> **Trạng thái:** 🚧 Đang thực hiện (In Progress)  
> **Tech Stack:** Python, Gymnasium (`FrozenLake-v1`), NumPy, Matplotlib, PyYAML, Jupyter Notebook

## 1. Mục tiêu (Objectives)

- [ ] Hiểu và biểu diễn bài toán RL rời rạc bằng `Q-table` trên môi trường `FrozenLake-v1` (4×4 và 8×8).
- [ ] Nắm vững chính sách $\varepsilon$-greedy exploration và chiến lược giảm dần $\varepsilon$ (epsilon decay).
- [ ] Cài đặt **Bài 1:** Thuật toán **Q-learning** (Off-policy TD Control) đạt Q-table hội tụ và tỉ lệ thắng tăng dần.
- [ ] Cài đặt **Bài 2:** Thuật toán **SARSA** (On-policy TD Control) theo quy trình 7 bước và đánh giá chính sách sau huấn luyện.
- [ ] Vẽ **learning curve** so sánh Q-learning và SARSA trên cùng biểu đồ khi `is_slippery=True`.
- [ ] Thử nghiệm thay đổi **epsilon decay**, phân tích kết quả và giải thích vì sao SARSA thường "an toàn" hơn Q-learning.
- [ ] Hoàn thành 5 câu hỏi lý thuyết & phân tích ở **Phần C** trong [`outputs/report.md`](outputs/report.md).

## 2. Yêu cầu hệ thống (Prerequisites)

- Python >= 3.10 (khuyến nghị Python 3.11)
- Môi trường ảo `.venv`
- Các thư viện trong `requirements.txt` (`gymnasium`, `numpy`, `matplotlib`, `pyyaml`, `ipykernel`, `pytest`)
- VS Code (có extension Python & Jupyter) hoặc Google Colab

## 3. Cấu trúc thư mục dự án (Chuẩn hóa theo `outputs/` ở gốc)

```text
Lab2_FrozenLake/
├── AGENTS.md                        # Quy ước bắt buộc cho thành viên & AI Agent
├── README.md                        # Tài liệu hướng dẫn chính (file này)
├── main.py                          # Entry point chạy smoke test / full pipeline
├── requirements.txt                 # Thư viện Python cần thiết
├── configs/
│   └── hyperparameters.yaml         # Siêu tham số chuẩn & lưới epsilon_decay
├── docs/
│   ├── Lab2.pdf                     # Đề bài thực hành gốc
│   ├── lab2_description.md          # Đặc tả kiến trúc & thiết kế chi tiết Lab 2
│   └── notes.md                     # Nhật ký thử nghiệm siêu tham số
├── notebooks/                       # Mỗi WP có notebook chạy thử riêng (không sửa đè lên nhau)
│   ├── 01-exploration.ipynb         # WP1.1: Khám phá FrozenLake & Smoke Test
│   ├── 02-q-learning.ipynb          # WP2.1: Chạy thử Bài 1 (gọi từ src/q_learning.py)
│   ├── 03-sarsa.ipynb               # WP3.1: Chạy thử Bài 2 (gọi từ src/sarsa.py)
│   ├── 04-experiments-viz.ipynb     # WP4 & WP5: Chạy thực nghiệm & xem trước biểu đồ
│   └── 05-final-report.ipynb        # WP7.1: Notebook tích hợp nộp bài (Restart & Run All)
├── src/                             # MỌI CODE THUẬT TOÁN & XỬ LÝ LÕI ĐẶT TẠI ĐÂY
│   ├── __init__.py                  # Re-export toàn bộ hàm & hằng đường dẫn outputs/
│   ├── utils.py                     # WP1.1: Đường dẫn outputs/, seed, env, epsilon_greedy, evaluate, moving_avg
│   ├── contract.py                  # WP1.1: build/validate_train_result, JSON/CSV I/O, mock generator
│   ├── q_learning.py                # WP2.1: Hàm train_q_learning(env, config)
│   ├── sarsa.py                     # WP3.1: Hàm train_sarsa(env, config)
│   ├── experiments.py               # WP4:   Chạy thực nghiệm -> lưu vào outputs/logs/
│   └── visualize.py                 # WP5:   Vẽ biểu đồ & Heatmap -> lưu vào outputs/figures/
├── tests/                           # Bộ kiểm thử đơn vị pytest
│   └── test_utils.py                # WP1.1: 12 unit tests nền tảng
└── outputs/                         # TOÀN BỘ KẾT QUẢ CHẠY RA ĐỀU NẰM TẠI ĐÂY
    ├── logs/                        # WP4: Log JSON & experiment_summary.csv
    │   └── mock/                    # WP1.1: Bộ log mẫu sẵn cho WP5 vẽ thử trước
    ├── figures/                     # WP5: Toàn bộ ảnh biểu đồ PNG (01_...png -> 04_...png)
    └── report.md                    # WP6: Báo cáo trả lời 5 câu hỏi Phần C
```

## 4. Hướng dẫn thiết lập & Chạy thử (Setup & Usage)

```powershell
# 1. Clone repo và tạo/kích hoạt môi trường ảo
git clone https://github.com/Qthai-06/Lab2_FrozenLake.git
cd Lab2_FrozenLake
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Chạy kiểm thử đơn vị & smoke test entry point
pytest -v
python main.py --smoke-test

# 3. Khi nhóm đã ghép đủ WP2–WP5, chạy trọn bộ pipeline ra outputs/
python main.py
```

## 5. Hướng dẫn phối hợp Nhóm 3 theo từng WP (Code ở đâu? Output rơi vào đâu?)

> **Quan trọng khi dùng AI Coding Agent:** Trước khi bắt đầu code, hãy bảo Agent của bạn đọc **[`AGENTS.md`](AGENTS.md)** và **[`docs/lab2_description.md`](docs/lab2_description.md)** để nắm rõ danh sách file khóa, quy tắc chống xung đột Git và 5 lưu ý tránh bug RL.

### 5.1. Bản đồ Code & Output theo từng thành viên

| Mã WP | Phụ trách | Viết code chính ở đâu? | Chạy thử / Demo ở đâu? | Kết quả đầu ra (Output) rơi vào đâu? |
| :--- | :--- | :--- | :--- | :--- |
| **WP1.1** | Lê Quốc Thái | `src/utils.py`, `src/contract.py`, `main.py` | `notebooks/01-exploration.ipynb`, `tests/test_utils.py` | `outputs/logs/mock/*.json`, `outputs/logs/mock/mock_summary.csv` |
| **WP2.1** | Lê Minh Tân | `src/q_learning.py` (`train_q_learning`) | `notebooks/02-q-learning.ipynb`, `tests/test_q_learning.py` | Trả về `dict` chuẩn `build_train_result(...)` cho `WP4` gọi |
| **WP3.1** | Lưu Nhựt Tân | `src/sarsa.py` (`train_sarsa`) | `notebooks/03-sarsa.ipynb`, `tests/test_sarsa.py` | Trả về `dict` chuẩn `build_train_result(...)` cho `WP4` gọi |
| **WP4.1–4.2** | Nguyễn Vĩnh Phú | `src/experiments.py` (`run_all_experiments`) | `notebooks/04-experiments-viz.ipynb` | `outputs/logs/*.json` & `outputs/logs/experiment_summary.csv` |
| **WP5.1–5.2** | Nguyễn Văn Khải | `src/visualize.py` (`generate_all_figures`) | `notebooks/04-experiments-viz.ipynb` | `outputs/figures/01_...png` → `04_...png` |
| **WP6.1–6.2** | Võ Thế Đại | *(Viết phân tích)* | — | `outputs/report.md` (5 Câu Phần C) & `docs/notes.md` |
| **WP7.1** | Lê Minh Tân *(phối hợp Nhựt Tân)* | `main.py` | `notebooks/05-final-report.ipynb` | Notebook nộp bài chạy `Restart & Run All` sạch không lỗi |

> **Chú ý cho WP2.1 & WP3.1:** Logic thuật toán viết thành hàm trong **`src/q_learning.py`** / **`src/sarsa.py`** (KHÔNG giấu hàm trong notebook). Các notebook `02-q-learning.ipynb`, `03-sarsa.ipynb` chỉ dùng để `import` hàm từ `src/` ra chạy kiểm chứng và in kết quả!

### 5.2. Chuẩn đọc cấu hình, đường dẫn & Schema `dict` trả về

1. **Import đường dẫn đầu ra có sẵn (không cần hardcode chuỗi đường dẫn):**
   ```python
   from src import LOGS_DIR, MOCK_LOGS_DIR, FIGURES_DIR, REPORT_PATH
   ```
2. **Đọc tham số thống nhất (tránh `KeyError`):**
   ```python
   from src import extract_train_params, build_train_result
   params = extract_train_params(config)  # Nhận được cả config YAML đầy đủ lẫn dict phẳng
   ```
3. **Đóng gói kết quả trả về (tự động kiểm tra hợp lệ):**
   ```python
   return build_train_result(
       Q=Q,                    # np.ndarray shape (n_states, 4)
       rewards=rewards,        # list[float]: 0.0 hoặc 1.0 theo từng episode
       outcomes=outcomes,      # list[str]: "win" | "hole" | "truncated" (từ classify_outcome)
       epsilons=epsilons,      # list[float]: lịch sử epsilon mỗi episode
       steps=steps,            # list[int]: số bước mỗi episode
       algorithm="q_learning", # hoặc "sarsa"
       config=params,
   )
   ```

### 5.3. Quy ước đặt tên file giữa WP4 (Vĩnh Phú) và WP5 (Văn Khải)

Các file mẫu trong `outputs/logs/mock/` (`MOCK_LOGS_DIR`) có cấu trúc **giống hệt** file thật mà `WP4` sẽ lưu vào `outputs/logs/` (`LOGS_DIR`):

| Mục đích | File Mock sẵn có (`outputs/logs/mock/`) | File Thật WP4 xuất ra (`outputs/logs/`) | Biểu đồ WP5 xuất ra (`outputs/figures/`) |
| :--- | :--- | :--- | :--- |
| So sánh Q-Learning (`is_slippery=True`) | `mock_q_learning_4x4.json` | `q_learning_4x4_slippery.json` | `01_learning_curve_comparison.png` & `04_q_table_heatmap_policy.png` |
| So sánh SARSA (`is_slippery=True`) | `mock_sarsa_4x4.json` | `sarsa_4x4_slippery.json` | *(chung hình `01_...` và `04_...` ở trên)* |
| Thử nghiệm 3 mức `epsilon_decay` | `mock_decay_0.99.json`, `0.999`, `0.9995` | `decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json` | `02_epsilon_decay_comparison.png` |
| Case lỗi & Bảng tổng hợp đánh giá | `mock_summary.csv` | `experiment_summary.csv` | `03_failure_cases_diagnostics.png` |

### 5.4. 3 quy tắc kỹ thuật bắt buộc (tránh bug sai bản chất RL)
1. **Không reset cùng một `seed` ở mọi episode:** Chỉ truyền seed ở episode đầu tiên `s, _ = env.reset(seed=params["seed"] if ep == 0 else None)`, các episode sau gọi `env.reset()`.
2. **Xử lý đúng trạng thái kết thúc (`terminated` vs `truncated`):** Khi `terminated == True` (tới đích hoặc rơi hố), mục tiêu TD **chỉ bằng `r`**. Nếu chỉ `truncated == True` (hết giới hạn bước), vẫn giữ bootstrap bình thường.
3. **Tách bạch 3 kết cục:** Dùng `classify_outcome(reward, terminated, truncated)` để không gộp nhầm `"truncated"` vào `"hole"`.

## 6. Kết quả & Ghi chú (Results & Learnings)

- Xem kiến trúc chi tiết tại [`docs/lab2_description.md`](docs/lab2_description.md).
- Ghi nhật ký siêu tham số & quá trình debug vào [`docs/notes.md`](docs/notes.md).
- Hoàn thiện báo cáo trả lời 5 câu hỏi Phần C tại [`outputs/report.md`](outputs/report.md).
