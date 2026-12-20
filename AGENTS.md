# AGENTS.md — Quy ước Kỹ thuật & Handoff từ WP1.1 (Nhóm 3 — Lab 2 FrozenLake)

Tài liệu này dành cho **các thành viên Nhóm 3** và **AI Coding Agents** (Antigravity, Cursor, Copilot, Claude Code...) khi triển khai các gói công việc tiếp theo (`WP2.1` → `WP7.3`). Mọi Agent **BẮT BUỘC** đọc kỹ và tuân thủ các quy tắc dưới đây để tránh xung đột Git (`merge conflict`), nhầm lẫn đường dẫn đầu ra và sai lệch chuẩn dữ liệu.

---

## 1. Vùng khóa — Không tự ý chỉnh sửa (Do-Not-Touch Files)

Các tệp nền tảng thuộc `WP1.1` đã được kiểm thử chuẩn hóa (`12/12` unit tests). **Không tự ý sửa, đổi tên hàm hay ghi đè** các tệp sau (nếu thực sự cần mở rộng, phải trao đổi với Leader — Lê Quốc Thái):

- `src/utils.py`
- `src/contract.py`
- `src/__init__.py` *(chỉ bổ sung re-export khi ghép bài ở `WP7.1` nếu cần)*
- `src/q_learning.py` *(đã hoàn thiện & merge từ `WP2.1` — `win_rate == 1.0` trên bản đồ không trơn; `WP3.1` tham khảo làm mẫu chuẩn, `WP4` import trực tiếp)*
- `tests/test_utils.py`
- `configs/hyperparameters.yaml`
- `outputs/logs/mock/*`

---

## 2. Phân quyền sở hữu file & Thư mục đầu ra theo từng WP (Chống Git Merge Conflict)

Quy tắc vàng: **Code thuật toán luôn đặt trong `src/*.py`; mỗi WP có notebook chạy thử riêng trong `notebooks/`; TOÀN BỘ sản phẩm đầu ra (log, hình ảnh, báo cáo) đều rơi vào thư mục gốc `outputs/`!**

| Mã WP | Thành viên | Tệp Code & Notebook được phép tạo/sửa | Đầu ra (Output) lưu tại đâu? | Lưu ý chống xung đột |
| :--- | :--- | :--- | :--- | :--- |
| **WP2.1** | Lê Minh Tân | `src/q_learning.py`, `tests/test_q_learning.py`, `notebooks/02-q-learning.ipynb` | ✅ Đã xong (`src/q_learning.py`, `notebooks/02-q-learning.ipynb`) | Logic đặt ở `src/q_learning.py`; có thể bổ sung thêm `tests/test_q_learning.py` nếu cần. |
| **WP3.1** | Lưu Nhựt Tân | `src/sarsa.py`, `tests/test_sarsa.py`, `notebooks/03-sarsa.ipynb` | Hàm `train_sarsa(env, config) -> dict` | Tham khảo mẫu `src/q_learning.py`; **không** viết hàm vào `01-exploration.ipynb`. |
| **WP4.1–4.2** | Nguyễn Vĩnh Phú | `src/experiments.py`, `notebooks/04-experiments-viz.ipynb` *(phần chạy log)* | `outputs/logs/*.json`, `outputs/logs/experiment_summary.csv` | Import `LOGS_DIR` từ `src`; **không** sửa tệp trong `outputs/logs/mock/`. |
| **WP5.1–5.2** | Nguyễn Văn Khải | `src/visualize.py`, `notebooks/04-experiments-viz.ipynb` *(phần vẽ)* | `outputs/figures/01_...png` → `04_...png` | Import `MOCK_LOGS_DIR` / `LOGS_DIR` / `FIGURES_DIR` từ `src`. Lúc chờ `WP4` đọc từ `MOCK_LOGS_DIR`, khi có log thật đổi sang `LOGS_DIR`. |
| **WP6.1–6.2** | Võ Thế Đại | `outputs/report.md`, `docs/notes.md` | `outputs/report.md` (5 Câu Phần C) | Gắn dẫn chứng số liệu từ `outputs/logs/experiment_summary.csv` và hình từ `outputs/figures/`. |
| **WP7.1** | Lê Minh Tân *(phối hợp Nhựt Tân)* | `notebooks/05-final-report.ipynb`, `main.py` | Notebook tổng hợp chạy `Restart & Run All` sạch + `python main.py` | Ghép toàn bộ lời gọi từ `src/` vào `05-final-report.ipynb`; không phá `01-exploration.ipynb`. |

---

## 3. Các hàm & Hằng số đã có sẵn (Tái sử dụng 100%, không viết lại)

Agent của các thành viên **phải import trực tiếp từ gói `src`**, tuyệt đối không tự viết lại hàm `epsilon_greedy`, `evaluate_policy`, `moving_average` hay tự hardcode chuỗi đường dẫn:

```python
from src import (
    # Hằng số đường dẫn tập trung (trỏ thẳng vào outputs/)
    PROJECT_ROOT,            # Thư mục gốc repo
    OUTPUTS_DIR,             # <root>/outputs
    LOGS_DIR,                # <root>/outputs/logs          (nơi WP4 lưu JSON/CSV thật)
    MOCK_LOGS_DIR,           # <root>/outputs/logs/mock     (nơi WP5 đọc dữ liệu mẫu trước)
    FIGURES_DIR,             # <root>/outputs/figures       (nơi WP5 lưu ảnh PNG)
    REPORT_PATH,             # <root>/outputs/report.md     (nơi WP6 viết báo cáo Phần C)

    # Hằng số bài toán FrozenLake
    ACTION_ARROWS,           # {0: "←", 1: "↓", 2: "→", 3: "↑"} -> dùng vẽ mũi tên Heatmap ở WP5.2
    ACTION_NAMES,            # {0: "LEFT", 1: "DOWN", 2: "RIGHT", 3: "UP"}
    VALID_OUTCOMES,          # ("win", "hole", "truncated")

    # Hàm tiện ích lõi (src/utils.py)
    load_config,             # Đọc configs/hyperparameters.yaml
    extract_train_params,    # Chuẩn hóa dict tham số (chống KeyError giữa dict lồng và dict phẳng)
    set_seed,                # Cố định random + numpy + env spaces và trả về np.random.Generator
    make_env,                # Tạo FrozenLake-v1 chuẩn (4x4 hoặc 8x8, is_slippery=True/False)
    classify_outcome,        # Phân loại bước cuối: "win" | "hole" | "truncated" | "ongoing"
    greedy_action,           # Chọn argmax Q (hỗ trợ tie_break="first" hoặc "random")
    epsilon_greedy,          # Chọn hành động ε-greedy có random tie-breaking chính xác (== np.max)
    evaluate_policy,         # Đánh giá với ε=0 -> trả về win_rate, hole_rate, timeout_rate, avg_steps, avg_reward
    moving_average,          # Trung bình trượt O(N), mặc định mode="same_length" giữ nguyên độ dài N

    # Hợp đồng dữ liệu & I/O (src/contract.py)
    build_train_result,      # Đóng gói & tự động validate kết quả trả về của thuật toán
    validate_train_result,   # Kiểm tra dict kết quả có đúng schema nhóm không
    save_train_result_json,  # Lưu kết quả ra JSON (chuyển Q sang list)
    load_train_result_json,  # Đọc JSON kết quả (khôi phục Q về np.ndarray float)
    save_episodes_csv,       # Xuất log từng episode ra CSV
    save_summary_csv,        # Xuất bảng tổng hợp nhiều cấu hình ra CSV
)
```

### Chữ ký hàm bắt buộc cho `WP2.1`, `WP3.1`, `WP4`, `WP5`

- **`src/q_learning.py` (`WP2.1`):**
  ```python
  def train_q_learning(env, config) -> dict:
      params = extract_train_params(config)
      ...
      return build_train_result(
          Q=Q, rewards=rewards, outcomes=outcomes, epsilons=epsilons,
          steps=steps, algorithm="q_learning", config=params,
      )
  ```
- **`src/sarsa.py` (`WP3.1`):**
  ```python
  def train_sarsa(env, config) -> dict:
      params = extract_train_params(config)
      ...
      return build_train_result(
          Q=Q, rewards=rewards, outcomes=outcomes, epsilons=epsilons,
          steps=steps, algorithm="sarsa", config=params,
      )
  ```
- **`src/experiments.py` (`WP4`):** cung cấp hàm `run_all_experiments()` xuất file vào `LOGS_DIR` (`outputs/logs/`).
- **`src/visualize.py` (`WP5`):** cung cấp hàm `generate_all_figures(logs_dir=LOGS_DIR)` xuất ảnh PNG vào `FIGURES_DIR` (`outputs/figures/`).

### Quy ước đặt tên file xuất ra giữa `WP4` và `WP5`

| Nội dung thực nghiệm | File Mock sẵn có (`outputs/logs/mock/`) | File Thật `WP4` lưu (`outputs/logs/`) | Hình `WP5` lưu (`outputs/figures/`) |
| :--- | :--- | :--- | :--- |
| Q-Learning (`4x4`, `is_slippery=True`) | `mock_q_learning_4x4.json` | `q_learning_4x4_slippery.json` | `01_learning_curve_comparison.png` & `04_q_table_heatmap_policy.png` |
| SARSA (`4x4`, `is_slippery=True`) | `mock_sarsa_4x4.json` | `sarsa_4x4_slippery.json` | *(chung hình `01_...` và `04_...`)* |
| So sánh 3 mức `epsilon_decay` | `mock_decay_0.99.json`, `0.999`, `0.9995` | `decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json` | `02_epsilon_decay_comparison.png` |
| Case lỗi & Bảng tổng hợp kết quả | `mock_summary.csv` | `experiment_summary.csv` | `03_failure_cases_diagnostics.png` |

---

## 4. 5 "Bẫy" Kỹ thuật & RL Bắt buộc Agent phải tránh

1. **Cấm truyền cùng 1 `seed` cố định vào `env.reset(seed=...)` ở mọi episode:**
   - **Đúng:** `state, _ = env.reset(seed=params["seed"] if ep == 0 else None)` (chỉ gieo seed ở `ep == 0`, các episode sau để PRNG của Gymnasium tự tiến tiếp).
   - **Sai:** `env.reset(seed=params["seed"])` ở mọi vòng lặp $\rightarrow$ làm cả 10.000 episode lặp lại đúng 1 quỹ đạo ngẫu nhiên y hệt nhau!
2. **Xử lý đúng `terminated` vs `truncated` trong mục tiêu TD:**
   - Khi `terminated == True` (chạm `GOAL` hoặc rơi xuống `HOLE`), giá trị tương lai bằng `0` $\rightarrow$ `td_target = r`.
   - Khi `terminated == False` (kể cả khi `truncated == True` do chạm giới hạn 100 bước), **vẫn phải giữ thành phần bootstrap** `r + gamma * ...`.
3. **Tránh lỗi `UnboundLocalError` trong SARSA (`WP3.1`):**
   - Phải rẽ nhánh tường minh trước khi cập nhật:
     ```python
     if terminated:
         td_target = float(reward)
         next_action = 0  # không dùng tiếp vì vòng lặp kết thúc ngay
     else:
         next_action = epsilon_greedy(Q, int(next_state), epsilon, env=env, rng=rng)
         td_target = float(reward) + gamma * Q[int(next_state), next_action]
     Q[int(state), action] += alpha * (td_target - Q[int(state), action])
     state, action = next_state, next_action
     ```
4. **Không gộp chung "Hết bước" vào "Rơi hố":**
   - Kết thúc mỗi episode, dùng `outcome = classify_outcome(reward, terminated, truncated)` để phân loại chính xác `"win"`, `"hole"`, hoặc `"truncated"`.
5. **Làm mượt Learning Curve không bị lệch trục X (`WP5.1`) & lưu ý thang đo FrozenLake:**
   - Dùng `ma = moving_average(result["rewards"], window=100)` (mặc định `mode="same_length"` trả về mảng cùng độ dài `N`, vẽ khớp trực tiếp với `episodes = np.arange(1, N + 1)`).
   - Lưu ý: Reward của FrozenLake nằm trong đoạn **`[0.0, 1.0]`** (khác với đồ thị minh họa CliffWalking có reward âm từ `-100` đến `0` ở trang 4 file `docs/Lab2.pdf`).

---

## 5. Checklist tự kiểm chứng trước khi Push / Bàn giao

Trước khi commit & mở PR / push kết quả của mỗi WP, thành viên (hoặc Agent) phải chạy đủ các bước kiểm tra sau:

1. **Chạy `git pull origin main` trước khi bắt đầu và trước khi push** (tuyệt đối không sửa đè `notebooks/01-exploration.ipynb`).
2. **Chạy toàn bộ bộ test & smoke test để đảm bảo không phá vỡ nền tảng `WP1.1`:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   .\.venv\Scripts\python.exe main.py --smoke-test
   ```
3. **(Với `WP3.1`) Kiểm chứng công thức trên bản đồ không trơn trước:**
   - Chạy thử với `make_env(map_name="4x4", is_slippery=False, seed=42)` khoảng `2000–3000` episodes $\rightarrow$ `evaluate_policy(...)["win_rate"]` phải đạt **`1.0` (100%)**.
   - Sau đó mới chạy với `is_slippery=True` (`10000` episodes) và kiểm tra `validate_train_result(result, n_states=16, n_actions=4) == True`.
4. **Mẫu câu lệnh gợi ý để thành viên giao việc cho AI Agent của mình:**
   > *"Hãy đọc kỹ `AGENTS.md`, `docs/lab2_description.md` và `configs/hyperparameters.yaml` trước. Sau đó triển khai nhiệm vụ `<Mã WP của bạn>` đúng quy ước file `src/`, `notebooks/` và thư mục đầu ra `outputs/` trong `AGENTS.md`, viết thêm test kiểm chứng và chạy `pytest -v`."*
