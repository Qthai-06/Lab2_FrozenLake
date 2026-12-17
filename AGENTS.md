# AGENTS.md — Quy ước Kỹ thuật & Handoff từ WP1.1 (Nhóm 3 — Lab 2 FrozenLake)

Tài liệu này dành cho **các thành viên Nhóm 3** và **AI Coding Agents** (Antigravity, Cursor, Copilot, Claude Code...) khi triển khai các gói công việc tiếp theo (`WP2.1` → `WP7.3`). Mọi Agent **BẮT BUỘC** đọc kỹ và tuân thủ các quy tắc dưới đây để tránh xung đột Git (`merge conflict`) và sai lệch chuẩn dữ liệu.

---

## 1. Vùng khóa — Không tự ý chỉnh sửa (Do-Not-Touch Files)

Các tệp nền tảng thuộc `WP1.1` đã được kiểm thử chuẩn hóa (`12/12` unit tests). **Không tự ý sửa, đổi tên hàm hay ghi đè** các tệp sau (nếu thực sự cần mở rộng, phải trao đổi với Leader — Lê Quốc Thái):

- `src/utils.py`
- `src/contract.py`
- `src/__init__.py` *(chỉ bổ sung re-export khi ghép bài ở `WP7.1` nếu cần)*
- `tests/test_utils.py`
- `configs/hyperparameters.yaml`
- `data/outputs/mock/*`

---

## 2. Phân quyền sở hữu file theo từng WP (Chống Git Merge Conflict)

Để nhiều thành viên push code song song mà không đụng nhau, mỗi WP chỉ tạo/chỉnh sửa đúng phạm vi tệp của mình:

| Mã WP | Thành viên | Tệp được phép tạo / chỉnh sửa | Lưu ý chống xung đột |
| :--- | :--- | :--- | :--- |
| **WP2.1** | Lê Minh Tân | `src/q_learning.py`, `tests/test_q_learning.py` | **Không** commit đè vào `notebooks/01-exploration.ipynb` ở giai đoạn code riêng. |
| **WP3.1** | Lưu Nhựt Tân | `src/sarsa.py`, `tests/test_sarsa.py` | **Không** commit đè vào `notebooks/01-exploration.ipynb` ở giai đoạn code riêng. |
| **WP4.1–4.2** | Nguyễn Vĩnh Phú | `src/experiments.py`, `data/outputs/*.json`, `data/outputs/*.csv` | Không sửa các tệp trong `data/outputs/mock/`. |
| **WP5.1–5.2** | Nguyễn Văn Khải | `src/visualize.py`, `data/figures/*.png` | Lúc chờ `WP4`, đọc từ `data/outputs/mock/`; khi có log thật chỉ đổi đường dẫn sang `data/outputs/`. |
| **WP6.1–6.2** | Võ Thế Đại | `docs/report_answers.md`, `docs/notes.md` | Gắn dẫn chứng số liệu từ `data/outputs/experiment_summary.csv` và hình từ `data/figures/`. |
| **WP7.1** | Lê Minh Tân *(phối hợp Nhựt Tân)* | `notebooks/01-exploration.ipynb` | Chỉ ở bước `WP7.1` mới ghép toàn bộ lời gọi hàm từ `src/` vào 01 file `.ipynb` thống nhất và chạy `Restart & Run All`. |

> **Tại sao không sửa chung `01-exploration.ipynb` lúc làm WP2–WP5?** File `.ipynb` lưu ở dạng JSON kèm `execution_count` và `outputs`, nếu 2 người cùng sửa sẽ gây xung đột Git rất khó gộp. Hãy viết hàm sạch trong `src/*.py` trước!

---

## 3. Các hàm & Hằng số đã có sẵn (Tái sử dụng 100%, không viết lại)

Agent của các thành viên **phải import trực tiếp từ gói `src`**, tuyệt đối không tự viết lại hàm `epsilon_greedy`, `evaluate_policy` hay `moving_average` riêng:

```python
from src import (
    ACTION_ARROWS,           # {0: "←", 1: "↓", 2: "→", 3: "↑"} -> dùng vẽ mũi tên Heatmap ở WP5.2
    ACTION_NAMES,            # {0: "LEFT", 1: "DOWN", 2: "RIGHT", 3: "UP"}
    VALID_OUTCOMES,          # ("win", "hole", "truncated")
    load_config,             # Đọc configs/hyperparameters.yaml
    extract_train_params,    # Chuẩn hóa dict tham số (chống KeyError giữa dict lồng và dict phẳng)
    set_seed,                # Cố định random + numpy + env spaces và trả về np.random.Generator
    make_env,                # Tạo FrozenLake-v1 chuẩn (4x4 hoặc 8x8, is_slippery=True/False)
    classify_outcome,        # Phân loại bước cuối: "win" | "hole" | "truncated" | "ongoing"
    greedy_action,           # Chọn argmax Q (hỗ trợ tie_break="first" hoặc "random")
    epsilon_greedy,          # Chọn hành động ε-greedy có random tie-breaking chính xác (== np.max)
    evaluate_policy,         # Đánh giá với ε=0 -> trả về win_rate, hole_rate, timeout_rate, avg_steps, avg_reward
    moving_average,          # Trung bình trượt O(N), mặc định mode="same_length" giữ nguyên độ dài N
    build_train_result,      # Đóng gói & tự động validate kết quả trả về của thuật toán
    validate_train_result,   # Kiểm tra dict kết quả có đúng schema nhóm không
    save_train_result_json,  # Lưu kết quả ra JSON (chuyển Q sang list)
    load_train_result_json,  # Đọc JSON kết quả (khôi phục Q về np.ndarray float)
    save_episodes_csv,       # Xuất log từng episode ra CSV
    save_summary_csv,        # Xuất bảng tổng hợp nhiều cấu hình ra CSV
)
```

### Chữ ký hàm bắt buộc cho `WP2.1` và `WP3.1`

- **`src/q_learning.py` (`WP2.1`):**
  ```python
  def train_q_learning(env, config) -> dict:
      params = extract_train_params(config)
      ...
      return build_train_result(
          Q=Q,
          rewards=rewards,
          outcomes=outcomes,
          epsilons=epsilons,
          steps=steps,
          algorithm="q_learning",
          config=params,
      )
  ```
- **`src/sarsa.py` (`WP3.1`):**
  ```python
  def train_sarsa(env, config) -> dict:
      params = extract_train_params(config)
      ...
      return build_train_result(
          Q=Q,
          rewards=rewards,
          outcomes=outcomes,
          epsilons=epsilons,
          steps=steps,
          algorithm="sarsa",
          config=params,
      )
  ```

### Quy ước đặt tên file xuất ra giữa `WP4` và `WP5`

| Nội dung thực nghiệm | File Mock sẵn có (`data/outputs/mock/`) | File Thật `WP4` phải lưu (`data/outputs/`) |
| :--- | :--- | :--- |
| Q-Learning (`4x4`, `is_slippery=True`) | `mock_q_learning_4x4.json` | `q_learning_4x4_slippery.json` |
| SARSA (`4x4`, `is_slippery=True`) | `mock_sarsa_4x4.json` | `sarsa_4x4_slippery.json` |
| So sánh 3 mức `epsilon_decay` | `mock_decay_0.99.json`, `0.999`, `0.9995` | `decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json` |
| Bảng tổng hợp kết quả đánh giá | `mock_summary.csv` | `experiment_summary.csv` |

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
   - Lưu ý: Reward của FrozenLake nằm trong đoạn **`[0.0, 1.0]`** (khác với đồ thị minh họa CliffWalking có reward âm từ `-100` đến `0` ở trang 4 file `Lab2.pdf`).

---

## 5. Checklist tự kiểm chứng trước khi Push / Bàn giao

Trước khi commit & mở PR / push kết quả của mỗi WP, thành viên (hoặc Agent) phải chạy đủ các bước kiểm tra sau:

1. **Chạy toàn bộ bộ test để đảm bảo không phá vỡ nền tảng `WP1.1`:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
2. **(Với `WP2.1` & `WP3.1`) Kiểm chứng công thức trên bản đồ không trơn trước:**
   - Chạy thử với `make_env(map_name="4x4", is_slippery=False, seed=42)` khoảng `2000–3000` episodes $\rightarrow$ `evaluate_policy(...)["win_rate"]` phải đạt **`1.0` (100%)**. Nếu chưa đạt `1.0` trên bản đồ tất định thì công thức cập nhật hoặc cách giảm `epsilon` đang có lỗi.
   - Sau đó mới chạy với `is_slippery=True` (`10000` episodes) và kiểm tra `validate_train_result(result, n_states=16, n_actions=4) == True`.
3. **Mẫu câu lệnh gợi ý để thành viên giao việc cho AI Agent của mình:**
   > *"Hãy đọc kỹ `AGENTS.md`, `README.md` và `configs/hyperparameters.yaml` trước. Sau đó triển khai nhiệm vụ `<Mã WP của bạn>` đúng quy ước file, chữ ký hàm và các lưu ý kỹ thuật trong `AGENTS.md`, viết thêm test kiểm chứng và chạy `pytest -v`."*
