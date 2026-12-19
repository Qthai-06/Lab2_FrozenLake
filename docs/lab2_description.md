# Lab 2: Học tăng cường Đơn tác tử (Single-Agent RL) — So sánh Q-Learning & SARSA trên Môi trường FrozenLake

> **Phiên bản tài liệu:** 1.0 (Nâng cấp từ chuẩn đặc tả *Define → Design* cho dự án RL làm việc nhóm)  
> **Môn học:** Học tăng cường (Mã HP: `127108`) — Thực hành Chương 2  
> **Đơn vị thực hiện:** Nhóm 3 (7 thành viên) | **Tài liệu đề gốc:** [`docs/Lab2.pdf`](Lab2.pdf)

---

## 1. Define

### 1.1. Project Name
**Tabular Temporal-Difference RL Benchmark & Analysis Pipeline — FrozenLake Q-Learning vs. SARSA (Lab 2 / Chương 2)**

### 1.2. Problem
Trong Học tăng cường (Reinforcement Learning — RL) dạng bảng (*Tabular RL*), tác tử (*agent*) phải học chính sách điều khiển tối ưu hoàn toàn thông qua tương tác thử–sai mà **không biết trước mô hình chuyển trạng thái** $P(s' \mid s, a)$ của môi trường.

Môi trường **FrozenLake-v1** đặt ra hai thách thức kinh điển cho bài toán tìm đường từ ô `START (S)` đến ô `GOAL (G)` mà không rơi xuống hố băng `HOLE (H)`:
1. **Phần thưởng cực thưa (*Sparse Reward*):** Agent chỉ nhận phần thưởng `+1.0` tại đúng thời điểm chạm ô `G`, còn mọi bước di chuyển khác (kể cả khi rơi xuống hố `H` hay hết bước) đều nhận `0.0`. Nếu chiến lược khám phá ($\varepsilon$-greedy và tốc độ giảm $\varepsilon$) thiết lập kém, `Q-table` sẽ giữ nguyên giá trị `0` hoặc mắc kẹt ở đường đi dưới tối ưu.
2. **Tính ngẫu nhiên và rủi ro cao (*Stochastic Dynamics* — `is_slippery=True`):** Hành động dự định có xác suất bị trượt sang hai hướng vuông góc. Điều này làm lộ rõ sự khác biệt cốt lõi giữa hai họ thuật toán **Temporal Difference (TD) Control**:
   - **Q-Learning (Off-policy):** Cập nhật giá trị dựa trên hành động tối ưu giả định ($\max_{a'} Q(s', a')$), có xu hướng chọn đường ngắn sát mép hố.
   - **SARSA (On-policy):** Cập nhật giá trị dựa trên chính hành động thực tế $a'$ được chọn bởi chính sách khám phá $\varepsilon$-greedy, từ đó học được lộ trình thận trọng và "an toàn" hơn trong môi trường rủi ro.

Lab 2 giải quyết trọn vẹn chuỗi bài toán: **chuẩn hóa nền tảng thực nghiệm tái lập $\rightarrow$ cài đặt độc lập Q-Learning (Bài 1) & SARSA (Bài 2) $\rightarrow$ so sánh thực nghiệm khi `is_slippery=True` và thay đổi `epsilon_decay` $\rightarrow$ trực quan hóa Learning Curve & Heatmap chính sách $\rightarrow$ biện luận 5 câu hỏi lý thuyết (Phần C)**, tạo nền tảng trực tiếp cho Deep Q-Learning ở Chương 5.

#### Mô hình hóa Toán học (MDP & Luật cập nhật TD)
- **MDP rời rạc:** $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$ với $|\mathcal{S}| \in \{16, 64\}$ (`4x4` hoặc `8x8`), $|\mathcal{A}| = 4$ (`0: ← LEFT`, `1: ↓ DOWN`, `2: → RIGHT`, `3: ↑ UP`), $R \in \{0.0, 1.0\}$, $\gamma \in (0, 1)$.
- **Q-Learning (Off-policy TD Control):**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[r + \gamma (1 - \mathbb{I}_{\text{terminated}}) \max_{a' \in \mathcal{A}} Q(s', a') - Q(s, a)\Big]$$
- **SARSA (On-policy TD Control):**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[r + \gamma (1 - \mathbb{I}_{\text{terminated}}) Q(s', a') - Q(s, a)\Big], \quad a' \sim \pi_{\varepsilon\text{-greedy}}(\cdot \mid s')$$
  *(Trong đó $\mathbb{I}_{\text{terminated}} = 1$ chỉ khi chạm `GOAL` hoặc rơi `HOLE`; nếu episode dừng do chạm giới hạn bước `truncated=True` thì vẫn giữ thành phần bootstrap.)*

### 1.3. Target Users ( & Target Uses )
* **Thành viên Nhóm 3 & AI Coding Agents (`WP1.1` → `WP7.3`):** Dùng tài liệu này kết hợp [`AGENTS.md`](../AGENTS.md) như "bản đặc tả chân lý duy nhất" (*Single Source of Truth*) để 7 thành viên triển khai song song trên các module tách biệt mà không xung đột Git, không lệch schema dữ liệu và không dính các lỗi RL kinh điển.
* **Giảng viên / Hội đồng chấm bài (PhD Nguyễn Thị Khánh Tiên):** Đánh giá đầy đủ mục tiêu Chương 2 thông qua mã nguồn tách module sạch, bộ kiểm thử tự động `pytest`, notebook tích hợp chạy một mạch (`Restart & Run All`), bộ biểu đồ trực quan (`data/figures/`), báo cáo biện luận 5 câu hỏi Phần C và bài thuyết trình Tuần 4.
* **Mục đích sử dụng (Target Uses):** Kiểm chứng thực nghiệm sự khác biệt giữa *On-policy* và *Off-policy TD Control*, làm bước đệm kiến trúc & tư duy trước khi chuyển từ `Q-table` sang xấp xỉ hàm bằng mạng nơ-ron (*Deep Q-Network — Chương 5*).

### 1.4. Inputs / Outputs (I/O)

#### Inputs
| Nguồn đầu vào | Đường dẫn / Nguồn | Mô tả chi tiết | Ghi chú kỹ thuật |
| --- | --- | --- | --- |
| **Môi trường FrozenLake-v1** | `gymnasium.make("FrozenLake-v1")` | Lưới băng rời rạc `4x4` (16 ô) và mở rộng `8x8` (64 ô), 4 hành động, hỗ trợ `is_slippery=False/True`. | Bắt buộc dùng API 5 biến `(next_state, reward, terminated, truncated, info)` của Gymnasium `>= 1.0`. |
| **Tệp cấu hình siêu tham số** | `configs/hyperparameters.yaml` | Tập trung toàn bộ tham số môi trường, huấn luyện (`alpha=0.1`, `gamma=0.99`, `num_episodes=10000`, `epsilon_decay=0.9995`), lưới sweep `[0.99, 0.999, 0.9995]` và đánh giá (`eval_episodes=1000`, `moving_avg_window=100`). | Đọc qua `load_config()` và chuẩn hóa bằng `extract_train_params()` để chống `KeyError`. |
| **Bộ dữ liệu giả lập (Mock Data)** | `data/outputs/mock/*.json`, `mock_summary.csv` | 5 file JSON mẫu (2.000 episodes/file + `Q-table` 16×4) và bảng CSV tổng hợp đã kiểm chứng (`12/12` tests). | Mở khóa cho `WP5` viết trước code vẽ Learning Curve & Heatmap song song với `WP2`–`WP4`. |
| **Biến môi trường mẫu** | `.env.example` | Khai báo các tham số mặc định (`ENV_ID`, `MAP_NAME`, `IS_SLIPPERY`, `RANDOM_SEED`). | Không chứa secret thật; chỉ dùng để đồng bộ thiết lập cục bộ. |

#### Outputs
| Loại đầu ra | Đường dẫn | Nội dung chi tiết | Đơn vị phụ trách |
| --- | --- | --- | --- |
| **Log thực nghiệm chuẩn Schema** | `data/outputs/*.json` & `experiment_summary.csv` | Gồm 5 file JSON (`q_learning_4x4_slippery.json`, `sarsa_4x4_slippery.json`, `decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json`) và bảng tổng hợp chỉ số đánh giá (`win_rate`, `hole_rate`, `timeout_rate`, `avg_steps`). | `WP4.1`, `WP4.2` |
| **Biểu đồ trực quan (PNG)** | `data/figures/*.png` | Bộ 4 nhóm biểu đồ chuẩn học thuật (`dpi>=150`): (1) Learning Curve Q-Learning vs. SARSA, (2) So sánh 3 mức `epsilon_decay`, (3) Case lỗi tham số cho Câu 5, (4) Heatmap `max Q(s,a)` kèm mũi tên chính sách tối ưu `ACTION_ARROWS`. | `WP5.1`, `WP5.2` |
| **Báo cáo & Ghi chú thực nghiệm** | `docs/report_answers.md`, `docs/notes.md` | Nhật ký siêu tham số qua các lần chạy + bản biện luận đầy đủ **5 câu hỏi Phần C** gắn dẫn chứng trực tiếp từ số liệu và biểu đồ nhóm tự chạy. | `WP6.1`, `WP6.2` |
| **Notebook tích hợp & Slide báo cáo** | `notebooks/01-exploration.ipynb` + Bộ Slide Lab 2 | 01 Notebook thống nhất chạy `Restart & Run All` sạch trên cả VS Code local lẫn Google Colab + bộ Slide thuyết trình & kịch bản Q&A Tuần 4. | `WP7.1`, `WP7.2`, `WP7.3` |

> *Ghi chú thiết kế (Contract-First I/O):* Mọi hàm huấn luyện (`train_q_learning`, `train_sarsa`) bắt buộc đóng gói đầu ra qua `build_train_result(...)` gồm 7 khóa cố định (`algorithm`, `Q`, `rewards`, `outcomes`, `epsilons`, `steps`, `config`) và phải vượt qua `validate_train_result(...)` trước khi lưu JSON/CSV. Các file nhị phân lớn (`*.npy`, `*.npz`, `*.pkl`) bị loại trừ bởi `.gitignore` để giữ kho Git gọn nhẹ.

### 1.5. Technical Constraints
* **Ngôn ngữ & Hệ sinh thái:** Python `>= 3.10` (đã xác nhận chạy chuẩn trên Python `3.11.9` trong `.venv`), dùng `gymnasium>=1.0.0`, `numpy>=1.26.0`, `matplotlib>=3.8.0`, `pyyaml>=6.0.0`, `ipykernel>=6.29.0`, `pytest>=8.0.0`. Hỗ trợ song song cả môi trường local (VS Code `.venv`) và Google Colab (tự clone repo & cài gói ở cell đầu tiên của notebook).
* **Tính tái lập nghiêm ngặt (Reproducibility) & Quy tắc Seed:**
  * Sử dụng `set_seed(seed, env=env)` trả về `np.random.Generator` độc lập.
  * **Cấm tuyệt đối** truyền cùng một `seed` cố định vào `env.reset(seed=seed)` ở mọi episode — chỉ gieo `seed` ở `ep == 0` (`env.reset(seed=seed if ep == 0 else None)`), các episode tiếp theo để PRNG nội bộ của Gymnasium tự tiến tiếp.
* **Quy tắc xử lý thuật toán RL bắt buộc:**
  * **Phá hòa chính xác (Exact Random Tie-Breaking):** Trong `epsilon_greedy`, so sánh bằng phép bằng chính xác `q_row == np.max(q_row)` (không dùng `np.isclose`) để tránh gộp nhầm các giá trị Q dương cực nhỏ (ví dụ `1e-11` khi reward mới lan truyền ngược từ `GOAL`) về ngang với `0.0`.
  * **Phân biệt `terminated` và `truncated`:** Chỉ triệt tiêu giá trị tương lai khi `terminated == True`. Riêng SARSA phải rẽ nhánh tường minh (`if terminated: td_target = r` / `else: a_next = ...`) trước bước cập nhật để tránh lỗi `UnboundLocalError`.
  * **Tách bạch 3 kết cục episode:** Dùng `classify_outcome(reward, terminated, truncated)` để phân loại `"win"`, `"hole"`, `"truncated"`; không gộp `"truncated"` (hết 100 bước) vào `"hole"` (rơi hố).
* **Quy tắc trực quan hóa & Thang đo FrozenLake:**
  * Bắt buộc làm mượt chuỗi reward `0/1` bằng `moving_average(..., window=100, mode="same_length")` (độ phức tạp $O(N)$ dùng `np.cumsum`, giữ nguyên độ dài $N$ để không lệch trục X).
  * Thang trục tung của FrozenLake nằm trong đoạn **`[0.0, 1.0]`** (lưu ý: đồ thị minh họa có reward âm `-100..0` ở trang 4 `Lab2.pdf` là của môi trường *CliffWalking*, và sơ đồ đầu trang 3 là mô hình *Offline RL* — chỉ mang tính minh họa khái quát).
* **Ràng buộc làm việc nhóm & Bảo vệ nền tảng (`AGENTS.md`):**
  * Khóa cứng các tệp lõi `WP1.1` (`src/utils.py`, `src/contract.py`, `tests/test_utils.py`, `configs/hyperparameters.yaml`, `data/outputs/mock/*`).
  * Trong giai đoạn phát triển song song (`WP2`–`WP5`), mỗi thành viên chỉ làm việc trên module `.py` riêng; không sửa đồng thời `notebooks/01-exploration.ipynb` trước bước tích hợp `WP7.1`.
* **Phạm vi giới hạn:** Chỉ triển khai các phương pháp Tabular TD Control (Q-Learning & SARSA) trên không gian rời rạc; chưa áp dụng xấp xỉ hàm hay mạng nơ-ron (DQN thuộc Chương 5).

### 1.6. Evaluation Criteria
Bài Lab 2 được đánh giá đạt chuẩn hoàn chỉnh khi đáp ứng đồng thời **tiêu chí học thuật của đề bài**, **tiêu chí kiểm chứng định lượng** và **tiêu chí kỹ thuật nhóm**:

| Hạng mục | Ánh xạ Đề & WP | Tiêu chí đạt (Definition of Done) |
| --- | --- | --- |
| **Nền tảng & Hợp đồng dữ liệu** | Mục tiêu chung / `WP1.1` *(Đã đạt)* | Đủ bộ hàm `utils` & `contract` chuẩn API 5 biến Gymnasium; bộ mock data 5 file JSON + 1 CSV hợp lệ; **`12/12` unit tests trong `tests/test_utils.py` PASSED**; Notebook Smoke Test chạy sạch. |
| **Q-Learning (Off-policy)** | Bài 1 / `WP2.1` | Cài đặt chuẩn `train_q_learning(env, config)` trong `src/q_learning.py`. Trên `4x4` không trơn (`is_slippery=False`, ~2.000–3.000 ep) đạt **`win_rate == 1.0` (100%)**; trên `is_slippery=True` (`10.000` ep) `Q-table` hội tụ, tỉ lệ thắng tăng rõ rệt và qua `validate_train_result(...)`. |
| **SARSA (On-policy)** | Bài 2 / `WP3.1` | Cài đặt đúng quy trình 7 bước `train_sarsa(env, config)` trong `src/sarsa.py` (chọn `a` đầu episode, chọn `a'` theo $\varepsilon$-greedy trước cập nhật, gán `s ← s', a ← a'`). Đạt **`win_rate == 1.0`** trên `is_slippery=False`, hội tụ ổn định trên `is_slippery=True` và qua `validate_train_result(...)`. |
| **Thực nghiệm & So sánh** | Bài 2 / `WP4.1–4.2` | Chạy đối chiếu công bằng cùng siêu tham số trên `is_slippery=True` (`4x4`, mở rộng `8x8` nếu kịp); chạy sweep đủ 3 mức `epsilon_decay` (`0.99`, `0.999`, `0.9995`) + tối thiểu 1–2 case lỗi tham số (`α` quá lớn hoặc thiếu episode). Đảm bảo bất biến `win_rate + hole_rate + timeout_rate == 1.0` ở mọi dòng trong `experiment_summary.csv`. |
| **Trực quan hóa** | Bài 1–2 / `WP5.1–5.2` | Xuất đủ biểu đồ PNG sắc nét tại `data/figures/`: Learning Curve Q-Learning vs. SARSA trên cùng một trục (đã làm mượt bằng `moving_average`), biểu đồ so sánh `epsilon_decay`, biểu đồ case lỗi, và Heatmap `max Q(s, a)` kèm mũi tên `ACTION_ARROWS` (không vẽ mũi tên ở ô `H`/`G`). |
| **Biện luận lý thuyết (Phần C)** | Phần C / `WP6.1–6.2` | `docs/report_answers.md` trả lời đầy đủ **5 câu hỏi**: (1) Nguyên lý & Off-policy Q-Learning, (2) So sánh công thức & chiến lược học Q-Learning vs. SARSA, (3) Vai trò $\varepsilon$-greedy và hệ quả $\varepsilon$ quá lớn/nhỏ, (4) Giải thích vì sao SARSA an toàn hơn Q-Learning trong môi trường rủi ro cao, (5) 3 nguyên nhân & 3 cách khắc phục đồ thị reward dao động mạnh/không tăng — tất cả đều có **dẫn chứng số liệu & biểu đồ thật của nhóm**. |
| **Tích hợp, QA & Báo cáo Tuần 4** | Toàn bộ / `WP7.1–7.3` | `pytest -v` pass 100% toàn repo; `notebooks/01-exploration.ipynb` chạy `Restart & Run All` không lỗi trên môi trường sạch; số liệu khớp 3 chiều (Notebook $\leftrightarrow$ Báo cáo $\leftrightarrow$ Slide); cả 7 thành viên hoàn thành buổi tập duyệt Q&A chéo trước hạn cứng Tuần 4. |

---

## 2. Design

### 2.1. System Architecture
Hệ thống được kiến trúc theo mô hình **6 tầng phân tách theo hợp đồng dữ liệu (*Contract-Driven Layered Architecture*)**, tích hợp tầng kiểm thử tự động (*Verification & QA*) xuyên suốt để đảm bảo nhiều thành viên làm việc song song mà không phá vỡ nền tảng chung:

```text
+-------------------------------------------------------------------------+
| 1. CONFIGURATION & ENVIRONMENT LAYER (WP1.1 — DONE)                     |
|    configs/hyperparameters.yaml  -->  src/utils.py                      |
|    load_config() | extract_train_params() | set_seed() | make_env()     |
|    FrozenLake-v1 (4x4 / 8x8, is_slippery=False/True, 5-tuple API)       |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 2. CORE RL ALGORITHMS LAYER (WP2.1 & WP3.1 — PARALLEL)                  |
|    +------------------------------+   +------------------------------+  |
|    | src/q_learning.py (Bài 1)    |   | src/sarsa.py (Bài 2)         |  |
|    | Off-policy TD (max Q(s',a')) |   | On-policy TD (Q(s', a'))     |  |
|    +--------------+---------------+   +--------------+---------------+  |
|                   |  shared: epsilon_greedy, classify_outcome           |
|                   +-----------------+----------------+                  |
|                                     v                                   |
|    CONTRACT BOUNDARY: src/contract.py (build_train_result & validate)   |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 3. EXPERIMENTATION & PERSISTENCE LAYER (WP4.1 & WP4.2)                  |
|    src/experiments.py  -->  evaluate_policy(ε=0) + sweep epsilon_decay  |
|    + Failure-case diagnostics                                           |
|    Saves: data/outputs/*.json & data/outputs/experiment_summary.csv     |
|    (Parallel Mock Mirror: data/outputs/mock/*.json & mock_summary.csv)  |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 4. VISUALIZATION LAYER (WP5.1 & WP5.2)                                  |
|    src/visualize.py  -->  load_train_result_json() + moving_average()   |
|    Learning Curves (Q vs SARSA, Decay Sweep, Failure Cases)             |
|    Q-Table Max-Value Heatmap + Best-Action Arrows (ACTION_ARROWS)       |
|    Saves: data/figures/*.png (dpi >= 150)                               |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 5. VERIFICATION & QA LAYER (CROSS-CUTTING — WP1.1, WP2–3, WP7.1)        |
|    tests/test_utils.py (12 tests) + test_q_learning.py + test_sarsa.py  |
|    Deterministic sanity check (is_slippery=False => win_rate == 1.0)    |
|    Notebook Restart & Run All (notebooks/01-exploration.ipynb)          |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 6. ANALYSIS, REPORTING & PRESENTATION LAYER (WP6 & WP7.2–7.3)           |
|    docs/notes.md | docs/report_answers.md (5 Câu Phần C) | Slide Lab 2  |
+-------------------------------------------------------------------------+
```

### 2.2. Modules & Work-Package Mapping

| Module / Tệp | Mã WP & Chủ sở hữu | Trạng thái | Vai trò & Chức năng chính | Đầu ra chính |
| --- | --- | :---: | --- | --- |
| `configs/hyperparameters.yaml` | `WP1.1` — Lê Quốc Thái | ✅ Xong | Cấu hình tập trung: `environment`, `training`, `experiments.epsilon_decay_values`, `evaluation`. | Tham số chuẩn dùng chung |
| `src/utils.py` | `WP1.1` — Lê Quốc Thái | ✅ Xong | `load_config`, `extract_train_params`, `set_seed`, `make_env`, `classify_outcome`, `greedy_action`, `epsilon_greedy`, `evaluate_policy`, `moving_average`. | Bộ hàm tiện ích lõi |
| `src/contract.py` | `WP1.1` — Lê Quốc Thái | ✅ Xong | `build_train_result`, `validate_train_result`, I/O JSON/CSV (`save/load_train_result_json`, `save_episodes_csv`, `save_summary_csv`), `ACTION_ARROWS`, `generate_mock_train_result`. | Schema validator & Mock data (`data/outputs/mock/`) |
| `tests/test_utils.py` | `WP1.1` — Lê Quốc Thái | ✅ Xong | 12 unit test kiểm chứng cấu hình, API 5 biến, seed, tie-breaking chính xác (`1e-11`), `evaluate_policy`, `moving_average`, JSON/CSV I/O và mock data. | `12/12 PASSED` |
| `src/q_learning.py` *(+ `tests/test_q_learning.py`)* | `WP2.1` — Lê Minh Tân | 🚧 Tiếp theo | Cài đặt `train_q_learning(env, config) -> dict` theo công thức Off-policy TD Control, kiểm chứng `is_slippery=False/True`. | `Q-table` hội tụ & log huấn luyện chuẩn schema |
| `src/sarsa.py` *(+ `tests/test_sarsa.py`)* | `WP3.1` — Lưu Nhựt Tân | 🚧 Tiếp theo | Cài đặt `train_sarsa(env, config) -> dict` đúng 7 bước On-policy SARSA, xử lý rẽ nhánh `terminated` an toàn. | `Q-table` an toàn & log huấn luyện chuẩn schema |
| `src/experiments.py` | `WP4.1–4.2` — Nguyễn Vĩnh Phú | 🚧 Tiếp theo | Điều phối 4 kịch bản thực nghiệm (Sanity check, Q vs. SARSA `is_slippery=True`, Decay sweep, Failure cases) và đánh giá chính sách ($\varepsilon = 0$). | `data/outputs/*.json`, `experiment_summary.csv` |
| `src/visualize.py` | `WP5.1–5.2` — Nguyễn Văn Khải | 🚧 Tiếp theo | Vẽ biểu đồ Learning Curve (dùng `moving_average`), so sánh `epsilon_decay`, case lỗi và Heatmap Q-table kèm mũi tên `ACTION_ARROWS`. | `data/figures/01_...png` → `04_...png` |
| `docs/report_answers.md` & `docs/notes.md` | `WP6.1–6.2` — Võ Thế Đại | 🚧 Tiếp theo | Ghi nhật ký tham số và hoàn thiện biện luận học thuật cho 5 câu hỏi Phần C gắn dẫn chứng số liệu/biểu đồ thật. | Tài liệu phân tích & nội dung báo cáo |
| `notebooks/01-exploration.ipynb` | `WP7.1` — Lê Minh Tân *(phối hợp Nhựt Tân)* | 🚧 Khung sẵn | Đã có sẵn Phần 1 (Auto-Colab bootstrap + Smoke Test `WP1.1`); ở `WP7.1` ghép toàn bộ lời gọi hàm `src/` vào 1 notebook thống nhất và chạy `Restart & Run All`. | Notebook nộp bài chạy xuyên suốt |
| Báo cáo PDF/Docx & Slide Lab 2 | `WP7.2–7.3` — Lưu Đình Quyền Anh & Lê Quốc Thái | 🚧 Kế hoạch | Dàn trang báo cáo hoàn chỉnh, thiết kế bộ Slide thuyết trình trực quan, tổ chức tập duyệt Q&A 7 thành viên và chốt nộp Tuần 4. | Hồ sơ nộp Lab 2 + Slide thuyết trình |

### 2.3. Experiment Design Matrix (Nâng cấp cho Thực nghiệm RL)

| Kịch bản | Mục tiêu kiểm chứng | Cấu hình chính (`configs/hyperparameters.yaml`) | Tệp đầu ra mục tiêu |
| --- | --- | --- | --- |
| **E1. Deterministic Sanity Check** | Xác minh công thức cập nhật & giảm $\varepsilon$ không có bug trước khi chạy stochastic. | `map="4x4"`, `is_slippery=False`, `episodes=2000–3000`, `α=0.1`, `γ=0.99`. | Kiểm chứng `win_rate == 1.0` trong `pytest` / `notes.md`. |
| **E2. Q-Learning vs. SARSA (Core)** | So sánh hội tụ, tỉ lệ thắng, tỉ lệ rơi hố và độ an toàn đường đi. | `map="4x4"` *(mở rộng `8x8`)*, `is_slippery=True`, `episodes=10000–20000`, `α=0.1`, `γ=0.99`, `ε_decay=0.9995`. | `q_learning_4x4_slippery.json`, `sarsa_4x4_slippery.json`, `01_learning_curve_comparison.png`, `04_q_table_heatmap_policy.png`. |
| **E3. Epsilon Decay Sensitivity** | Phân tích cân bằng Exploration vs. Exploitation cho Bài 2 & Câu 3. | `is_slippery=True`, so sánh 3 mức `epsilon_decay ∈ {0.99, 0.999, 0.9995}` (nhanh / vừa / chậm). | `decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json`, `02_epsilon_decay_comparison.png`. |
| **E4. Failure Case Diagnostics** | Minh họa thực tế 3 nguyên nhân đồ thị dao động mạnh / không tăng cho Câu 5. | Case A: `α` quá lớn (`0.9` trên môi trường trơn); Case B: `ε` giữ cao hoặc thiếu episodes; Case C: `8x8` trơn với ít episode. | Log đối chiếu trong `experiment_summary.csv`, `03_failure_cases_diagnostics.png`. |

### 2.4. Folder Structure

```text
Lab2_FrozenLake/
├── AGENTS.md                                # Quy ước khóa file, phân quyền WP & 5 bẫy RL cho AI Agent
├── README.md                                # Tài liệu tổng quan, hướng dẫn cài đặt & phối hợp nhóm (Mục 5)
├── requirements.txt                         # Dependencies: gymnasium, numpy, matplotlib, pyyaml, ipykernel, pytest
├── .env.example                             # Biến môi trường mẫu (ENV_ID, MAP_NAME, IS_SLIPPERY, RANDOM_SEED)
├── .gitignore                               # Bỏ qua .venv, __pycache__, .env, checkpoints & file nhị phân lớn
│
├── configs/
│   └── hyperparameters.yaml                 # Siêu tham số chuẩn & lưới epsilon_decay [0.99, 0.999, 0.9995]
│
├── src/
│   ├── __init__.py                          # Re-export toàn bộ API công khai từ utils & contract
│   ├── utils.py                             # [WP1.1 - LOCKED] load_config, set_seed, make_env, epsilon_greedy, evaluate_policy, moving_average
│   ├── contract.py                          # [WP1.1 - LOCKED] build/validate_train_result, JSON/CSV I/O, mock generator
│   ├── q_learning.py                        # [WP2.1 - PLANNED] Cài đặt train_q_learning(env, config)
│   ├── sarsa.py                             # [WP3.1 - PLANNED] Cài đặt train_sarsa(env, config)
│   ├── experiments.py                       # [WP4   - PLANNED] Chạy ma trận thực nghiệm E1–E4 & xuất log
│   └── visualize.py                         # [WP5   - PLANNED] Vẽ Learning Curves & Heatmap chính sách
│
├── tests/
│   ├── test_utils.py                        # [WP1.1 - LOCKED] 12 unit tests nền tảng (PASSED)
│   ├── test_q_learning.py                   # [WP2.1 - PLANNED] Unit & sanity tests cho Q-Learning
│   └── test_sarsa.py                        # [WP3.1 - PLANNED] Unit & sanity tests cho SARSA
│
├── data/
│   ├── outputs/
│   │   ├── mock/                            # [WP1.1 - LOCKED] Dữ liệu giả lập chuẩn schema cho WP5 chạy trước
│   │   │   ├── mock_q_learning_4x4.json
│   │   │   ├── mock_sarsa_4x4.json
│   │   │   ├── mock_decay_0.99.json
│   │   │   ├── mock_decay_0.999.json
│   │   │   ├── mock_decay_0.9995.json
│   │   │   └── mock_summary.csv
│   │   ├── q_learning_4x4_slippery.json     # [WP4 - PLANNED] Log huấn luyện thật Q-Learning
│   │   ├── sarsa_4x4_slippery.json          # [WP4 - PLANNED] Log huấn luyện thật SARSA
│   │   ├── decay_0.99.json                  # [WP4 - PLANNED] Log thử nghiệm epsilon_decay nhanh
│   │   ├── decay_0.999.json                 # [WP4 - PLANNED] Log thử nghiệm epsilon_decay vừa
│   │   ├── decay_0.9995.json                # [WP4 - PLANNED] Log thử nghiệm epsilon_decay chậm
│   │   └── experiment_summary.csv           # [WP4 - PLANNED] Bảng tổng hợp win/hole/timeout rate & avg_steps
│   └── figures/                             # [WP5 - PLANNED] Ảnh biểu đồ PNG nhúng vào báo cáo & slide
│       ├── 01_learning_curve_comparison.png
│       ├── 02_epsilon_decay_comparison.png
│       ├── 03_failure_cases_diagnostics.png
│       └── 04_q_table_heatmap_policy.png
│
├── notebooks/
│   └── 01-exploration.ipynb                 # [WP1.1 Smoke Test DONE | WP7.1 Full Integration] Chạy local & Colab
│
└── docs/
    ├── Lab2.pdf                             # Đề bài thực hành gốc Chương 2
    ├── lab2_description.md                  # Tài liệu đặc tả kiến trúc & thiết kế Lab 2 (file này)
    ├── notes.md                             # Nhật ký thực nghiệm siêu tham số & troubleshooting
    └── report_answers.md                    # Khung & lời giải hoàn chỉnh 5 câu hỏi Phần C
```

### 2.5. Data Flow
Luồng dữ liệu được thiết kế tách biệt pha **Training** (có khám phá $\varepsilon$-greedy) khỏi pha **Evaluation** ($\varepsilon = 0$) và dùng chung chuẩn JSON/CSV để nhánh trực quan hóa (`WP5`) chạy song song hoàn toàn bằng nhánh `mock/` trước khi đổi sang dữ liệu thật:

```text
[configs/hyperparameters.yaml]
        │
        ▼ (1. Bootstrap & Env Init — src/utils.py | WP1.1)
  params = extract_train_params(config)
  env = make_env(map_name, is_slippery, seed)
        │
        ├──────────────────────────────┐
        ▼ (2a. Bài 1 | WP2.1)          ▼ (2b. Bài 2 | WP3.1)
  src/q_learning.py               src/sarsa.py
  train_q_learning(env, config)   train_sarsa(env, config)
   • Off-policy: max Q(s', a')     • On-policy: Q(s', a')
   • Reset seed chỉ ở ep == 0      • Rẽ nhánh terminated an toàn
        │                              │
        └──────────────┬───────────────┘
                       ▼ (3. Contract Validation — src/contract.py)
            build_train_result(...)  -->  validate_train_result(...)
            {algorithm, Q[|S|x4], rewards, outcomes, epsilons, steps, config}
                       │
                       ▼ (4. Benchmark & Sweep — src/experiments.py | WP4)
            evaluate_policy(env, Q, num_episodes=1000, ε=0)
            --> win_rate + hole_rate + timeout_rate == 1.0, avg_steps
                       │
            ┌──────────┴───────────────────────────┐
            ▼                                      ▼
 [data/outputs/*.json]                [data/outputs/experiment_summary.csv]
 (hoặc data/outputs/mock/*.json)      (hoặc data/outputs/mock/mock_summary.csv)
            │                                      │
            ▼ (5. Visualize — src/visualize.py | WP5)
  load_train_result_json() + moving_average(window=100, mode="same_length")
  + ACTION_ARROWS Heatmap
            │                                      │
            ▼                                      │
 [data/figures/*.png]                              │
            └──────────────────┬───────────────────┘
                               ▼ (6. Analysis & Integration | WP6 & WP7)
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
    docs/report_answers.md  01-exploration.ipynb  Slide Lab 2 & Q&A
    (5 Câu Phần C + số liệu) (Restart & Run All)  (Báo cáo Tuần 4)
```

| Bước | Input | Xử lý chính | Output |
| --- | --- | --- | --- |
| **1. Nạp cấu hình & Khởi tạo** | `configs/hyperparameters.yaml` | Đọc YAML, chuẩn hóa bằng `extract_train_params()`, cố định seed và tạo `FrozenLake-v1` (API 5 biến). | `params`, `env`, `rng` |
| **2. Huấn luyện Thuật toán lõi** | `env`, `params` | Chạy vòng lặp `Q-Learning` (`WP2.1`) và `SARSA` (`WP3.1`) với `epsilon_greedy`, `classify_outcome` và xử lý đúng `terminated`/`truncated`. | `result` dict chuẩn 7 khóa |
| **3. Kiểm chứng Hợp đồng** | `result` dict | Gọi `build_train_result()` và `validate_train_result()` kiểm tra shape `Q`, tính hữu hạn (`NaN/Inf`), nhãn `outcomes` và phạm vi `epsilons`. | Kết quả hợp lệ sẵn sàng lưu |
| **4. Thực nghiệm & Đánh giá** | `train_q_learning`, `train_sarsa`, lưới tham số | Chạy kịch bản E1–E4, đánh giá chính sách cuối ở $\varepsilon = 0$ bằng `evaluate_policy()`, lưu JSON & CSV tổng hợp. | `data/outputs/*.json`, `experiment_summary.csv` |
| **5. Trực quan hóa** | `data/outputs/*.json` *(hoặc `mock/*.json`)* | Làm mượt `rewards` bằng `moving_average()`, vẽ 3 biểu đồ Learning Curve/Diagnostics và Heatmap Q-values kèm `ACTION_ARROWS`. | `data/figures/01_...png` → `04_...png` |
| **6. Kiểm thử & Tích hợp QA** | Toàn bộ `src/`, `tests/`, `notebooks/` | Chạy `pytest -v`, kiểm tra `win_rate == 1.0` trên bản đồ không trơn, ghép lời gọi sạch vào `01-exploration.ipynb` và chạy `Restart & Run All`. | Notebook sạch & test suite pass 100% |
| **7. Báo cáo & Thuyết trình** | `data/figures/*.png`, `experiment_summary.csv`, `docs/notes.md` | Hoàn thiện 5 câu Phần C trong `docs/report_answers.md`, biên tập Slide Lab 2 và tổ chức tập duyệt Q&A chéo cả 7 thành viên. | Hồ sơ nộp Lab 2 & Slide Tuần 4 |
