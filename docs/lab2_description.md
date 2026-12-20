# Lab 2: Học tăng cường Đơn tác tử (Single-Agent RL) — So sánh Q-Learning & SARSA trên Môi trường FrozenLake

> **Phiên bản tài liệu:** 1.1 (Chuẩn hóa cấu trúc thư mục đầu ra `outputs/` & notebook riêng theo từng WP dựa trên mẫu *Define → Design*)  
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
* **Thành viên Nhóm 3 & AI Coding Agents (`WP1.1` → `WP7.3`):** Dùng tài liệu này kết hợp [`AGENTS.md`](../AGENTS.md) như "bản đặc tả chân lý duy nhất" (*Single Source of Truth*) để 7 thành viên biết chính xác **code ở đâu (`src/`), chạy thử ở đâu (`notebooks/`), và đầu ra rơi vào đâu (`outputs/`)** mà không xung đột Git hay lệch schema.
* **Giảng viên / Hội đồng chấm bài (PhD Nguyễn Thị Khánh Tiên):** Đánh giá đầy đủ mục tiêu Chương 2 thông qua mã nguồn tách module trong `src/`, entry point `main.py`, bộ kiểm thử `pytest`, notebook tích hợp (`notebooks/05-final-report.ipynb`), bộ biểu đồ trực quan (`outputs/figures/`), báo cáo 5 câu hỏi Phần C (`outputs/report.md`) và bài thuyết trình Tuần 4.
* **Mục đích sử dụng (Target Uses):** Kiểm chứng thực nghiệm sự khác biệt giữa *On-policy* và *Off-policy TD Control*, làm bước đệm kiến trúc & tư duy trước khi chuyển từ `Q-table` sang xấp xỉ hàm bằng mạng nơ-ron (*Deep Q-Network — Chương 5*).

### 1.4. Inputs / Outputs (I/O)

#### Inputs
| Nguồn đầu vào | Đường dẫn / Nguồn | Mô tả chi tiết | Ghi chú kỹ thuật |
| --- | --- | --- | --- |
| **Môi trường FrozenLake-v1** | `gymnasium.make("FrozenLake-v1")` | Lưới băng rời rạc `4x4` (16 ô) và mở rộng `8x8` (64 ô), 4 hành động, hỗ trợ `is_slippery=False/True`. | Bắt buộc dùng API 5 biến `(next_state, reward, terminated, truncated, info)` của Gymnasium `>= 1.0`. Môi trường sinh động bằng code nên **không cần thư mục `data/` thô**. |
| **Tệp cấu hình siêu tham số** | `configs/hyperparameters.yaml` | Tập trung toàn bộ tham số môi trường, huấn luyện (`alpha=0.1`, `gamma=0.99`, `num_episodes=10000`, `epsilon_decay=0.9995`), lưới sweep `[0.99, 0.999, 0.9995]` và đánh giá (`eval_episodes=1000`, `moving_avg_window=100`). | Đọc qua `load_config()` và chuẩn hóa bằng `extract_train_params()` để chống `KeyError`. |
| **Bộ dữ liệu giả lập (Mock Logs)** | `outputs/logs/mock/*.json`, `mock_summary.csv` | 5 file JSON mẫu (2.000 episodes/file + `Q-table` 16×4) và bảng CSV tổng hợp đã kiểm chứng (`12/12` tests). | Mở khóa cho `WP5` viết trước code vẽ Learning Curve & Heatmap song song với `WP2`–`WP4` (truy cập qua hằng `MOCK_LOGS_DIR`). |
| **Biến môi trường mẫu** | `.env.example` | Khai báo các tham số mặc định (`ENV_ID`, `MAP_NAME`, `IS_SLIPPERY`, `RANDOM_SEED`). | Không chứa secret thật; chỉ dùng để đồng bộ thiết lập cục bộ. |

#### Outputs (Tập trung 100% tại thư mục gốc `outputs/`)
| Loại đầu ra | Đường dẫn chuẩn (Hằng số trong `src`) | Nội dung chi tiết | Đơn vị phụ trách |
| --- | --- | --- | --- |
| **Log thực nghiệm chuẩn Schema** | `outputs/logs/` (`LOGS_DIR`) | Gồm 5 file JSON (`q_learning_4x4_slippery.json`, `sarsa_4x4_slippery.json`, `decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json`) và bảng tổng hợp `experiment_summary.csv` (`win_rate`, `hole_rate`, `timeout_rate`, `avg_steps`). | `WP4.1`, `WP4.2` |
| **Biểu đồ trực quan (PNG)** | `outputs/figures/` (`FIGURES_DIR`) | Bộ 4 biểu đồ chuẩn học thuật (`dpi>=150`): `01_learning_curve_comparison.png`, `02_epsilon_decay_comparison.png`, `03_failure_cases_diagnostics.png`, `04_q_table_heatmap_policy.png`. | `WP5.1`, `WP5.2` |
| **Báo cáo tổng hợp 5 câu Phần C** | `outputs/report.md` (`REPORT_PATH`) | Bản biện luận học thuật đầy đủ **5 câu hỏi Phần C** nhúng số liệu từ `outputs/logs/experiment_summary.csv` và biểu đồ từ `outputs/figures/`. *(Nhật ký chạy thử nghiệm ghi tại `docs/notes.md`.)* | `WP6.1`, `WP6.2` |
| **Notebook tích hợp & Slide báo cáo** | `notebooks/05-final-report.ipynb` + `main.py` + Bộ Slide Lab 2 | 01 Notebook tổng hợp chạy `Restart & Run All` sạch trên cả VS Code local lẫn Google Colab + `main.py` chạy trọn bộ pipeline + bộ Slide thuyết trình & kịch bản Q&A Tuần 4. | `WP7.1`, `WP7.2`, `WP7.3` |

> *Ghi chú thiết kế (Contract-First & Single Output Root):*
> - Toàn bộ sản phẩm chạy ra (logs, hình ảnh, báo cáo) đều quy về duy nhất thư mục gốc **`outputs/`** và đã được định nghĩa sẵn hằng đường dẫn trong `src` (`OUTPUTS_DIR`, `LOGS_DIR`, `MOCK_LOGS_DIR`, `FIGURES_DIR`, `REPORT_PATH`) để mọi thành viên import trực tiếp, không lo viết sai đường dẫn tương đối.
> - Mọi hàm huấn luyện (`train_q_learning`, `train_sarsa`) bắt buộc đóng gói đầu ra qua `build_train_result(...)` gồm 7 khóa cố định (`algorithm`, `Q`, `rewards`, `outcomes`, `epsilons`, `steps`, `config`) và vượt qua `validate_train_result(...)` trước khi lưu JSON/CSV.

### 1.5. Technical Constraints
* **Ngôn ngữ & Hệ sinh thái:** Python `>= 3.10` (đã xác nhận chạy chuẩn trên Python `3.11.9` trong `.venv`), dùng `gymnasium>=1.0.0`, `numpy>=1.26.0`, `matplotlib>=3.8.0`, `pyyaml>=6.0.0`, `ipykernel>=6.29.0`, `pytest>=8.0.0`. Hỗ trợ song song cả môi trường local (VS Code `.venv`) và Google Colab.
* **Tách bạch Mã nguồn (`src/`) — Notebook chạy thử (`notebooks/`) — Kết quả (`outputs/`):**
  * Logic thuật toán (`train_q_learning`, `train_sarsa`, `run_all_experiments`, `generate_all_figures`) **luôn viết trong `src/*.py`**.
  * Mỗi WP có một file riêng trong `notebooks/` (`01-exploration.ipynb`, `02-q-learning.ipynb`, `03-sarsa.ipynb`, `04-experiments-viz.ipynb`) để import hàm từ `src/` ra chạy thử & quan sát mà **không ai sửa đè lên notebook của nhau**.
* **Tính tái lập nghiêm ngặt (Reproducibility) & Quy tắc Seed:**
  * Sử dụng `set_seed(seed, env=env)` trả về `np.random.Generator` độc lập.
  * **Cấm tuyệt đối** truyền cùng một `seed` cố định vào `env.reset(seed=seed)` ở mọi episode — chỉ gieo `seed` ở `ep == 0` (`env.reset(seed=seed if ep == 0 else None)`).
* **Quy tắc xử lý thuật toán RL bắt buộc:**
  * **Phá hòa chính xác (Exact Random Tie-Breaking):** Trong `epsilon_greedy`, so sánh bằng `q_row == np.max(q_row)` (không dùng `np.isclose`) để tránh gộp nhầm giá trị Q dương rất nhỏ (vd `1e-11`) với `0.0`.
  * **Phân biệt `terminated` và `truncated`:** Chỉ triệt tiêu giá trị tương lai khi `terminated == True`. Riêng SARSA phải rẽ nhánh tường minh (`if terminated: td_target = r` / `else: a_next = ...`) trước bước cập nhật để tránh `UnboundLocalError`.
  * **Tách bạch 3 kết cục episode:** Dùng `classify_outcome(reward, terminated, truncated)` để phân loại `"win"`, `"hole"`, `"truncated"`.
* **Quy tắc trực quan hóa & Thang đo FrozenLake:**
  * Làm mượt chuỗi reward `0/1` bằng `moving_average(..., window=100, mode="same_length")` (độ phức tạp $O(N)$, giữ nguyên độ dài $N$ để khớp trục X).
  * Thang trục tung của FrozenLake nằm trong đoạn **`[0.0, 1.0]`** *(lưu ý: đồ thị minh họa reward âm `-100..0` ở trang 4 `Lab2.pdf` là của CliffWalking, sơ đồ đầu trang 3 là Offline RL — chỉ mang tính tham khảo khái quát)*.
* **Ràng buộc khóa nền tảng (`AGENTS.md`):** Khóa cứng các tệp lõi `WP1.1` (`src/utils.py`, `src/contract.py`, `tests/test_utils.py`, `configs/hyperparameters.yaml`, `outputs/logs/mock/*`).
* **Phạm vi giới hạn:** Chỉ triển khai Tabular TD Control (Q-Learning & SARSA) trên không gian rời rạc; chưa áp dụng mạng nơ-ron (DQN thuộc Chương 5).

### 1.6. Evaluation Criteria
Bài Lab 2 được đánh giá đạt chuẩn hoàn chỉnh khi đáp ứng đồng thời **tiêu chí học thuật của đề bài**, **tiêu chí kiểm chứng định lượng** và **tiêu chí kỹ thuật nhóm**:

| Hạng mục | Ánh xạ Đề & WP | Tiêu chí đạt (Definition of Done) |
| --- | --- | --- |
| **Nền tảng & Hợp đồng dữ liệu** | Mục tiêu chung / `WP1.1` *(Đã đạt)* | Đủ bộ hàm `utils` & `contract` chuẩn API 5 biến Gymnasium + hằng đường dẫn `outputs/`; bộ mock 5 file JSON + 1 CSV trong `outputs/logs/mock/`; `main.py --smoke-test` chạy sạch; **`12/12` unit tests trong `tests/test_utils.py` PASSED**. |
| **Q-Learning (Off-policy)** | Bài 1 / `WP2.1` | Cài đặt chuẩn `train_q_learning(env, config)` trong `src/q_learning.py` (+ demo ở `notebooks/02-q-learning.ipynb`). Trên `4x4` không trơn (`is_slippery=False`) đạt **`win_rate == 1.0` (100%)**; trên `is_slippery=True` (`10.000` ep) `Q-table` hội tụ và qua `validate_train_result(...)`. |
| **SARSA (On-policy)** | Bài 2 / `WP3.1` | Cài đặt đúng quy trình 7 bước `train_sarsa(env, config)` trong `src/sarsa.py` (+ demo ở `notebooks/03-sarsa.ipynb`). Đạt **`win_rate == 1.0`** trên `is_slippery=False`, hội tụ ổn định trên `is_slippery=True` và qua `validate_train_result(...)`. |
| **Thực nghiệm & So sánh** | Bài 2 / `WP4.1–4.2` | `src/experiments.py` xuất đủ 5 file JSON + `experiment_summary.csv` vào `outputs/logs/` cho `is_slippery=True`, 3 mức `epsilon_decay` (`0.99`, `0.999`, `0.9995`) và case lỗi tham số. Bất biến `win_rate + hole_rate + timeout_rate == 1.0` đúng trên mọi dòng CSV. |
| **Trực quan hóa** | Bài 1–2 / `WP5.1–5.2` | `src/visualize.py` xuất đủ 4 biểu đồ PNG sắc nét vào `outputs/figures/`: Learning Curve Q-Learning vs. SARSA (đã làm mượt), biểu đồ so sánh `epsilon_decay`, biểu đồ case lỗi, và Heatmap `max Q(s, a)` kèm mũi tên `ACTION_ARROWS` (không vẽ mũi tên ở ô `H`/`G`). |
| **Biện luận lý thuyết (Phần C)** | Phần C / `WP6.1–6.2` | `outputs/report.md` trả lời đầy đủ **5 câu hỏi** kèm **dẫn chứng số liệu từ `outputs/logs/experiment_summary.csv` & biểu đồ từ `outputs/figures/`**; nhật ký tham số cập nhật đủ tại `docs/notes.md`. |
| **Tích hợp, QA & Báo cáo Tuần 4** | Toàn bộ / `WP7.1–7.3` | `pytest -v` pass 100%; `python main.py` và `notebooks/05-final-report.ipynb` (`Restart & Run All`) chạy sạch không lỗi; số liệu khớp 3 chiều (Notebook $\leftrightarrow$ Báo cáo $\leftrightarrow$ Slide); hoàn thành tập duyệt Q&A 7 thành viên trước hạn cứng Tuần 4. |

---

## 2. Design

### 2.1. System Architecture
Hệ thống được kiến trúc theo mô hình **6 tầng phân tách theo hợp đồng dữ liệu (*Contract-Driven Layered Architecture*)**, thống nhất 1 gốc đầu ra duy nhất `outputs/` và điều phối qua `main.py`:

```text
+-------------------------------------------------------------------------+
| 1. CONFIGURATION, PATHS & ENVIRONMENT LAYER (WP1.1 — DONE)              |
|    configs/hyperparameters.yaml  -->  src/utils.py                      |
|    OUTPUTS_DIR | LOGS_DIR | MOCK_LOGS_DIR | FIGURES_DIR | REPORT_PATH   |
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
|    | Demo: 02-q-learning.ipynb    |   | Demo: 03-sarsa.ipynb         |  |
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
|    + Failure-case diagnostics  (Entry point: main.py)                   |
|    Saves: outputs/logs/*.json & outputs/logs/experiment_summary.csv     |
|    (Parallel Mock Mirror: outputs/logs/mock/*.json & mock_summary.csv)  |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 4. VISUALIZATION LAYER (WP5.1 & WP5.2)                                  |
|    src/visualize.py (Demo: notebooks/04-experiments-viz.ipynb)          |
|    load_train_result_json() + moving_average() + ACTION_ARROWS Heatmap  |
|    Saves: outputs/figures/01_...png --> 04_...png (dpi >= 150)          |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 5. VERIFICATION & QA LAYER (CROSS-CUTTING — WP1.1, WP2–3, WP7.1)        |
|    tests/test_utils.py (12 tests) + test_q_learning.py + test_sarsa.py  |
|    main.py --smoke-test | notebooks/05-final-report.ipynb (Run All)     |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 6. REPORTING & PRESENTATION LAYER (WP6 & WP7.2–7.3)                     |
|    outputs/report.md (5 Câu Phần C) | docs/notes.md | Slide Lab 2       |
+-------------------------------------------------------------------------+
```

### 2.2. Modules & Work-Package Mapping

| Module / Tệp | Mã WP & Chủ sở hữu | Trạng thái | Vai trò & Chức năng chính | Đầu ra (Rơi vào đâu?) |
| --- | --- | :---: | --- | --- |
| `configs/hyperparameters.yaml` | `WP1.1` — Lê Quốc Thái | ✅ Xong | Cấu hình siêu tham số chuẩn & lưới `epsilon_decay_values`. | Tham số dùng chung |
| `src/utils.py` & `src/contract.py` | `WP1.1` — Lê Quốc Thái | ✅ Xong | Hàm tiện ích lõi, hằng đường dẫn `outputs/`, schema validator, JSON/CSV I/O & sinh mock data. | `outputs/logs/mock/*.json`, `mock_summary.csv` |
| `main.py` & `tests/test_utils.py` | `WP1.1` — Lê Quốc Thái | ✅ Xong | Entry point chạy smoke test / full pipeline và 12 unit tests nền tảng. | `12/12 PASSED`, `notebooks/01-exploration.ipynb` |
| `src/q_learning.py` *(+ `tests/test_q_learning.py`)* | `WP2.1` — Lê Minh Tân | 🚧 Đang ghép | Cài đặt `train_q_learning(env, config) -> dict` (Off-policy TD Control). | Hàm trong `src/q_learning.py` + chạy thử ở `notebooks/02-q-learning.ipynb` |
| `src/sarsa.py` *(+ `tests/test_sarsa.py`)* | `WP3.1` — Lưu Nhựt Tân | 🚧 Đang làm | Cài đặt `train_sarsa(env, config) -> dict` đúng 7 bước SARSA (On-policy). | Hàm trong `src/sarsa.py` + chạy thử ở `notebooks/03-sarsa.ipynb` |
| `src/experiments.py` | `WP4.1–4.2` — Nguyễn Vĩnh Phú | 🚧 Tiếp theo | Chạy kịch bản E1–E4 (`run_all_experiments()`), đánh giá chính sách ở $\varepsilon = 0$. | `outputs/logs/*.json` & `outputs/logs/experiment_summary.csv` |
| `src/visualize.py` | `WP5.1–5.2` — Nguyễn Văn Khải | 🚧 Tiếp theo | Vẽ Learning Curves, Decay sweep, Failure cases & Heatmap Q-table (`generate_all_figures()`). | `outputs/figures/01_...png` → `04_...png` *(+ `notebooks/04-experiments-viz.ipynb`)* |
| `outputs/report.md` & `docs/notes.md` | `WP6.1–6.2` — Võ Thế Đại | 🚧 Tiếp theo | Ghi nhật ký tham số và viết bản biện luận hoàn chỉnh 5 câu Phần C gắn dẫn chứng thật. | `outputs/report.md`, `docs/notes.md` |
| `notebooks/05-final-report.ipynb` & `main.py` | `WP7.1` — Lê Minh Tân *(phối hợp Nhựt Tân)* | 🚧 Kế hoạch | Tích hợp toàn bộ pipeline vào 01 notebook nộp bài chạy `Restart & Run All` sạch + xác minh `python main.py`. | `notebooks/05-final-report.ipynb` + toàn bộ `outputs/` tái lập được |
| Báo cáo PDF/Docx & Slide Lab 2 | `WP7.2–7.3` — Lưu Đình Quyền Anh & Lê Quốc Thái | 🚧 Kế hoạch | Dàn trang báo cáo từ `outputs/report.md`, thiết kế Slide thuyết trình, tập duyệt Q&A 7 thành viên & chốt nộp Tuần 4. | Hồ sơ nộp Lab 2 + Slide thuyết trình |

### 2.3. Experiment Design Matrix (Ma trận Thí nghiệm RL)

| Kịch bản | Mục tiêu kiểm chứng | Cấu hình chính (`configs/hyperparameters.yaml`) | Tệp đầu ra tại `outputs/` |
| --- | --- | --- | --- |
| **E1. Deterministic Sanity Check** | Xác minh công thức cập nhật & giảm $\varepsilon$ không có bug trước khi chạy stochastic. | `map="4x4"`, `is_slippery=False`, `episodes=2000–3000`, `α=0.1`, `γ=0.99`. | Kiểm chứng `win_rate == 1.0` trong `pytest` & `docs/notes.md`. |
| **E2. Q-Learning vs. SARSA (Core)** | So sánh hội tụ, tỉ lệ thắng, tỉ lệ rơi hố và độ an toàn đường đi. | `map="4x4"` *(mở rộng `8x8`)*, `is_slippery=True`, `episodes=10000–20000`, `α=0.1`, `γ=0.99`, `ε_decay=0.9995`. | `outputs/logs/q_learning_4x4_slippery.json`, `outputs/logs/sarsa_4x4_slippery.json`, `outputs/figures/01_learning_curve_comparison.png`, `outputs/figures/04_q_table_heatmap_policy.png`. |
| **E3. Epsilon Decay Sensitivity** | Phân tích cân bằng Exploration vs. Exploitation cho Bài 2 & Câu 3. | `is_slippery=True`, so sánh 3 mức `epsilon_decay ∈ {0.99, 0.999, 0.9995}` (nhanh / vừa / chậm). | `outputs/logs/decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json`, `outputs/figures/02_epsilon_decay_comparison.png`. |
| **E4. Failure Case Diagnostics** | Minh họa thực tế 3 nguyên nhân đồ thị dao động mạnh / không tăng cho Câu 5. | Case A: `α` quá lớn (`0.9` trên môi trường trơn); Case B: `ε` giữ cao hoặc thiếu episodes; Case C: `8x8` trơn với ít episode. | Log đối chiếu trong `outputs/logs/experiment_summary.csv`, `outputs/figures/03_failure_cases_diagnostics.png`. |

### 2.4. Folder Structure

```text
Lab2_FrozenLake/
├── AGENTS.md                                # Quy ước khóa file, phân quyền WP & 5 bẫy RL cho AI Agent
├── README.md                                # Tài liệu tổng quan, hướng dẫn cài đặt & bảng ánh xạ WP -> Output
├── main.py                                  # Entry point chạy smoke test / toàn bộ pipeline Lab 2
├── requirements.txt                         # Danh sách thư viện Python cần thiết
├── .env.example                             # Biến môi trường mẫu (ENV_ID, MAP_NAME, IS_SLIPPERY, RANDOM_SEED)
├── .gitignore                               # Bỏ qua .venv, __pycache__, .env, checkpoints & file nhị phân lớn
│
├── configs/
│   └── hyperparameters.yaml                 # Siêu tham số chuẩn & lưới epsilon_decay [0.99, 0.999, 0.9995]
│
├── docs/
│   ├── Lab2.pdf                             # Đề bài thực hành gốc Chương 2
│   ├── lab2_description.md                  # Tài liệu đặc tả kiến trúc & thiết kế Lab 2 (file này)
│   └── notes.md                             # Nhật ký thử nghiệm siêu tham số & troubleshooting
│
├── notebooks/                               # Notebook chạy thử độc lập cho từng WP (tránh xung đột Git!)
│   ├── 01-exploration.ipynb                 # [WP1.1 - DONE] Khám phá FrozenLake-v1 & Smoke Test nền tảng
│   ├── 02-q-learning.ipynb                  # [WP2.1] Chạy thử & kiểm chứng Bài 1 Q-Learning từ src/q_learning.py
│   ├── 03-sarsa.ipynb                       # [WP3.1] Chạy thử & kiểm chứng Bài 2 SARSA từ src/sarsa.py
│   ├── 04-experiments-viz.ipynb             # [WP4 & WP5] Chạy thực nghiệm, lưu outputs/logs/ & vẽ outputs/figures/
│   └── 05-final-report.ipynb                # [WP7.1 - PLANNED] Notebook tích hợp nộp bài (Restart & Run All)
│
├── src/                                     # Mã nguồn chính (mọi hàm thuật toán đều đặt tại đây)
│   ├── __init__.py                          # Re-export toàn bộ API & hằng số đường dẫn outputs/
│   ├── utils.py                             # [WP1.1 - LOCKED] Đường dẫn outputs/, config, seed, env, epsilon_greedy, evaluate, moving_avg
│   ├── contract.py                          # [WP1.1 - LOCKED] build/validate_train_result, JSON/CSV I/O, mock generator
│   ├── q_learning.py                        # [WP2.1 - PLANNED] Cài đặt train_q_learning(env, config)
│   ├── sarsa.py                             # [WP3.1 - PLANNED] Cài đặt train_sarsa(env, config)
│   ├── experiments.py                       # [WP4   - PLANNED] Chạy ma trận thực nghiệm E1–E4 -> outputs/logs/
│   └── visualize.py                         # [WP5   - PLANNED] Vẽ biểu đồ & Heatmap -> outputs/figures/
│
├── tests/
│   ├── test_utils.py                        # [WP1.1 - LOCKED] 12 unit tests nền tảng (PASSED)
│   ├── test_q_learning.py                   # [WP2.1 - PLANNED] Unit & sanity tests cho Q-Learning
│   └── test_sarsa.py                        # [WP3.1 - PLANNED] Unit & sanity tests cho SARSA
│
└── outputs/                                 # TOÀN BỘ ĐẦU RA CỦA BÀI LAB NẰM TẠI ĐÂY
    ├── logs/                                # [WP4] Log thực nghiệm thật dạng JSON & CSV
    │   ├── mock/                            # [WP1.1 - LOCKED] Dữ liệu giả lập chuẩn schema cho WP5 vẽ thử trước
    │   │   ├── mock_q_learning_4x4.json
    │   │   ├── mock_sarsa_4x4.json
    │   │   ├── mock_decay_0.99.json
    │   │   ├── mock_decay_0.999.json
    │   │   ├── mock_decay_0.9995.json
    │   │   └── mock_summary.csv
    │   ├── q_learning_4x4_slippery.json     # [WP4.1 - PLANNED] Log huấn luyện thật Q-Learning
    │   ├── sarsa_4x4_slippery.json          # [WP4.1 - PLANNED] Log huấn luyện thật SARSA
    │   ├── decay_0.99.json                  # [WP4.2 - PLANNED] Log thử nghiệm epsilon_decay nhanh
    │   ├── decay_0.999.json                 # [WP4.2 - PLANNED] Log thử nghiệm epsilon_decay vừa
    │   ├── decay_0.9995.json                # [WP4.2 - PLANNED] Log thử nghiệm epsilon_decay chậm
    │   └── experiment_summary.csv           # [WP4.1-4.2 - PLANNED] Bảng tổng hợp chỉ số đánh giá
    ├── figures/                             # [WP5 - PLANNED] Toàn bộ biểu đồ PNG nhúng vào báo cáo & slide
    │   ├── 01_learning_curve_comparison.png
    │   ├── 02_epsilon_decay_comparison.png
    │   ├── 03_failure_cases_diagnostics.png
    │   └── 04_q_table_heatmap_policy.png
    └── report.md                            # [WP6] Báo cáo tổng hợp trả lời 5 câu hỏi Phần C
```

### 2.5. Data Flow
Luồng dữ liệu tách biệt pha **Training** (có khám phá $\varepsilon$-greedy) khỏi pha **Evaluation** ($\varepsilon = 0$) và đổ toàn bộ đầu ra về thư mục gốc **`outputs/`**:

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
  (Demo: 02-q-learning.ipynb)     (Demo: 03-sarsa.ipynb)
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
            ┌──────────┴─────────────────────────────┐
            ▼                                        ▼
 [outputs/logs/*.json]                 [outputs/logs/experiment_summary.csv]
 (hoặc outputs/logs/mock/*.json)       (hoặc outputs/logs/mock/mock_summary.csv)
            │                                        │
            ▼ (5. Visualize — src/visualize.py | WP5)│
  load_train_result_json() + moving_average()        │
  + ACTION_ARROWS Heatmap                            │
            │                                        │
            ▼                                        │
 [outputs/figures/*.png]                             │
            └──────────────────┬─────────────────────┘
                               ▼ (6. Analysis & Integration | WP6 & WP7)
              ┌────────────────┼────────────────────┐
              ▼                ▼                    ▼
     outputs/report.md   05-final-report.ipynb   Slide Lab 2 & Q&A
     (5 Câu Phần C)      & main.py (Run All)     (Báo cáo Tuần 4)
```

| Bước | Input | Xử lý chính | Output (Đường dẫn chính xác) |
| --- | --- | --- | --- |
| **1. Nạp cấu hình & Khởi tạo** | `configs/hyperparameters.yaml` | Đọc YAML, chuẩn hóa bằng `extract_train_params()`, cố định seed và tạo `FrozenLake-v1` (API 5 biến). | `params`, `env`, `rng`, hằng `LOGS_DIR` / `FIGURES_DIR` |
| **2. Huấn luyện Thuật toán lõi** | `env`, `params` | Chạy vòng lặp `Q-Learning` (`src/q_learning.py`) và `SARSA` (`src/sarsa.py`) với `epsilon_greedy`, `classify_outcome`. | `result` dict chuẩn 7 khóa (+ demo ở `02/03-*.ipynb`) |
| **3. Kiểm chứng Hợp đồng** | `result` dict | Gọi `build_train_result()` và `validate_train_result()` kiểm tra shape `Q`, tính hữu hạn, nhãn `outcomes`, `epsilons`. | Kết quả hợp lệ sẵn sàng lưu |
| **4. Thực nghiệm & Đánh giá** | `train_q_learning`, `train_sarsa`, lưới tham số | Chạy kịch bản E1–E4 trong `src/experiments.py`, đánh giá ở $\varepsilon = 0$ bằng `evaluate_policy()`, lưu JSON & CSV. | `outputs/logs/*.json`, `outputs/logs/experiment_summary.csv` |
| **5. Trực quan hóa** | `outputs/logs/*.json` *(hoặc `mock/*.json`)* | Làm mượt `rewards` bằng `moving_average()`, vẽ 3 biểu đồ Learning Curve/Diagnostics và Heatmap `ACTION_ARROWS`. | `outputs/figures/01_...png` → `04_...png` |
| **6. Kiểm thử & Tích hợp QA** | Toàn bộ `src/`, `tests/`, `notebooks/`, `main.py` | Chạy `pytest -v`, `python main.py`, kiểm tra `win_rate == 1.0` khi `is_slippery=False`, chạy `Restart & Run All`. | `notebooks/05-final-report.ipynb` & test suite pass 100% |
| **7. Báo cáo & Thuyết trình** | `outputs/figures/*.png`, `outputs/logs/experiment_summary.csv`, `docs/notes.md` | Hoàn thiện 5 câu Phần C, dàn trang báo cáo, thiết kế Slide Lab 2 và tổ chức tập duyệt Q&A 7 thành viên. | `outputs/report.md`, Báo cáo xuất bản & Slide Tuần 4 |
