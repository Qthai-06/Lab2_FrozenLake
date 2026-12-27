# Lab 2: Học tăng cường Đơn tác tử (Single-Agent RL) — Đặc tả Kỹ thuật & Kiến trúc Hệ thống

> **Phiên bản tài liệu:** `2.0` *(Chuẩn Define → Design, đồng bộ với [`README.md`](../README.md))*  
> **Học phần:** Học tăng cường (Mã HP: `127108`) — Thực hành Chương 2 | **Đơn vị:** Nhóm 3  
> **Đề bài gốc:** [`docs/Lab2.pdf`](Lab2.pdf)

---

## 1. Define

### 1.1. Project Name
**Tabular Temporal-Difference RL Benchmark & Analysis Pipeline — FrozenLake Q-Learning vs. SARSA (Lab 2 / Chương 2)**

### 1.2. Problem
Trong Học tăng cường (*Reinforcement Learning — RL*) dạng bảng (*Tabular RL*), tác tử (*agent*) phải học chính sách điều khiển tối ưu hoàn toàn thông qua tương tác thử–sai mà **không biết trước mô hình chuyển trạng thái** $P(s' \mid s, a)$ của môi trường.

Môi trường **FrozenLake-v1** đặt ra hai thách thức kinh điển cho bài toán tìm đường từ ô `START (S)` đến ô `GOAL (G)` mà không rơi xuống hố băng `HOLE (H)`:

1. **Phần thưởng cực thưa (*Sparse Reward*):** Agent chỉ nhận phần thưởng `+1.0` tại đúng thời điểm chạm ô `G`; mọi bước di chuyển khác (kể cả khi rơi xuống hố `H` hay hết bước) đều nhận `0.0`. Nếu chiến lược khám phá ($\varepsilon$-greedy và tốc độ giảm $\varepsilon$) thiết lập kém, `Q-table` sẽ giữ nguyên giá trị `0` hoặc mắc kẹt ở chính sách dưới tối ưu.
2. **Động lực học ngẫu nhiên và rủi ro cao (*Stochastic Dynamics* — `is_slippery=True`):** Hành động dự định có xác suất `1/3` đi đúng hướng và `2/3` trượt sang hai hướng vuông góc. Điều này làm lộ rõ sự khác biệt cốt lõi giữa hai họ thuật toán **Temporal Difference (TD) Control**:
   - **Q-Learning (*Off-policy*):** Cập nhật giá trị dựa trên hành động tối ưu giả định ($\max_{a'} Q(s', a')$), có xu hướng đánh giá lạc quan hơn trên các đường đi sát mép hố.
   - **SARSA (*On-policy*):** Cập nhật giá trị dựa trên chính hành động thực tế $a'$ được chọn bởi chính sách khám phá $\varepsilon$-greedy, từ đó học được lộ trình thận trọng và an toàn hơn trong môi trường rủi ro.

Hệ thống Lab 2 triển khai trọn vẹn chuỗi xử lý tái lập được: **khởi tạo môi trường chuẩn hóa $\rightarrow$ cài đặt độc lập Q-Learning (Bài 1) & SARSA (Bài 2) $\rightarrow$ thực nghiệm đối chiếu khi `is_slippery=True`, khảo sát `epsilon_decay` và chẩn đoán lỗi siêu tham số $\rightarrow$ trực quan hóa Learning Curve & Heatmap chính sách $\rightarrow$ biện luận 5 câu hỏi lý thuyết (Phần C)**, tạo nền tảng chuyển tiếp sang Deep Q-Network ở Chương 5.

#### Mô hình hóa Toán học (MDP & Luật cập nhật TD)
- **MDP rời rạc:** $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$ với $|\mathcal{S}| \in \{16, 64\}$ (`4x4` hoặc `8x8`), $|\mathcal{A}| = 4$ (`0: ← LEFT`, `1: ↓ DOWN`, `2: → RIGHT`, `3: ↑ UP`), $R \in \{0.0, 1.0\}$, $\gamma \in (0, 1)$.
- **Q-Learning (*Off-policy TD Control*):**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[r + \gamma (1 - \mathbb{I}_{\text{terminated}}) \max_{a' \in \mathcal{A}} Q(s', a') - Q(s, a)\Big]$$
- **SARSA (*On-policy TD Control*):**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[r + \gamma (1 - \mathbb{I}_{\text{terminated}}) Q(s', a') - Q(s, a)\Big], \quad a' \sim \pi_{\varepsilon\text{-greedy}}(\cdot \mid s')$$

*(Trong đó $\mathbb{I}_{\text{terminated}} = 1$ chỉ khi chạm `GOAL` hoặc rơi `HOLE`; nếu episode dừng do chạm giới hạn bước `truncated=True` thì vẫn giữ nguyên thành phần bootstrap $\gamma \cdot (\dots)$.)*

### 1.3. Target Users & Target Uses
- **Giảng viên / Hội đồng đánh giá học phần:** Kiểm tra tính đầy đủ, tính tái lập và chiều sâu phân tích của bài thực hành Chương 2 thông qua mã nguồn tách module trong `src/`, entry point `main.py`, bộ kiểm thử tự động `pytest`, notebook tổng hợp `notebooks/05-final-report.ipynb`, bộ biểu đồ PNG (`outputs/figures/`) và báo cáo 5 câu Phần C (`outputs/report.md`).
- **Sinh viên & Người đọc nghiên cứu Tabular RL:** Dùng tài liệu này như bản đặc tả kỹ thuật đầy đủ (*Single Source of Truth*) về kiến trúc phân tầng, hợp đồng dữ liệu I/O, thiết kế thí nghiệm và các bẫy thuật toán phổ biến khi triển khai Q-Learning / SARSA trên Gymnasium.
- **Mục đích sử dụng:** Đối chiếu định lượng giữa *On-policy* và *Off-policy TD Control*, làm bước đệm kiến trúc trước khi mở rộng từ bảng `Q-table` sang mạng nơ-ron xấp xỉ hàm (*Deep Q-Network*).

### 1.4. Inputs / Outputs (I/O)

#### Inputs
| Nguồn đầu vào | Đường dẫn / Nguồn | Mô tả chi tiết | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Môi trường FrozenLake-v1** | `gymnasium.make("FrozenLake-v1")` | Lưới băng rời rạc `4x4` (16 ô) và mở rộng `8x8` (64 ô), 4 hành động, hỗ trợ `is_slippery=False/True`. | Dùng API 5 biến `(next_state, reward, terminated, truncated, info)` của Gymnasium `>= 1.0`. Môi trường sinh động bằng code nên không cần thư mục `data/` tĩnh. |
| **Cấu hình siêu tham số** | `configs/hyperparameters.yaml` | Tập trung tham số môi trường, huấn luyện (`alpha=0.1`, `gamma=0.99`, `num_episodes=10000`, `epsilon_decay=0.9995`), lưới sweep `[0.99, 0.999, 0.9995]` và đánh giá (`eval_episodes=1000`, `moving_avg_window=100`). | Đọc qua `load_config()` và chuẩn hóa bằng `extract_train_params()` để hỗ trợ cả dict lồng lẫn dict phẳng. |
| **Dữ liệu kiểm thử nhanh (Mock)** | `outputs/logs/mock/*.json`, `mock_summary.csv` | 5 tệp JSON mẫu (2.000 episodes/tệp + `Q-table` 16×4) và bảng CSV tổng hợp đạt chuẩn schema. | Phục vụ kiểm tra nhanh `main.py --smoke-test` và unit test pipeline trực quan hóa (`tests/test_visualize.py`) mà không cần huấn luyện lại. |
| **Biến môi trường mẫu** | `.env.example` | Khai báo các tham số mặc định (`ENV_ID`, `MAP_NAME`, `IS_SLIPPERY`, `RANDOM_SEED`). | Chỉ dùng đồng bộ thiết lập cục bộ, không chứa thông tin nhạy cảm. |

#### Outputs *(Tập trung 100% tại thư mục gốc `outputs/`)*
| Loại đầu ra | Đường dẫn chuẩn (Hằng số trong `src`) | Nội dung chi tiết |
| :--- | :--- | :--- |
| **Log thực nghiệm chuẩn Schema** | `outputs/logs/` (`LOGS_DIR`) | 8 tệp JSON (`q_learning_4x4_slippery.json`, `sarsa_4x4_slippery.json`, `decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json`, `failure_high_alpha.json`, `failure_low_episodes.json`, `failure_high_epsilon.json`) và bảng tổng hợp `experiment_summary.csv` (`win_rate`, `hole_rate`, `timeout_rate`, `avg_steps`). |
| **Biểu đồ trực quan (PNG)** | `outputs/figures/` (`FIGURES_DIR`) | 4 biểu đồ chuẩn học thuật (`dpi=150`): `01_learning_curve_comparison.png`, `02_epsilon_decay_comparison.png`, `03_failure_cases_diagnostics.png`, `04_q_table_heatmap_policy.png`. |
| **Báo cáo tổng hợp Phần C** | `outputs/report.md` (`REPORT_PATH`) | Bản biện luận học thuật đầy đủ **5 câu hỏi Phần C** dẫn chứng số liệu từ `outputs/logs/experiment_summary.csv` và biểu đồ từ `outputs/figures/`. *(Nhật ký chạy thử nghiệm lưu tại `docs/notes.md`.)* |
| **Notebook tích hợp & Pipeline** | `notebooks/05-final-report.ipynb` & `main.py` | 01 notebook tổng hợp chạy `Restart & Run All` sạch trên cả VS Code local lẫn Google Colab cùng entry point `python main.py` tái lập trọn bộ đầu ra. |

> **Thiết kế Contract-First & Single Output Root:**
> - Toàn bộ sản phẩm chạy ra (logs, hình ảnh, báo cáo) đều tập trung tại thư mục gốc **`outputs/`**, truy cập qua 5 hằng đường dẫn trong `src` (`OUTPUTS_DIR`, `LOGS_DIR`, `MOCK_LOGS_DIR`, `FIGURES_DIR`, `REPORT_PATH`) nhằm loại bỏ lỗi đường dẫn tương đối.
> - Mọi hàm huấn luyện (`train_q_learning`, `train_sarsa`) bắt buộc đóng gói đầu ra qua `build_train_result(...)` gồm 7 khóa cố định (`algorithm`, `Q`, `rewards`, `outcomes`, `epsilons`, `steps`, `config`) và vượt qua `validate_train_result(...)` trước khi ghi JSON/CSV.

### 1.5. Technical Constraints
- **Ngôn ngữ & Môi trường:** Python `>= 3.10` (kiểm chứng trên Python `3.11.9` trong `.venv`), dùng `gymnasium>=1.0.0`, `numpy>=1.26.0`, `matplotlib>=3.8.0`, `pyyaml>=6.0.0`, `ipykernel>=6.29.0`, `pytest>=8.0.0`. Hỗ trợ song song VS Code cục bộ và Google Colab.
- **Tách bạch Mã nguồn (`src/`) — Notebook (`notebooks/`) — Đầu ra (`outputs/`):** Toàn bộ logic thuật toán, thực nghiệm và trực quan hóa đặt trong `src/*.py`; các notebook trong `notebooks/` chỉ import hàm từ `src/` để chạy thử, kiểm chứng và trình bày.
- **Tính tái lập nghiêm ngặt (*Reproducibility*) & Quy tắc Seed:** Dùng `set_seed(seed, env=env)` trả về `np.random.Generator` độc lập. Chỉ gieo seed ở tập đầu tiên (`env.reset(seed=seed if ep == 0 else None)`), tuyệt đối không truyền cùng 1 `seed` cố định ở mọi episode để tránh lặp lại đúng 1 quỹ đạo ngẫu nhiên.
- **Các quy tắc cài đặt RL cốt lõi:**
  - **Phá hòa ngẫu nhiên chính xác (*Exact Random Tie-Breaking*):** Trong `epsilon_greedy`, so sánh bằng `q_row == np.max(q_row)` (không dùng `np.isclose`) để tránh thiên lệch hướng `0 (LEFT)` khi bảng `Q` toàn `0` và tránh gộp nhầm giá trị Q dương rất nhỏ với `0.0`.
  - **Phân biệt `terminated` và `truncated`:** Chỉ triệt tiêu giá trị tương lai khi `terminated == True`. Riêng SARSA rẽ nhánh tường minh trước khi chọn $a'$ để tránh lỗi `UnboundLocalError`.
  - **Tách bạch 3 kết cục episode:** Dùng `classify_outcome(reward, terminated, truncated)` phân loại `"win"`, `"hole"`, `"truncated"`, không gộp nhầm `"truncated"` vào `"hole"`.
- **Trực quan hóa & Thang đo FrozenLake:** Làm mượt chuỗi reward nhị phân `0/1` bằng `moving_average(..., mode="same_length")` ($O(N)$, khớp thẳng trục X `1..N`). Trục tung của FrozenLake nằm trong **`[0.0, 1.0]`** *(khác với đồ thị minh họa CliffWalking có reward âm `-100..0` ở trang 4 `Lab2.pdf`)*.
- **Phạm vi giới hạn:** Tập trung vào Tabular TD Control trên không gian rời rạc; các phương pháp xấp xỉ hàm bằng mạng nơ-ron (DQN) thuộc phạm vi Chương 5.

### 1.6. Evaluation Criteria
| Hạng mục đánh giá | Ánh xạ yêu cầu đề bài | Tiêu chí đạt (*Definition of Done*) |
| :--- | :--- | :--- |
| **Nền tảng & Hợp đồng dữ liệu** | Thiết lập môi trường & tái lập | Đủ bộ `utils` & `contract` chuẩn API 5 biến Gymnasium + hằng đường dẫn `outputs/`; `main.py --smoke-test` chạy sạch; `tests/test_utils.py` pass `12/12`. |
| **Q-Learning (*Off-policy*)** | Bài 1 | `train_q_learning(env, config)` trong `src/q_learning.py` đạt **`win_rate == 1.0`** (`avg_steps == 6.0`) trên `4x4` không trơn; hội tụ trên `is_slippery=True`; pass `tests/test_q_learning.py` (`3/3`). |
| **SARSA (*On-policy*)** | Bài 2 | `train_sarsa(env, config)` trong `src/sarsa.py` cài đúng 7 bước SARSA; đạt **`win_rate == 1.0`** khi không trơn; tách bạch `truncated` khỏi `hole`; pass `tests/test_sarsa.py` (`4/4`). |
| **Thực nghiệm & Đối chiếu** | Bài 2 & Câu 3, 5 | `src/experiments.py` xuất đủ 8 file JSON + `experiment_summary.csv` vào `outputs/logs/`; bất biến `win_rate + hole_rate + timeout_rate == 1.0` đúng trên mọi dòng; pass `tests/test_experiments.py`. |
| **Trực quan hóa** | Bài 1–2 & Câu 3, 4, 5 | `src/visualize.py` xuất đủ 4 ảnh PNG (`dpi=150`) vào `outputs/figures/` với trục X khớp `1..N`, trục Y cố định `[0, 1]` và Heatmap `ACTION_ARROWS` không vẽ mũi tên ở ô `H`/`G`; pass `tests/test_visualize.py` (`2/2`). |
| **Biện luận lý thuyết** | Phần C (5 câu hỏi) | `outputs/report.md` trả lời đầy đủ 5 câu hỏi kèm dẫn chứng số liệu từ `experiment_summary.csv` và hình ảnh từ `outputs/figures/`; nhật ký siêu tham số cập nhật đầy đủ trong `docs/notes.md`. |
| **Tích hợp & Kiểm định cuối** | Toàn bài Lab 2 | Toàn bộ bộ kiểm thử `pytest -v` pass **`22/22`**; `python main.py` và `notebooks/05-final-report.ipynb` (`Restart & Run All`) chạy sạch không lỗi; số liệu nhất quán giữa Code, Báo cáo và Slide. |

---

## 2. Design

### 2.1. System Architecture
Hệ thống được thiết kế theo **kiến trúc phân lớp 6 tầng hướng hợp đồng (*Contract-Driven Layered Architecture*)**, thống nhất một thư mục đầu ra duy nhất `outputs/` và điều phối qua `main.py`:

![Kiến trúc Hệ thống 6 Tầng — Lab 2 FrozenLake](assets/01_system_architecture.png)

### 2.2. Module Specification

| Module / Tệp | Tầng kiến trúc | API & Chức năng chính | Sản phẩm đầu ra |
| :--- | :--- | :--- | :--- |
| `configs/hyperparameters.yaml` | Configuration | Định nghĩa siêu tham số môi trường, huấn luyện, lưới `epsilon_decay_values` và tham số đánh giá. | Tham số dùng chung toàn hệ thống |
| `src/utils.py` | Environment & Utils | `load_config`, `extract_train_params`, `set_seed`, `make_env`, `classify_outcome`, `greedy_action`, `epsilon_greedy`, `evaluate_policy`, `moving_average`, hằng đường dẫn `outputs/`. | Tiện ích lõi & đường dẫn tập trung |
| `src/contract.py` | Contract & I/O | `build_train_result`, `validate_train_result`, `save/load_train_result_json`, `save_episodes_csv`, `save_summary_csv`, `generate_mock_train_result`. | Chuẩn dữ liệu 7 khóa & bộ `outputs/logs/mock/*` |
| `src/q_learning.py` | Core RL Algorithm | `train_q_learning(env, config)` — Off-policy TD Control với $\max_{a'} Q(s', a')$. | Dict chuẩn 7 khóa *(demo tại `02-q-learning.ipynb`)* |
| `src/sarsa.py` | Core RL Algorithm | `train_sarsa(env, config)` — On-policy TD Control theo quy trình 7 bước với $Q(s', a')$. | Dict chuẩn 7 khóa *(demo tại `03-sarsa.ipynb`)* |
| `src/experiments.py` | Experimentation | `run_all_experiments()` điều phối so sánh baseline, sweep `epsilon_decay` và 3 case lỗi siêu tham số, đánh giá ở $\varepsilon = 0$. | 8 tệp `outputs/logs/*.json` & `experiment_summary.csv` |
| `src/visualize.py` | Visualization | `generate_all_figures()` vẽ Learning Curve (MA200), Epsilon Decay 2 panel, Failure Cases (MA100 + cột `std`) và Q-Table Heatmap. | `outputs/figures/01_...png` → `04_...png` |
| `main.py` | Orchestrator | Entry point hỗ trợ `--smoke-test` và chạy trọn bộ pipeline thực nghiệm $\rightarrow$ trực quan hóa. | Tự động tái tạo `outputs/logs/` & `outputs/figures/` |
| `tests/test_*.py` | Verification | 5 bộ kiểm thử (`test_utils`, `test_q_learning`, `test_sarsa`, `test_experiments`, `test_visualize`). | `22/22` unit & integration tests PASSED |
| `outputs/report.md` & `docs/notes.md` | Reporting | Biện luận học thuật 5 câu hỏi Phần C gắn dẫn chứng số liệu/biểu đồ và nhật ký thực nghiệm. | Báo cáo hoàn chỉnh & tài liệu tham chiếu |

### 2.3. Experiment Design Matrix (Ma trận Thí nghiệm RL)

| Kịch bản | Mục tiêu kiểm chứng | Cấu hình chính (`configs/hyperparameters.yaml`) | Tệp đầu ra tại `outputs/` |
| :--- | :--- | :--- | :--- |
| **E1. Deterministic Sanity Check** | Xác minh công thức cập nhật & lịch giảm $\varepsilon$ không có lỗi trước khi chạy stochastic. | `map="4x4"`, `is_slippery=False`, `episodes=2000–3000`, $\alpha=0.1$, $\gamma=0.99$. | Kiểm chứng `win_rate == 1.0`, `avg_steps == 6.0` trong `pytest` & `docs/notes.md`. |
| **E2. Q-Learning vs. SARSA (Core)** | Đối chiếu tốc độ hội tụ, tỷ lệ thắng, tỷ lệ rơi hố và độ an toàn chính sách. | `map="4x4"` *(hỗ trợ mở rộng `8x8`)*, `is_slippery=True`, `episodes=10000`, $\alpha=0.1$, $\gamma=0.99$, `ε_decay=0.9995`. | `logs/q_learning_4x4_slippery.json`, `logs/sarsa_4x4_slippery.json`, `figures/01_learning_curve_comparison.png`, `figures/04_q_table_heatmap_policy.png`. |
| **E3. Epsilon Decay Sensitivity** | Phân tích đánh đổi *Exploration vs. Exploitation* cho Bài 2 & Câu 3. | `is_slippery=True`, so sánh 3 mức `epsilon_decay ∈ {0.99, 0.999, 0.9995}` (nhanh / vừa / chậm). | `logs/decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json`, `figures/02_epsilon_decay_comparison.png`. |
| **E4. Failure Case Diagnostics** | Chẩn đoán trực quan 3 nguyên nhân đồ thị dao động mạnh / không tăng cho Câu 5. | **Case 1 (`failure_high_alpha`):** $\alpha = 0.9$ (dao động Q-value mạnh); **Case 2 (`failure_low_episodes`):** `num_episodes = 500` (thiếu tập, chưa kịp hội tụ); **Case 3 (`failure_high_epsilon`):** $\varepsilon_{\min} = 0.5$ (khám phá quá cao, không ổn định). | `logs/failure_high_alpha.json`, `failure_low_episodes.json`, `failure_high_epsilon.json`, `logs/experiment_summary.csv`, `figures/03_failure_cases_diagnostics.png`. |

### 2.4. Folder Structure

```text
Lab2_FrozenLake/
├── README.md                                # Tổng quan bài Lab 2 & hướng dẫn cài đặt, thực thi
├── main.py                                  # Entry point chạy smoke test / toàn bộ pipeline Lab 2
├── requirements.txt                         # Danh sách thư viện Python cần thiết
├── .env.example                             # Biến môi trường mẫu (ENV_ID, MAP_NAME, IS_SLIPPERY, RANDOM_SEED)
├── .gitignore                               # Bỏ qua .venv, __pycache__, .env & tệp tạm
│
├── configs/
│   └── hyperparameters.yaml                 # Siêu tham số chuẩn & lưới epsilon_decay [0.99, 0.999, 0.9995]
│
├── docs/
│   ├── assets/                              # Sơ đồ kiến trúc hệ thống & luồng dữ liệu độ phân giải cao (PNG)
│   │   ├── 01_system_architecture.png
│   │   └── 02_data_flow.png
│   ├── Lab2.pdf                             # Đề bài thực hành gốc Chương 2
│   ├── lab2_description.md                  # Tài liệu đặc tả kiến trúc & thiết kế Lab 2 (file này)
│   ├── q_learning.md                        # Đặc tả chi tiết thuật toán Q-Learning
│   ├── visualize.md                         # Mô tả thiết kế 4 biểu đồ trực quan hóa
│   ├── checklist_mastery.md                 # Bộ checklist ôn tập bài toán, kiến trúc & Q&A
│   └── notes.md                             # Nhật ký thử nghiệm siêu tham số & troubleshooting
│
├── notebooks/
│   ├── 01-exploration.ipynb                 # Khám phá FrozenLake-v1 & kiểm tra API 5 biến
│   ├── 02-q-learning.ipynb                  # Chạy thử & kiểm chứng Bài 1 Q-Learning
│   ├── 03-sarsa.ipynb                       # Chạy thử & kiểm chứng Bài 2 SARSA
│   ├── 04-experiments-viz.ipynb             # Thực nghiệm so sánh & trực quan hóa 4 biểu đồ
│   └── 05-final-report.ipynb                # Notebook tích hợp nộp bài (Restart & Run All)
│
├── src/
│   ├── __init__.py                          # Export toàn bộ API & hằng số đường dẫn outputs/
│   ├── utils.py                             # Đường dẫn outputs/, config, seed, env, epsilon_greedy, evaluate, moving_average
│   ├── contract.py                          # build/validate_train_result, JSON/CSV I/O, sinh dữ liệu kiểm thử mock
│   ├── q_learning.py                        # Thuật toán train_q_learning(env, config)
│   ├── sarsa.py                             # Thuật toán train_sarsa(env, config)
│   ├── experiments.py                       # Ma trận thực nghiệm E1–E4 -> outputs/logs/
│   └── visualize.py                         # Vẽ 4 biểu đồ PNG & Heatmap -> outputs/figures/
│
├── tests/
│   ├── test_utils.py                        # 12 unit tests cho nền tảng, contract và bất biến môi trường
│   ├── test_q_learning.py                   # 3 unit & sanity tests cho Q-Learning
│   ├── test_sarsa.py                        # 4 unit & sanity tests cho SARSA
│   ├── test_experiments.py                  # 1 integration test cho pipeline thực nghiệm
│   └── test_visualize.py                    # 2 tests sinh biểu đồ từ dữ liệu kiểm thử mock & dữ liệu thật
│
└── outputs/                                 # Toàn bộ sản phẩm đầu ra tập trung tại đây
    ├── logs/
    │   ├── mock/                            # Dữ liệu kiểm thử chuẩn schema cho smoke test & unit test
    │   │   ├── mock_q_learning_4x4.json
    │   │   ├── mock_sarsa_4x4.json
    │   │   ├── mock_decay_0.99.json
    │   │   ├── mock_decay_0.999.json
    │   │   ├── mock_decay_0.9995.json
    │   │   └── mock_summary.csv
    │   ├── q_learning_4x4_slippery.json     # Log huấn luyện Q-Learning (4x4, is_slippery=True)
    │   ├── sarsa_4x4_slippery.json          # Log huấn luyện SARSA (4x4, is_slippery=True)
    │   ├── decay_0.99.json                  # Log thử nghiệm epsilon_decay nhanh
    │   ├── decay_0.999.json                 # Log thử nghiệm epsilon_decay vừa
    │   ├── decay_0.9995.json                # Log thử nghiệm epsilon_decay chậm
    │   ├── failure_high_alpha.json          # Case lỗi alpha = 0.9
    │   ├── failure_low_episodes.json        # Case lỗi num_episodes = 500
    │   ├── failure_high_epsilon.json        # Case lỗi epsilon_min = 0.5
    │   └── experiment_summary.csv           # Bảng tổng hợp chỉ số đánh giá (8 kịch bản)
    ├── figures/
    │   ├── 01_learning_curve_comparison.png
    │   ├── 02_epsilon_decay_comparison.png
    │   ├── 03_failure_cases_diagnostics.png
    │   └── 04_q_table_heatmap_policy.png
    └── report.md                            # Báo cáo tổng hợp trả lời 5 câu hỏi Phần C
```

### 2.5. Data Flow
Luồng dữ liệu tách biệt rõ pha **Training** (khám phá $\varepsilon$-greedy) khỏi pha **Evaluation** (tham lam $\varepsilon = 0$) và tập trung toàn bộ kết quả về thư mục `outputs/`:

![Luồng Dữ liệu End-to-End — Lab 2 FrozenLake](assets/02_data_flow.png)

| Bước | Input | Xử lý chính | Output (Đường dẫn chính xác) |
| :--- | :--- | :--- | :--- |
| **1. Nạp cấu hình & Khởi tạo** | `configs/hyperparameters.yaml` | Đọc YAML, chuẩn hóa bằng `extract_train_params()`, cố định seed và khởi tạo `FrozenLake-v1` (API 5 biến). | `params`, `env`, `rng`, hằng `LOGS_DIR` / `FIGURES_DIR` |
| **2. Huấn luyện Thuật toán lõi** | `env`, `params` | Chạy vòng lặp `train_q_learning` và `train_sarsa` với `epsilon_greedy`, `classify_outcome`. | `result` dict chuẩn 7 khóa |
| **3. Kiểm chứng Hợp đồng** | `result` dict | Gọi `build_train_result()` và `validate_train_result()` kiểm tra shape `Q`, tính hữu hạn, nhãn `outcomes`, $\varepsilon \in [0, 1]$. | Kết quả hợp lệ sẵn sàng lưu trữ |
| **4. Thực nghiệm & Đánh giá** | `train_q_learning`, `train_sarsa`, lưới tham số | Chạy ma trận thí nghiệm E1–E4 trong `src/experiments.py`, đánh giá ở $\varepsilon = 0$ bằng `evaluate_policy()`, lưu JSON & CSV. | 8 tệp `outputs/logs/*.json`, `outputs/logs/experiment_summary.csv` |
| **5. Trực quan hóa** | `outputs/logs/*.json` *(hoặc `mock/*.json`)* | Làm mượt `rewards` bằng `moving_average()`, vẽ 3 biểu đồ Learning Curve/Diagnostics và Heatmap `ACTION_ARROWS`. | `outputs/figures/01_...png` → `04_...png` |
| **6. Kiểm thử & Tích hợp** | Toàn bộ `src/`, `tests/`, `notebooks/`, `main.py` | Chạy `pytest -v` (`22/22` tests), `python main.py --smoke-test` và `Restart & Run All` trên notebook tổng hợp. | `notebooks/05-final-report.ipynb` & bộ test pass 100% |
| **7. Báo cáo & Trình bày** | `outputs/figures/*.png`, `outputs/logs/experiment_summary.csv`, `docs/notes.md` | Hoàn thiện biện luận 5 câu Phần C, dàn trang báo cáo và thiết kế Slide thuyết trình. | `outputs/report.md` & hồ sơ nộp Lab 2 |
