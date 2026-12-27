# Lab 2: Single-Agent Reinforcement Learning — FrozenLake (Q-Learning & SARSA)

> **Học phần:** Học tăng cường (Mã HP: `127108`) — Thực hành Chương 2 | **Đơn vị:** Nhóm 3  
> **Tech Stack:** Python `3.10+`, Gymnasium (`FrozenLake-v1`), NumPy, Matplotlib, PyYAML, Pytest, Jupyter Notebook

---

## 1. Tổng quan bài toán & Mục tiêu

### 1.1. Bài toán FrozenLake-v1
**FrozenLake-v1** là bài toán Học tăng cường đơn tác tử (*Single-Agent RL*) dạng bảng (*Tabular RL*), được mô hình hóa dưới dạng Markov Decision Process (MDP) rời rạc $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$:

- **Không gian trạng thái ($\mathcal{S}$):** Lưới băng `4×4` (`16` trạng thái) hoặc mở rộng `8×8` (`64` trạng thái), gồm các ô `S` (Start), `F` (Frozen), `H` (Hole) và `G` (Goal).
- **Không gian hành động ($\mathcal{A}$):** `4` hướng di chuyển rời rạc (`0: ← LEFT`, `1: ↓ DOWN`, `2: → RIGHT`, `3: ↑ UP`).
- **Hai thách thức cốt lõi:**
  1. **Phần thưởng cực thưa (*Sparse Reward*):** Agent chỉ nhận phần thưởng `+1.0` tại đúng bước chạm đích `G`; mọi bước di chuyển khác (kể cả rơi xuống hố `H` hay hết bước) đều nhận `0.0`.
  2. **Động lực học ngẫu nhiên (*Stochastic Dynamics*, `is_slippery=True`):** Hành động dự định có xác suất `1/3` đi đúng hướng và `2/3` trượt sang hai hướng vuông góc, làm lộ rõ sự khác biệt về độ an toàn giữa chiến lược *Off-policy* và *On-policy*.

### 1.2. Mục tiêu của Lab 2
- Biểu diễn và giải bài toán RL rời rạc bằng bảng giá trị `Q-table` trên môi trường `FrozenLake-v1` chuẩn API 5 biến của Gymnasium (`>= 1.0`).
- Cài đặt và kiểm chứng độc lập hai thuật toán **Temporal Difference (TD) Control**: **Q-Learning** (*Off-policy*) và **SARSA** (*On-policy*).
- Áp dụng chiến lược khám phá **$\varepsilon$-greedy** với lịch suy giảm hàm mũ (*Exponential Epsilon Decay*) và khảo sát tác động của tốc độ giảm $\varepsilon$ đến cân bằng *Exploration – Exploitation*.
- So sánh thực nghiệm định lượng giữa Q-Learning và SARSA trên môi trường băng trơn (`is_slippery=True`), đồng thời chẩn đoán các trường hợp lỗi siêu tham số.
- Trực quan hóa **Learning Curve** (đã làm mượt bằng *Moving Average*), **Heatmap $\max_a Q(s, a)$ kèm chính sách tối ưu** và biện luận đầy đủ 5 câu hỏi lý thuyết (Phần C).

---

## 2. Phương pháp & Thuật toán

Cả hai thuật toán cùng sử dụng chính sách khám phá **$\varepsilon$-greedy** (phá hòa ngẫu nhiên chính xác với `q_row == np.max(q_row)` và giảm $\varepsilon$ sau mỗi episode theo $\varepsilon \leftarrow \max(\varepsilon_{\min}, \varepsilon \cdot \varepsilon_{\text{decay}})$), nhưng khác nhau ở mục tiêu cập nhật TD (*TD Target*):

- **Q-Learning (Off-policy TD Control):**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[r + \gamma (1 - \mathbb{I}_{\text{terminated}}) \max_{a' \in \mathcal{A}} Q(s', a') - Q(s, a)\Big]$$

- **SARSA (On-policy TD Control):**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[r + \gamma (1 - \mathbb{I}_{\text{terminated}}) Q(s', a') - Q(s, a)\Big], \quad a' \sim \pi_{\varepsilon\text{-greedy}}(\cdot \mid s')$$

> *Lưu ý kỹ thuật:* Chỉ triệt tiêu thành phần giá trị tương lai khi `terminated == True` (chạm đích `G` hoặc rơi hố `H`). Khi episode dừng do chạm giới hạn bước (`truncated == True`), thành phần bootstrap $\gamma \cdot (\dots)$ vẫn được giữ nguyên.

| Tiêu chí | Q-Learning | SARSA |
| :--- | :--- | :--- |
| **Phân loại** | *Off-policy* TD Control | *On-policy* TD Control |
| **Behavior vs. Target policy** | Behavior: $\varepsilon$-greedy; Target: tham lam ($\max_{a'}$) | Behavior & Target trùng nhau ($\varepsilon$-greedy) |
| **Xu hướng trên môi trường rủi ro** | Lạc quan hơn, ưu tiên giá trị kỳ vọng tối ưu giả định | Thận trọng hơn, tính trực tiếp rủi ro khám phá/trượt băng vào $Q$ |

---

## 3. Cấu trúc dự án

![Kiến trúc Hệ thống 6 Tầng — Lab 2 FrozenLake](docs/assets/01_system_architecture.png)

```text
Lab2_FrozenLake/
├── README.md                                # Tổng quan bài Lab 2 & hướng dẫn sử dụng (file này)
├── main.py                                  # Entry point chạy smoke test và toàn bộ pipeline thực nghiệm – trực quan hóa
├── requirements.txt                         # Danh sách thư viện Python cần thiết
├── .env.example                             # Biến môi trường mẫu (ENV_ID, MAP_NAME, IS_SLIPPERY, RANDOM_SEED)
├── configs/
│   └── hyperparameters.yaml                 # Cấu hình siêu tham số chuẩn & lưới thử nghiệm epsilon_decay
├── src/
│   ├── __init__.py                          # Export API cốt lõi & các hằng số đường dẫn outputs/
│   ├── utils.py                             # Tạo môi trường FrozenLake, seed, epsilon-greedy, đánh giá chính sách, moving average
│   ├── contract.py                          # Chuẩn hóa schema kết quả huấn luyện và đọc/ghi JSON, CSV
│   ├── q_learning.py                        # Cài đặt thuật toán Q-Learning (Off-policy)
│   ├── sarsa.py                             # Cài đặt thuật toán SARSA (On-policy, 7 bước)
│   ├── experiments.py                       # Điều phối chạy các kịch bản thực nghiệm & đánh giá ở epsilon = 0
│   └── visualize.py                         # Sinh 4 biểu đồ Learning Curve, Epsilon Decay, Failure Cases & Q-Table Heatmap
├── notebooks/
│   ├── 01-exploration.ipynb                 # Khám phá môi trường FrozenLake-v1 & kiểm tra API
│   ├── 02-q-learning.ipynb                  # Chạy thử và kiểm chứng Q-Learning
│   ├── 03-sarsa.ipynb                       # Chạy thử và kiểm chứng SARSA
│   ├── 04-experiments-viz.ipynb             # Thực nghiệm so sánh và trực quan hóa 4 biểu đồ
│   └── 05-final-report.ipynb                # Notebook tổng hợp nộp bài
├── tests/
│   ├── test_utils.py                        # Kiểm thử hàm tiện ích, contract và bất biến môi trường
│   ├── test_q_learning.py                   # Kiểm thử hội tụ không trơn, schema và tính tái lập cho Q-Learning
│   ├── test_sarsa.py                        # Kiểm thử hội tụ, tách outcome truncated/hole và tính tái lập cho SARSA
│   ├── test_experiments.py                  # Kiểm thử tích hợp pipeline xuất log và bảng tổng hợp CSV
│   └── test_visualize.py                    # Kiểm thử sinh đầy đủ các biểu đồ PNG
├── outputs/
│   ├── logs/                                # Log chi tiết JSON của các kịch bản & bảng experiment_summary.csv
│   ├── figures/                             # 4 biểu đồ PNG (01_learning_curve → 04_q_table_heatmap_policy)
│   └── report.md                            # Báo cáo biện luận 5 câu hỏi lý thuyết (Phần C)
└── docs/
    ├── assets/                              # Sơ đồ kiến trúc hệ thống & luồng dữ liệu (PNG)
    ├── Lab2.pdf                             # Đề bài thực hành gốc Chương 2
    ├── lab2_description.md                  # Đặc tả kiến trúc hệ thống & ma trận thực nghiệm
    └── notes.md                             # Nhật ký thực nghiệm siêu tham số & ghi chú kỹ thuật
```

---

## 4. Yêu cầu hệ thống & Hướng dẫn chạy

### 4.1. Yêu cầu hệ thống
- **Python `>= 3.10`** (khuyến nghị Python `3.11`)
- Các gói thư viện khai báo trong [`requirements.txt`](requirements.txt): `gymnasium`, `numpy`, `matplotlib`, `pyyaml`, `ipykernel`, `pytest`
- Chạy cục bộ trên VS Code (`.venv`) hoặc trên Google Colab

### 4.2. Cài đặt & Thực thi (PowerShell trên Windows)

```powershell
# 1. Clone dự án và khởi tạo môi trường ảo
git clone https://github.com/Qthai-06/Lab2_FrozenLake.git
cd Lab2_FrozenLake
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Chạy toàn bộ bộ kiểm thử tự động & smoke test môi trường
pytest -v
python main.py --smoke-test

# 3. Chạy trọn bộ pipeline (huấn luyện thực nghiệm -> xuất logs -> vẽ 4 biểu đồ)
python main.py
```

---

## 5. Kết quả thực nghiệm nổi bật & Tài liệu liên quan

### 5.1. Tóm tắt kết quả chính (`4×4`, `seed = 42`, $\alpha = 0.1$, $\gamma = 0.99$)
- **Kiểm chứng bản đồ tất định (`is_slippery=False`, 3.000 tập):** Cả **Q-Learning** và **SARSA** đều đạt tỷ lệ thắng tuyệt đối **`100%` (`win_rate = 1.0`)** với số bước tối ưu **`6.0` bước/tập**.
- **So sánh trên mặt băng trơn (`is_slippery=True`, 10.000 tập train, 1.000 tập eval ở $\varepsilon = 0$):**
  - **Q-Learning:** `72.4%` thắng | `16.5%` rơi hố | `11.1%` hết bước (`avg_steps = 44.03`).
  - **SARSA:** `74.4%` thắng | `16.0%` rơi hố | `9.6%` hết bước (`avg_steps = 43.98`) — đạt hiệu suất nhỉnh hơn và an toàn hơn nhẹ.
- **Khảo sát `epsilon_decay` (`0.99`, `0.999`, `0.9995`):** Mức `0.999` cân bằng *Exploration – Exploitation* tốt nhất (`74.4%` thắng, `16.0%` rơi hố), trong khi `0.99` giảm quá nhanh nên ngừng khám phá sớm và có tỷ lệ rơi hố cao nhất (`22.7%`).
- **Chẩn đoán lỗi & Kiểm thử tự động:** Hoàn tất phân tích 3 trường hợp lỗi siêu tham số ($\alpha = 0.9$, $\varepsilon_{\min} = 0.5$, `500` episodes) cùng toàn bộ **`22/22` unit & integration tests PASSED**.

### 5.2. Liên kết tài liệu & Sản phẩm đầu ra
- **Bảng tổng hợp số liệu thực nghiệm:** [`outputs/logs/experiment_summary.csv`](outputs/logs/experiment_summary.csv)
- **Thư mục 4 biểu đồ trực quan (PNG):** [`outputs/figures/`](outputs/figures/)
- **Báo cáo 5 câu hỏi Phần C:** [`outputs/report.md`](outputs/report.md)
- **Đặc tả kiến trúc & Nhật ký thực nghiệm:** [`docs/lab2_description.md`](docs/lab2_description.md) | [`docs/notes.md`](docs/notes.md)
