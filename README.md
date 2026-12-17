# Lab 2: Single-Agent Reinforcement Learning — FrozenLake (Q-Learning & SARSA)

> **Ngày tạo:** 2026-12-16  
> **Trạng thái:** 🚧 Đang thực hiện (In Progress)  
> **Tech Stack:** Python, Gymnasium (`FrozenLake-v1`), NumPy, Matplotlib, PyYAML, Jupyter Notebook

## 1. Mục tiêu (Objectives)

- [ ] Hiểu và biểu diễn bài toán RL rời rạc bằng `Q-table` trên môi trường `FrozenLake-v1` (4×4 và 8×8).
- [ ] Nắm vững chính sách $\varepsilon$-greedy exploration và chiến lược giảm dần $\varepsilon$ (epsilon decay).
- [ ] Cài đặt **Bài 1:** Thuật toán **Q-learning** (Off-policy TD Control) đạt Q-table hội tụ và tỉ lệ thắng tăng dần.
- [ ] Cài đặt **Bài 2:** Thuật toán **SARSA** (On-policy TD Control) theo quy trình 7 bước và đánh giá chính sách sau huấn luyện.
- [ ] Vẽ **learning curve** so sánh Q-learning và SARSA trên cùng biểu đồ khi `is_slippery=True`.
- [ ] Thử nghiệm thay đổi **epsilon decay**, phân tích kết quả và giải thích vì sao SARSA thường "an toàn" hơn Q-learning.
- [ ] Hoàn thành 5 câu hỏi lý thuyết & phân tích ở **Phần C** trong `docs/report_answers.md`.

## 2. Yêu cầu hệ thống (Prerequisites)

- Python >= 3.10
- Môi trường ảo `.venv`
- Các thư viện trong `requirements.txt` (`gymnasium`, `numpy`, `matplotlib`, `pyyaml`, `ipykernel`, `pytest`)
- VS Code (có extension Python & Jupyter) hoặc JupyterLab

## 3. Cấu trúc thư mục

- `src/`: Mã nguồn dùng chung của nhóm:
  - `utils.py`: `load_config`, `set_seed`, `make_env`, `classify_outcome`, `greedy_action`, `epsilon_greedy`, `evaluate_policy`, `moving_average`.
  - `contract.py`: Chuẩn hóa kết quả huấn luyện (`build_train_result`, `validate_train_result`), lưu/đọc JSON/CSV và sinh dữ liệu mẫu (`generate_mock_train_result`).
  - *(Các module tiếp theo)*: `q_learning.py` (WP2.1), `sarsa.py` (WP3.1), `visualize.py` (WP5).
- `tests/`: Bộ kiểm thử đơn vị `pytest` (`test_utils.py`).
- `configs/`: Các tệp cấu hình siêu tham số (`hyperparameters.yaml`).
- `data/`: Dữ liệu đầu ra trong quá trình thử nghiệm:
  - `data/figures/`: Ảnh biểu đồ learning curve và trực quan hóa Q-table/policy.
  - `data/outputs/mock/`: Dữ liệu mẫu chuẩn schema (`mock_q_learning_4x4.json`, `mock_sarsa_4x4.json`, `mock_summary.csv`) để WP5 vẽ thử trước.
  - `data/outputs/*.npy|*.npz|*.pkl`: Kết quả nhị phân lớn (bị bỏ qua bởi `.gitignore`).
- `notebooks/`: Notebook khám phá, smoke test WP1.1 và tích hợp thực nghiệm (`01-exploration.ipynb`).
- `docs/`: Tài liệu đề bài (`Lab2.pdf`), nhật ký thực nghiệm (`notes.md`) và khung trả lời 5 câu hỏi Phần C (`report_answers.md`).
- Thư mục gốc: `AGENTS.md` (quy ước bắt buộc cho thành viên & AI Agent), `lab_folder_scaffolder_skill.md`, `requirements.txt`, `.env.example`, `.gitignore`.

## 4. Hướng dẫn thiết lập & Chạy thử (Setup & Usage)

```powershell
# 1. Clone repo và tạo/kích hoạt môi trường ảo
git clone https://github.com/Qthai-06/Lab2_FrozenLake.git
cd Lab2_FrozenLake
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Chạy bộ kiểm thử đơn vị để xác nhận môi trường chuẩn (12 tests)
pytest -v

# 3. Mở notebook khám phá (hỗ trợ cả VS Code local lẫn mở trực tiếp trên Google Colab)
# notebooks/01-exploration.ipynb
```

## 5. Hướng dẫn phối hợp Nhóm 3 theo từng WP (Chuẩn giao tiếp WP1.1)

> **Quan trọng khi dùng AI Coding Agent:** Trước khi bắt đầu code, hãy bảo Agent của bạn đọc file **[`AGENTS.md`](AGENTS.md)** để nắm rõ danh sách file khóa, quy tắc chống xung đột Git và 5 lưu ý tránh bug RL.

Để cả nhóm làm việc **song song** không bị xung đột hay lệch định dạng dữ liệu, các thành viên tuân thủ quy ước sau:

### 5.1. Phân công file & chữ ký hàm chuẩn

| Mã WP | Phụ trách | Nơi viết code (giai đoạn làm song song) | Hàm / Tệp đầu ra bắt buộc |
| :--- | :--- | :--- | :--- |
| **WP1.1** | Lê Quốc Thái | `src/utils.py`, `src/contract.py`, `AGENTS.md` | Các hàm dùng chung, kiểm tra schema, bộ mock data trong `data/outputs/mock/`. |
| **WP2.1** | Lê Minh Tân | Tạo `src/q_learning.py` (+ `tests/test_q_learning.py`) | `train_q_learning(env, config) -> dict` (trả về qua `build_train_result(...)`). |
| **WP3.1** | Lưu Nhựt Tân | Tạo `src/sarsa.py` (+ `tests/test_sarsa.py`) | `train_sarsa(env, config) -> dict` đúng 7 bước SARSA (trả về qua `build_train_result(...)`). |
| **WP4.1–4.2** | Nguyễn Vĩnh Phú | Tạo `src/experiments.py` | Chạy thực nghiệm và xuất log chuẩn vào `data/outputs/` theo đúng tên quy ước mục 5.3. |
| **WP5.1–5.2** | Nguyễn Văn Khải | Tạo `src/visualize.py` | Dùng ngay dữ liệu mẫu trong `data/outputs/mock/` để viết trước hàm vẽ Learning Curve & Heatmap, xuất ảnh vào `data/figures/`. |
| **WP7.1** | Lê Minh Tân *(phối hợp Nhựt Tân)* | `notebooks/01-exploration.ipynb` | Ghép toàn bộ module `src/` vào 01 file `.ipynb` thống nhất và chạy `Restart & Run All` (tránh nhiều người cùng sửa `.ipynb` lúc đầu gây conflict). |

### 5.2. Chuẩn đọc cấu hình & Schema `dict` trả về (cho WP2.1 & WP3.1)

1. **Đọc tham số thống nhất (tránh `KeyError`):** Luôn mở đầu hàm huấn luyện bằng:
   ```python
   from src import extract_train_params, build_train_result
   params = extract_train_params(config)  # Nhận được cả config YAML đầy đủ lẫn dict phẳng
   ```
   `params` luôn có đủ khóa: `num_episodes`, `max_steps_per_episode`, `alpha`, `gamma`, `epsilon_start`, `epsilon_min`, `epsilon_decay`, `seed`.
2. **Đóng gói kết quả trả về (tự động kiểm tra hợp lệ):**
   ```python
   return build_train_result(
       Q=Q,                    # np.ndarray shape (n_states, 4)
       rewards=rewards,        # list[float]: 0.0 hoặc 1.0 theo từng episode
       outcomes=outcomes,      # list[str]: "win" | "hole" | "truncated" (lấy từ classify_outcome)
       epsilons=epsilons,      # list[float]: lịch sử epsilon mỗi episode
       steps=steps,            # list[int]: số bước mỗi episode
       algorithm="q_learning", # hoặc "sarsa"
       config=params,
   )
   ```

### 5.3. Quy ước đặt tên file giữa WP4 (Vĩnh Phú) và WP5 (Văn Khải)

Các file mẫu trong `data/outputs/mock/` có cấu trúc **giống hệt** file thật mà `WP4` sẽ sinh ra trong `data/outputs/`:

| Mục đích | File Mock sẵn có (`data/outputs/mock/`) | File Thật WP4 xuất ra (`data/outputs/`) |
| :--- | :--- | :--- |
| So sánh Q-Learning (`is_slippery=True`) | `mock_q_learning_4x4.json` | `q_learning_4x4_slippery.json` |
| So sánh SARSA (`is_slippery=True`) | `mock_sarsa_4x4.json` | `sarsa_4x4_slippery.json` |
| Thử nghiệm 3 mức `epsilon_decay` | `mock_decay_0.99.json`, `0.999`, `0.9995` | `decay_0.99.json`, `decay_0.999.json`, `decay_0.9995.json` |
| Bảng tổng hợp chỉ số đánh giá | `mock_summary.csv` | `experiment_summary.csv` |

### 5.4. 3 quy tắc kỹ thuật bắt buộc (tránh bug sai bản chất RL)
1. **Không reset cùng một `seed` ở mọi episode:** Chỉ truyền seed ở episode đầu tiên `s, _ = env.reset(seed=params["seed"] if ep == 0 else None)`, các episode sau gọi `env.reset()` để môi trường sinh quỹ đạo ngẫu nhiên mới.
2. **Xử lý đúng trạng thái kết thúc (`terminated` vs `truncated`):** Khi `terminated == True` (tới đích hoặc rơi hố), mục tiêu TD **chỉ bằng `r`** (không cộng giá trị tương lai $\gamma Q(s', \cdot)$). Nếu chỉ `truncated == True` (hết giới hạn bước), vẫn giữ bootstrap bình thường.
3. **Tách bạch 3 kết cục:** Dùng `classify_outcome(reward, terminated, truncated)` để không gộp nhầm `"truncated"` (hết bước) vào `"hole"` (rơi hố).

## 6. Kết quả & Ghi chú (Results & Learnings)

- Ghi lại các lần chạy thử nghiệm, siêu tham số và nhận xét vào [`docs/notes.md`](docs/notes.md).
- Hoàn thiện phần trả lời báo cáo cho 5 câu hỏi Phần C tại [`docs/report_answers.md`](docs/report_answers.md).
