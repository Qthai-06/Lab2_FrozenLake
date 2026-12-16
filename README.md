<<<<<<< HEAD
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
- `src/`: Mã nguồn chính (gợi ý chia module khi bắt đầu code: `q_learning.py`, `sarsa.py`, `evaluate.py`, `visualize.py`).
- `configs/`: Các tệp cấu hình siêu tham số (`hyperparameters.yaml`).
- `data/`: Dữ liệu đầu ra trong quá trình thử nghiệm:
  - `data/figures/`: Ảnh biểu đồ learning curve và trực quan hóa Q-table/policy.
  - `data/outputs/`: Q-table hoặc log huấn luyện lưu tạm (bị bỏ qua bởi `.gitignore`).
- `notebooks/`: Notebook khám phá và chạy thực nghiệm (`01-exploration.ipynb`).
- `docs/`: Ghi chú thực nghiệm (`notes.md`) và khung trả lời 5 câu hỏi Phần C (`report_answers.md`).
- Tài liệu gốc tại thư mục root: `Lab2.pdf`, `lab_folder_scaffolder_skill.md`.

## 4. Hướng dẫn thiết lập & Chạy thử (Setup & Usage)
```powershell
# 1. Sao chép mẫu biến môi trường
Copy-Item .env.example .env

# 2. Tạo/kích hoạt môi trường ảo (nếu .venv chưa đầy đủ) và cài dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Mở notebook khám phá để bắt đầu thực hành
# notebooks/01-exploration.ipynb
```

## 5. Kết quả & Ghi chú (Results & Learnings)
- Ghi lại các lần chạy thử nghiệm, siêu tham số và nhận xét vào [`docs/notes.md`](docs/notes.md).
- Hoàn thiện phần trả lời báo cáo cho 5 câu hỏi Phần C tại [`docs/report_answers.md`](docs/report_answers.md).
=======
# Lab2_FrozenLake
>>>>>>> 9029e13e241ba97c26dbfad7471a84457fa144b3
