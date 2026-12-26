# WP5 — Trực quan hóa dữ liệu & Phân tích Biểu đồ (Nguyễn Văn Khải)

## 1. Phạm vi
Module `src/visualize.py` đọc log thực nghiệm từ `outputs/logs/*.json` và xuất 4 biểu đồ PNG vào `outputs/figures/`.

## 2. Chi tiết 4 biểu đồ

### 2.1. `01_learning_curve_comparison.png`
- So sánh Q-Learning và SARSA trên FrozenLake 4x4 (`is_slippery=True`).
- Dùng Moving Average (`window=200`) với trục tung cố định `[0, 1]` thay vì vẽ reward thô 0/1 để quan sát rõ xu hướng hội tụ và tỷ lệ thắng.

### 2.2. `02_epsilon_decay_comparison.png`
- Đặt song song Learning Curve (MA200) và đường suy giảm $\epsilon$ của 3 mức `0.99`, `0.999`, `0.9995`.
- Phục vụ phân tích tác động tốc độ giảm $\epsilon$ đến cân bằng Exploration – Exploitation (Câu 3).

### 2.3. `03_failure_cases_diagnostics.png`
- Đối chiếu Baseline với 3 case lỗi: `failure_high_alpha` ($\alpha=0.9$), `failure_high_epsilon` ($\epsilon_{min}=0.5$), `failure_low_episodes`.
- Vẽ Learning Curve lúc train (MA100) kèm biểu đồ cột so sánh Train Last-1000 Win Rate và độ dao động `std(MA100)` để tránh hiểu nhầm khi `eval_win_rate` của các case lỗi vô tình trùng baseline.

### 2.4. `04_q_table_heatmap_policy.png`
- Biểu diễn $\max_a Q(s, a)$ dưới dạng Heatmap 4x4 kèm mũi tên hướng đi tốt nhất $\arg\max_a Q(s, a)$ (`ACTION_ARROWS`) và ký hiệu ô `S`, `H`, `G`.
- Dùng để đối chiếu trực tiếp chính sách học được giữa Q-Learning và SARSA (Bài 1 & Câu 4).
