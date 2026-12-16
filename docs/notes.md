# Ghi chú & Nhật ký Thực nghiệm — Lab 2: FrozenLake

## 1. Tóm tắt đặc điểm môi trường FrozenLake-v1
- **State space ($|S|$):** Rời rạc — 16 ô (`map_name="4x4"`) hoặc 64 ô (`map_name="8x8"`).
- **Action space ($|A|$):** Rời rạc — 4 hướng di chuyển (`0: Left`, `1: Down`, `2: Right`, `3: Up`).
- **Reward:** Thưa (sparse) — chỉ nhận `+1` khi chạm ô `GOAL`, còn lại bằng `0` (kể cả rơi xuống `HOLE`).
- **Tính chất:** Ngẫu nhiên (stochastic) khi `is_slippery=True` (có xác suất trượt sang hướng vuông góc).

---

## 2. Nhật ký các lần chạy thực nghiệm (Experiment Log)

| Lần chạy | Thuật toán | Map | `is_slippery` | $\alpha$ | $\gamma$ | $\varepsilon$ decay | Episodes | Win rate (%) | Nhận xét |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | Q-learning | 4x4 | `False` | 0.1 | 0.99 | 0.999 | 2000 | _TODO_ | Kiểm chứng công thức trên bản đồ tất định |
| 2 | Q-learning | 4x4 | `True` | 0.1 | 0.99 | 0.9995 | 10000 | _TODO_ | _Điền kết quả sau khi chạy_ |
| 3 | SARSA | 4x4 | `True` | 0.1 | 0.99 | 0.9995 | 10000 | _TODO_ | _Điền kết quả sau khi chạy_ |
| 4 | ... | ... | ... | ... | ... | ... | ... | ... | ... |

---

## 3. Lưu ý kỹ thuật & Troubleshooting khi làm Lab 2
- **Kiểm tra công thức trước với `is_slippery=False`:** Chạy thử ở chế độ không trơn trước để chắc chắn agent học được đường đi gần 100% thắng; nếu vẫn không thắng tức là công thức cập nhật hoặc điều kiện dừng episode có lỗi.
- **Làm mượt đồ thị Learning Curve:** Vì reward mỗi episode của FrozenLake chỉ là `0` hoặc `1`, không nên vẽ thô từng episode; hãy dùng **trung bình trượt (moving average)** với cửa sổ 100–500 episodes.
- **Phân biệt biểu đồ minh họa trong PDF:** Biểu đồ mẫu ở trang 4 tài liệu `Lab2.pdf` có trục tung âm (`-100` đến `0`) là ví dụ minh họa hành vi học điển hình của môi trường *CliffWalking*. Với *FrozenLake*, giá trị tổng reward trên mỗi episode nằm trong khoảng `[0, 1]`.
- **Với bản đồ `8x8`:** Không gian trạng thái tăng lên 64 ô và reward rất thưa, cần tăng mạnh số episode huấn luyện và giảm $\varepsilon$ chậm hơn để agent kịp chạm đích nhiều lần.
