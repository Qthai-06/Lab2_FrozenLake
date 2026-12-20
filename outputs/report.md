# Phần C — Trả lời Câu hỏi Báo cáo (Lab 2: FrozenLake)

> Lưu ý: Gắn câu trả lời với số liệu từ `outputs/logs/experiment_summary.csv` và biểu đồ nhóm tự chạy lưu trong `outputs/figures/` để bài báo cáo thuyết phục hơn.

---

## Câu 1
**Đề bài:**
- Trình bày nguyên lý hoạt động của thuật toán Q-learning.
- Vì sao Q-learning được gọi là phương pháp *off-policy*?

**Gợi ý trọng tâm cần nêu:**
- Công thức cập nhật $Q(s, a)$ theo TD target sử dụng $\max_{a'} Q(s', a')$.
- Phân biệt *behavior policy* (chính sách đi thu thập dữ liệu: $\varepsilon$-greedy) và *target policy* (chính sách tối ưu giả định khi cập nhật: greedy).

<!-- TODO: Viết câu trả lời hoàn chỉnh sau khi thực nghiệm -->

---

## Câu 2
**Đề bài:**
- So sánh công thức cập nhật Q-value của Q-learning và SARSA.
- Sự khác biệt này ảnh hưởng như thế nào đến chiến lược học của agent?

**Gợi ý trọng tâm cần nêu:**
- Đặt 2 công thức cạnh nhau, chỉ rõ điểm khác ở thành phần tương lai: $\max_{a'} Q(s', a')$ vs $Q(s', a')$.
- Phân tích xu hướng chiến lược: Q-learning lạc quan (ưu tiên đường ngắn/tối ưu giả định) vs SARSA thận trọng (học theo hành động thực tế có tính đến cả bước khám phá).

<!-- TODO: Viết câu trả lời hoàn chỉnh sau khi thực nghiệm -->

---

## Câu 3
**Đề bài:**
- Giải thích vai trò của chính sách $\varepsilon$-greedy trong hai thuật toán.
- Điều gì xảy ra nếu:
  - $\varepsilon$ quá lớn?
  - $\varepsilon$ quá nhỏ?

**Gợi ý trọng tâm cần nêu:**
- Vai trò cân bằng *Exploration* (khám phá) và *Exploitation* (khai thác).
- Trường hợp $\varepsilon$ quá lớn (đi ngẫu nhiên nhiều, đồ thị dao động mạnh, khó ổn định) và $\varepsilon$ quá nhỏ (khai thác sớm khi chưa kịp tìm thấy `GOAL` hoặc kẹt ở đường đi kém).
- Dẫn chứng từ thực nghiệm thay đổi `epsilon decay` ở Bài 2.

<!-- TODO: Viết câu trả lời hoàn chỉnh sau khi thực nghiệm -->

---

## Câu 4
**Đề bài:**
- Trong môi trường có tính rủi ro cao (ví dụ nhiều trạng thái "nguy hiểm" dễ làm mất thưởng), thuật toán Q-learning hay SARSA sẽ học an toàn hơn? Vì sao?

**Gợi ý trọng tâm cần nêu:**
- Khẳng định SARSA học an toàn hơn.
- Giải thích cơ chế: trong quá trình huấn luyện vẫn còn khám phá ($\varepsilon > 0$) và trơn trượt (`is_slippery=True`), SARSA cập nhật trực tiếp giá trị $Q$ dựa trên hành động thực tế nên tự động hạ giá trị ở các ô sát mép hố và chọn đường vòng an toàn hơn.

<!-- TODO: Viết câu trả lời hoàn chỉnh sau khi thực nghiệm -->

---

## Câu 5
**Đề bài:**
- Sau khi huấn luyện, nếu đồ thị tổng reward theo episode:
  - Dao động mạnh
  - Không tăng theo thời gian
- Hãy nêu ba nguyên nhân có thể và cách khắc phục.

**Gợi ý trọng tâm cần nêu:**
- Trình bày đủ 3 nguyên nhân rõ ràng kèm giải pháp cụ thể cho từng nguyên nhân (ví dụ: thiết lập $\varepsilon$ / epsilon decay chưa hợp lý; learning rate $\alpha$ quá lớn hoặc quá nhỏ; số episode huấn luyện chưa đủ cho môi trường reward thưa/bản đồ lớn/trơn trượt).

<!-- TODO: Viết câu trả lời hoàn chỉnh sau khi thực nghiệm -->
