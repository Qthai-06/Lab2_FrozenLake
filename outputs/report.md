# Phần C — Trả lời Câu hỏi Báo cáo (Lab 2: FrozenLake)

**Thiết lập chung:** FrozenLake 4×4, is_slippery=True, α = 0,1, γ = 0,99, ε_min = 0,01, epsilon_decay = 0,9995, 10.000 episode train, đánh giá 1.000 episode với ε = 0, seed = 42. Các thí nghiệm khác chỉ thay đổi tham số được nêu.

---

## Câu 1
Bảng Q dùng để đánh giá và chọn hướng giải quyết tốt nhất. Ở mỗi bước, agent chọn hướng đi, nhận phần thưởng và ô mới, rồi cập nhật bảng Q:

Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') − Q(s,a)]

Trong đó s là ô đang đứng, a là hướng đi, r là phần thưởng, s' là ô mới, α là tốc độ học, γ là hệ số chiết khấu. Nếu s' là hố hoặc đích thì mục tiêu chỉ còn r. Nếu episode dừng vì hết số bước thì vẫn giữ phần γ·max Q(s',a').

Khi cập nhật, agent tính theo greedy, tức là lấy điểm cao nhất ở ô mới. Còn lúc đi, agent thường chọn hướng điểm cao nhất, thỉnh thoảng chọn ngẫu nhiên (ε-greedy). Vì lúc đi và lúc cập nhật khác nhau nên Q-learning là off-policy.

Với ε_min = 0,5, tỉ lệ thắng 1000 episode train cuối chỉ đạt 6,9%, nhưng khi đánh giá (ε = 0) đạt 72,4%. Dù lúc train đi rất ngẫu nhiên, Q-learning vẫn học được cách đi tốt.

---

## Câu 2
- Q-learning: mục tiêu là r + γ·max Q(s',a'), tính theo hướng tốt nhất ở ô mới.
- SARSA: mục tiêu là r + γ·Q(s',a'), trong đó a' là hướng agent thực sự sẽ đi theo ε-greedy.

Vì vậy Q-learning học giá trị của cách đi tốt nhất, còn SARSA học giá trị của cách đang đi, gồm cả những bước ngẫu nhiên. Do đó về lý thuyết Q-learning "lạc quan" hơn, còn SARSA thận trọng hơn. Với Q-table học được, chính sách của hai thuật toán chỉ khác nhau ở một ô (xem Hình 04 ở Câu 4).

| Thuật toán | Thắng khi train (1000 ep cuối) | Thắng khi đánh giá (ε = 0) | Rơi hố khi đánh giá |
|---|---|---|---|
| Q-learning | 70,1% | 72,4% | 16,5% |
| SARSA | 71,3% | 74,4% | 16,0% |

Trên Hình 01, hai đường học bám sát nhau và cùng tăng dần. SARSA nhỉnh hơn một chút nhưng chênh lệch nhỏ và mới chạy một seed, nên chưa đủ để kết luận thuật toán nào tốt hơn.

![Hình 01](figures/01_learning_curve_comparison.png)

*Hình 01. Tỉ lệ thắng lúc train (trung bình trượt 200 episode). Số trên hình là tỉ lệ thắng lúc train, khác với tỉ lệ đánh giá ε = 0 trong experiment_summary.csv.*

---

## Câu 3
Cả Q-learning và SARSA đều dùng ε-greedy để chọn hướng đi. Riêng SARSA còn dùng nó để chọn a' trong công thức cập nhật. ε-greedy giúp cân bằng giữa khám phá (đi ngẫu nhiên với xác suất ε) và khai thác (chọn hướng điểm cao nhất).

- **ε quá lớn:** agent đi ngẫu nhiên nhiều. Với ε_min = 0,5, tỉ lệ thắng lúc train chỉ 6,9% và đường học gần như đi ngang (Hình 03).
- **ε quá nhỏ:** về lý thuyết agent ít khám phá, dễ lặp lại đường cũ và có thể không tìm được đích. Nhóm chưa chạy riêng thí nghiệm cho trường hợp này.

| epsilon_decay | Thắng khi train | Thắng khi đánh giá | Rơi hố khi đánh giá |
|---|---|---|---|
| 0,99 | 64,8% | 71,8% | 22,7% |
| 0,999 | 69,0% | 74,4% | 16,0% |
| 0,9995 | 70,1% | 72,4% | 16,5% |

Hình 02 cho thấy decay 0,99 làm ε giảm rất nhanh nên tỉ lệ thắng tăng sớm nhất. Decay 0,9995 khám phá lâu nên tăng chậm hơn. Cuối quá trình train, ba đường tiến gần nhau, nhưng decay 0,99 rơi hố nhiều hơn khi đánh giá. Theo tỉ lệ đánh giá, 0,999 cho kết quả tốt nhất (thắng 74,4%, rơi hố 16,0%), dù chênh lệch với 0,9995 không lớn.

![Hình 02](figures/02_epsilon_decay_comparison.png)

---

## Câu 4
Về lý thuyết, SARSA thận trọng hơn khi còn khám phá, vì nó tính cả khả năng bước ngẫu nhiên xuống hố. Q-learning giả định bước sau luôn chọn hướng tốt nhất.

Với is_slippery=True, tỉ lệ rơi hố của SARSA là 16,0% và của Q-learning là 16,5%. Chênh lệch này quá nhỏ, nên thí nghiệm của nhóm chưa cho thấy SARSA an toàn hơn rõ rệt.

Một lý do có thể là ε_min = 0,01 rất nhỏ, nên về cuối quá trình train hai thuật toán cập nhật gần giống nhau. Ở ô (1,2), giá trị của SARSA (0,33) thấp hơn Q-learning (0,40), phù hợp với xu hướng thận trọng hơn.

Heatmap (Hình 04) cho thấy hai chính sách gần giống nhau:

- Cả hai đều học cách né hố. Ví dụ ở ô (0,1) và (0,3), agent chọn đi lên (đụng tường) nên không thể trượt xuống hố bên dưới.
- Hai chính sách chỉ khác ở ô (1,2): Q-learning chọn trái, SARSA chọn phải. Ô này có hố ở cả hai bên, nên chọn trái hay phải đều có khoảng 1/3 khả năng rơi hố (do trượt băng).

Ở trường hợp lỗi ε_min = 0,5, Q-learning thắng rất ít lúc train (6,9%) dù chính sách greedy vẫn tốt. Nhóm chưa chạy SARSA với cùng thiết lập nên chưa so sánh được.

![Hình 04](figures/04_q_table_heatmap_policy.png)

---

## Câu 5
| Nguyên nhân | Dẫn chứng | Cách khắc phục |
|---|---|---|
| α quá lớn (0,9) | Thắng 41,5%, độ dao động trong 1000 episode cuối là 0,096 so với 0,057 của baseline (Hình 03) | Giảm α, ví dụ 0,1 |
| ε quá lớn (ε_min = 0,5) | Thắng 6,9%, đường học đi ngang | Giảm ε_min, ví dụ 0,01, và giảm ε dần |
| Quá ít episode (500) | Thắng khi train 1,2%; khi đánh giá thắng 7,7%, rơi hố 92,3% | Tăng số episode, ví dụ 10000 |

Về lý thuyết, α quá nhỏ cũng khiến đường reward tăng rất chậm (nhóm chưa chạy thí nghiệm này), khi đó nên tăng α hoặc tăng số episode.

Ngoài ra, FrozenLake có phần thưởng thưa (chỉ được 1 điểm khi tới đích), nên ít episode thì agent hiếm khi nhận được tín hiệu để học.

Cần theo dõi cả tỉ lệ thắng lúc train và lúc đánh giá. Với α = 0,9 và ε_min = 0,5, tỉ lệ đánh giá vẫn là 72,4%, nên chỉ nhìn số này sẽ không phát hiện được lỗi.

![Hình 03](figures/03_failure_cases_diagnostics.png)
