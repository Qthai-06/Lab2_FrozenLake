# ĐẶC TẢ THUẬT TOÁN Q-LEARNING — WP2.1 (MODEL SPEC)

> **Phụ trách:** Lê Minh Tân (`WP2.1` — Nhóm 3) | **Mã nguồn:** [`src/q_learning.py`](../src/q_learning.py) | **Kiểm thử:** [`tests/test_q_learning.py`](../tests/test_q_learning.py) | **Demo:** [`notebooks/02-q-learning.ipynb`](../notebooks/02-q-learning.ipynb)

---

## 1. Purpose (Mục đích)
- **Mục tiêu:** Huấn luyện tác tử (agent) tự tìm đường đi từ ô xuất phát `START (S)` đến đích `GOAL (G)` mà không rơi xuống hố `HOLE (H)` trên hồ băng `FrozenLake-v1` (16 hoặc 64 ô rời rạc, 4 hướng đi) bằng bảng giá trị `Q-table`.
- **Vấn đề cần giải quyết:**
  1. *Phần thưởng thưa (Sparse Reward):* Agent chỉ nhận `+1.0` khi chạm đích `G`, mọi bước khác (kể cả rơi hố) đều nhận `0.0`. Nếu không khám phá đủ rộng lúc đầu, bảng `Q` sẽ mãi bằng `0`.
  2. *Cân bằng Khám phá & Khai thác:* Áp dụng chính sách $\varepsilon$-greedy với $\varepsilon$ bắt đầu từ `1.0` (đi ngẫu nhiên 100%) và giảm dần sau mỗi tập (episode) về `0.01`.
  3. *Mặt băng trơn trượt (`is_slippery=True`):* Agent định đi một hướng nhưng có thể bị trượt sang hai hướng vuông góc. Thuật toán **Q-Learning (Off-policy TD Control)** giúp agent vừa khám phá an toàn, vừa học giá trị tối ưu dựa trên hành động tốt nhất giả định ở ô kế tiếp.

---

## 2. Input / Output Contract (Hợp đồng Đầu vào & Đầu ra)

### 2.1 Chuẩn giao diện hàm huấn luyện (`src/q_learning.py`)
```python
def train_q_learning(
    env: gym.Env,
    config: Mapping[str, Any] | None,
    verbose: bool = False,
    log_every: int = 1000,
) -> dict[str, Any]:
```

### 2.2 Đầu vào (Inputs)
- `env`: Môi trường `FrozenLake-v1` tạo từ `make_env(...)`, không gian trạng thái `Discrete(16)` hoặc `Discrete(64)`, hành động `Discrete(4)` (`0: ←`, `1: ↓`, `2: →`, `3: ↑`).
- `config`: Từ điển siêu tham số (chấp nhận cả cấu trúc lồng từ `configs/hyperparameters.yaml` lẫn dict phẳng nhờ `extract_train_params`), gồm: `num_episodes` (`10000`), `max_steps_per_episode` (`100`), `alpha` (`0.1`), `gamma` (`0.99`), `epsilon_start` (`1.0`), `epsilon_min` (`0.01`), `epsilon_decay` (`0.9995`), `seed` (`42`).
- `verbose` & `log_every`: Bật/tắt in tiến trình (`epsilon` và tỉ lệ thắng trung bình) sau mỗi `log_every` episode.

### 2.3 Đầu ra & Quy ước lưu trữ (Outputs)
Hàm trả về `dict` đóng gói qua `build_train_result(...)` gồm 7 khóa chuẩn cho toàn nhóm:
- `"Q"`: Bảng giá trị đã học, `np.ndarray` kích thước **`(n_states, 4)`** (`float64`, ví dụ `(16, 4)`).
- `"rewards"`: Danh sách tổng thưởng mỗi episode (`0.0` hoặc `1.0`), độ dài `num_episodes`.
- `"outcomes"`: Kết cục từng episode (`"win"` | `"hole"` | `"truncated"`), độ dài `num_episodes`.
- `"epsilons"` & `"steps"`: Lịch sử hệ số $\varepsilon$ đã dùng và số bước đi của từng episode.
- `"algorithm"` & `"config"`: Chuỗi định danh `"q_learning"` kèm bộ siêu tham số đã chuẩn hóa.
- **Tệp xuất thực nghiệm (`WP4`):** Kết quả chạy chuẩn được lưu tại `outputs/logs/q_learning_4x4_slippery.json`.

---

## 3. Success Criteria (Tiêu chí Nghiệm thu & Kiểm thử Tự động)
Hệ thống bắt buộc vượt qua 3 bài kiểm thử tự động (`assert`) trong `tests/test_q_learning.py`:
1. **Hội tụ tối ưu trên bản đồ không trơn (`is_slippery=False`, 3.000 episodes):** Đánh giá chính sách tham lam ($\varepsilon = 0$) đạt tỉ lệ thắng tuyệt đối `win_rate == 1.0` (100%) với số bước ngắn nhất `avg_steps == 6.0`.
2. **Đúng hợp đồng dữ liệu nhóm (`Schema Contract`):** Vượt qua `validate_train_result(result, n_states=16, n_actions=4)` trên cả bản đồ thường và trơn; bảng `Q` không chứa `NaN`/`Inf`; `epsilons[0] == 1.0` và `min(epsilons) >= epsilon_min`.
3. **Tính tái lập nghiêm ngặt (`Reproducibility`):** Huấn luyện 2 lần độc lập với cùng `seed=42` trên môi trường trơn phải cho ra cùng bảng `Q`, `rewards`, `outcomes` và `steps` giống hệt 100%.

---

## 4. How to do (Chi tiết Thiết kế Thuật toán Q-Learning)

### 4.1 Sơ đồ luồng thực thi tuần tự (Từ Bước 1 đến Bước 12)
```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 12, "bottom": 30}, "rankSpacing": 65, "nodeSpacing": 45, "padding": 16}}}%%
flowchart TD
    Start(["Đầu vào: env (FrozenLake-v1), config"]) --> S1

    subgraph Flow1 ["LUỒNG 1: KHỞI TẠO"]
        S1["1. Chuẩn hóa tham số (extract_train_params)"] --> S2["2. Cố định seed, tạo Q = 0 (n_states x 4), epsilon = 1.0"]
    end

    S2 --> S3

    subgraph Flow2 ["LUỒNG 2: ĐẦU EPISODE"]
        S3(["3. Kiểm tra tập đầu tiên (ep == 0)?"])
        S3 -- "Đúng (ep = 0)" --> S3a["Reset có seed: env.reset(seed=seed)"]
        S3 -- "Sai (ep > 0)" --> S3b["Reset tự nhiên: env.reset(seed=None)"]
    end

    S3a --> S4
    S3b --> S4

    subgraph Flow3 ["LUỒNG 3: ĐI & CẬP NHẬT Q-TABLE"]
        S4(["4. Chọn hành động a theo epsilon-greedy"])
        S4 -- "Xác suất epsilon" --> S4a["Khám phá: chọn hướng ngẫu nhiên"]
        S4 -- "Xác suất 1 - epsilon" --> S4b["Khai thác: chọn hướng có max Q(s, a)"]
        S4a --> S5["5. Đi bước a: env.step(a) -> s', r, terminated, truncated"]
        S4b --> S5
        S5 --> S6(["6. Chạm đích hoặc rơi hố (terminated)?"])
        S6 -- "Có" --> S6a["td_target = r (không tính tương lai)"]
        S6 -- "Không (kể cả truncated)" --> S6b["td_target = r + gamma * max Q(s')"]
        S6a --> S7["7. Cập nhật Q(s, a) theo alpha, gán s = s'"]
        S6b --> S7
        S7 --> S8(["8. Kết thúc tập (terminated / truncated)?"])
        S8 -- "Chưa (đi tiếp)" --> S4
    end

    S8 -- "Đã kết thúc" --> S9

    subgraph Flow4 ["LUỒNG 4: CUỐI EPISODE"]
        S9["9. Ghi log & phân loại (win / hole / truncated)"] --> S10["10. Giảm epsilon = max(epsilon_min, epsilon * decay)"]
        S10 --> S11(["11. Đã chạy đủ num_episodes?"])
    end

    S11 -- "Chưa đủ (tập mới)" --> S3
    S11 -- "Đã đủ" --> Out(["12. Đóng gói chuẩn build_train_result -> Đầu ra dict"])
```

### 4.2 Công thức cập nhật & 4 Quy tắc Kỹ thuật Cốt lõi
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma (1 - \mathbb{I}_{\text{terminated}}) \max_{a'} Q(s', a') - Q(s, a) \right]$$

- **Bản chất Off-policy:** Hành động thực tế $a$ chọn theo $\varepsilon$-greedy (có thử sai), nhưng mục tiêu cập nhật lại lấy $\max_{a'} Q(s', a')$ (giả định bước sau luôn đi nước tối ưu nhất).
- **Chỉ gieo `seed` ở `ep == 0`:** Tránh lỗi lặp lại duy nhất 1 quỹ đạo trượt băng suốt 10.000 tập.
- **Tách biệt `terminated` và `truncated`:** Chỉ bỏ phần thưởng tương lai khi thực sự chạm đích/rơi hố (`terminated=True`); nếu hết 100 bước (`truncated=True`), trạng thái đó chưa kết thúc thật nên vẫn giữ $\gamma \max Q(s')$.
- **Phá hòa ngẫu nhiên & Phân loại rõ kết cục:** Dùng `epsilon_greedy` (tránh thiên lệch hướng `LEFT` khi bảng `Q` toàn `0`) và `classify_outcome` để không gộp nhầm `"truncated"` vào `"hole"`.

---

## 5. Smoke Test & Verification (Hướng Dẫn Kiểm Thử & Kết Quả Thực Nghiệm)

### 5.1 Câu lệnh & Kịch bản Smoke Test nhanh (~2 giây)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_q_learning.py -v
```

```python
from src import evaluate_policy, load_config, make_env, validate_train_result
from src.q_learning import train_q_learning

env = make_env(map_name="4x4", is_slippery=False, seed=42, max_episode_steps=100)
res = train_q_learning(env, {**load_config()["training"], "num_episodes": 3000, "seed": 42})
assert validate_train_result(res, n_states=16, n_actions=4)
assert evaluate_policy(env, res["Q"], num_episodes=100, seed=42)["win_rate"] == 1.0
env.close()
```

```text
tests/test_q_learning.py::test_deterministic_map_reaches_full_win_rate PASSED [ 33%]
tests/test_q_learning.py::test_result_matches_group_contract PASSED           [ 66%]
tests/test_q_learning.py::test_same_seed_is_reproducible PASSED               [100%]
============================== 3 passed in 2.08s ===============================
```

### 5.2 Kết quả huấn luyện thực tế (`notebooks/02-q-learning.ipynb`, `seed=42`)
| Kịch bản (`FrozenLake 4x4`) | Số tập Train | Tập Đánh giá ($\varepsilon=0$) | Tỉ lệ Thắng (`win_rate`) | Rơi hố (`hole_rate`) | Hết bước (`timeout_rate`) | Số bước TB (`avg_steps`) | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Không trơn (`is_slippery=False`)** | `3.000` | `100` | **100.0%** (`1.000`) | 0.0% | 0.0% | **6.00** | **ĐẠT (Tối ưu)** |
| **2. Băng trơn (`is_slippery=True`)** | `10.000` | `1.000` | **72.4%** (`0.724`) | 16.5% | 11.1% | **44.03** | **ĐẠT (Hội tụ)** |

- **Chính sách tham lam học được trên bản đồ `4x4` trơn** (`H` = hố, `G` = đích — agent chủ động đi đập vào tường/né mép hố để chống trượt xuống hố):
  ```text
  ← ↑ ↑ ↑
  ← H ← H
  ↑ ↓ ← H
  H → ↓ G
  ```
