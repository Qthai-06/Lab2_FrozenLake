# ĐẶC TẢ THUẬT TOÁN SARSA — WP3.1 (MODEL SPEC)

> **Phụ trách:** Lưu Nhựt Tân (`WP3.1` — Nhóm 3) | **Mã nguồn:** [`src/sarsa.py`](../src/sarsa.py) | **Kiểm thử:** [`tests/test_sarsa.py`](../tests/test_sarsa.py) | **Demo:** [`notebooks/03-sarsa.ipynb`](../notebooks/03-sarsa.ipynb)

---

## 1. Purpose (Mục đích)
- **Mục tiêu:** Cài đặt và huấn luyện tác tử (agent) theo thuật toán **SARSA (On-policy TD Control)** tuân thủ đúng quy trình 7 bước để tự tìm đường đi từ ô xuất phát `START (S)` đến đích `GOAL (G)` mà không rơi xuống hố `HOLE (H)` trên môi trường `FrozenLake-v1` (lưới `4×4` gồm 16 ô hoặc `8×8` gồm 64 ô, 4 hành động rời rạc).
- **Vấn đề cần giải quyết:**
  1. *Phần thưởng thưa (Sparse Reward):* Agent chỉ nhận phần thưởng `+1.0` tại đúng bước chạm đích `G`; mọi bước khác (kể cả rơi hố `H` hay hết bước) đều nhận `0.0`. Do đó cần khởi tạo đủ rộng và duy trì khám phá hợp lý để lan truyền giá trị ngược về ô `S`.
  2. *Học On-policy trong môi trường rủi ro (`is_slippery=True`):* Trên mặt băng trơn, hành động dự định chỉ đi đúng hướng với xác suất `1/3` và trượt sang hai hướng vuông góc với xác suất `2/3`. Khác với Q-Learning (cập nhật lạc quan theo $\max_{a'} Q(s', a')$), **SARSA** cập nhật trực tiếp theo hành động kế tiếp $a'$ thực sự được chọn bởi chính sách $\varepsilon$-greedy, nhờ đó phản ánh cả rủi ro khám phá/trượt băng vào bảng `Q` và hình thành chiến lược thận trọng, an toàn hơn.
  3. *Đảm bảo tính chuẩn hóa cho toàn nhóm:* Tuân thủ tuyệt đối hợp đồng dữ liệu (`src/contract.py`), tái sử dụng hàm dùng chung (`src/utils.py`), không gộp kết cục `"truncated"` vào `"hole"` và đảm bảo tái lập 100% theo `seed`.

---

## 2. Input / Output Contract (Hợp đồng Đầu vào & Đầu ra)

### 2.1 Chuẩn giao diện hàm huấn luyện (`src/sarsa.py`)
```python
def train_sarsa(
    env: gym.Env,
    config: Mapping[str, Any] | None = None,
    verbose: bool = False,
    log_every: int = 1000,
) -> dict[str, Any]:
```

### 2.2 Đầu vào (Inputs)
- `env`: Môi trường `FrozenLake-v1` tạo từ `make_env(...)`, không gian trạng thái `Discrete(16)` hoặc `Discrete(64)`, không gian hành động `Discrete(4)` (`0: ← LEFT`, `1: ↓ DOWN`, `2: → RIGHT`, `3: ↑ UP`).
- `config`: Từ điển siêu tham số (hỗ trợ cả cấu trúc YAML lồng nhau từ `configs/hyperparameters.yaml` lẫn dict phẳng thông qua `extract_train_params`), gồm: `num_episodes` (`10000`), `max_steps_per_episode` (`100`), `alpha` (`0.1`), `gamma` (`0.99`), `epsilon_start` (`1.0`), `epsilon_min` (`0.01`), `epsilon_decay` (`0.9995`), `seed` (`42`).
- `verbose` & `log_every`: Bật/tắt in tiến trình huấn luyện (`epsilon` và tỉ lệ thắng trung bình của `log_every` episode gần nhất).

### 2.3 Đầu ra & Quy ước lưu trữ (Outputs)
Hàm trả về `dict` được đóng gói và tự động kiểm tra hợp lệ qua `build_train_result(...)` gồm 7 khóa chuẩn của nhóm:
- `"Q"`: Bảng giá trị đã học, `np.ndarray` kích thước **`(n_states, 4)`** (`float64`, ví dụ `(16, 4)`).
- `"rewards"`: Danh sách tổng thưởng từng episode (`0.0` hoặc `1.0`), độ dài `num_episodes`.
- `"outcomes"`: Kết cục từng episode (`"win"` | `"hole"` | `"truncated"`), độ dài `num_episodes`.
- `"epsilons"` & `"steps"`: Lịch sử hệ số $\varepsilon$ đã sử dụng và số bước đi của từng episode.
- `"algorithm"` & `"config"`: Chuỗi định danh `"sarsa"` kèm bộ siêu tham số đã chuẩn hóa.
- **Tệp xuất thực nghiệm (`WP4`):** Kết quả chạy chuẩn được lưu tại `outputs/logs/sarsa_4x4_slippery.json` và tổng hợp trong `outputs/logs/experiment_summary.csv`.

---

## 3. Success Criteria (Tiêu chí Nghiệm thu & Kiểm thử Tự động)
Module `src/sarsa.py` bắt buộc vượt qua đầy đủ 4 bài kiểm thử tự động (`assert`) trong [`tests/test_sarsa.py`](../tests/test_sarsa.py):
1. **Hội tụ tối ưu trên bản đồ không trơn (`is_slippery=False`, 3.000 episodes):** Đánh giá chính sách tham lam ($\varepsilon = 0$) đạt tỉ lệ thắng tuyệt đối `win_rate == 1.0` (100%), `hole_rate == 0.0`, `timeout_rate == 0.0`.
2. **Tính tái lập nghiêm ngặt (`Reproducibility`):** Huấn luyện 2 lần độc lập với cùng `seed=42` trên môi trường băng trơn (`is_slippery=True`) phải cho ra bảng `Q`, `rewards`, `outcomes`, `epsilons` và `steps` giống hệt 100%.
3. **Tách biệt rõ `truncated` và `hole`:** Khi giới hạn `max_steps_per_episode=1` từ ô xuất phát `S` (không thể chạm đích hay rơi hố trong 1 bước), toàn bộ kết cục phải được phân loại là `"truncated"` và `steps == 1`.
4. **Khả năng học trên băng trơn & đúng hợp đồng dữ liệu (`Schema Contract`):** Nhận trực tiếp cấu hình YAML lồng nhau (`load_config()`), vượt qua `validate_train_result(res, n_states=16, n_actions=4)`, thỏa bất biến `win_rate + hole_rate + timeout_rate == 1.0` và đạt `win_rate > 0.5` khi đánh giá ở $\varepsilon = 0$.

---

## 4. How to do (Chi tiết Thiết kế Thuật toán SARSA — Quy trình 7 bước)

### 4.1 Sơ đồ luồng thực thi tuần tự (Từ Khởi tạo đến Đóng gói Đầu ra)
```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 12, "bottom": 30}, "rankSpacing": 65, "nodeSpacing": 45, "padding": 16}}}%%
flowchart TD
    Start(["Đầu vào: env (FrozenLake-v1), config"]) --> S1

    subgraph Flow1 ["LUỒNG 1: KHỞI TẠO (BƯỚC 1–3)"]
        S1["1. Chuẩn hóa tham số (extract_train_params)"] --> S2["2. Cố định seed, tạo Q = 0 (n_states x 4), epsilon = 1.0"]
    end

    S2 --> S3

    subgraph Flow2 ["LUỒNG 2: ĐẦU EPISODE & CHỌN HÀNH ĐỘNG ĐẦU TIÊN (BƯỚC 4)"]
        S3(["3. Kiểm tra tập đầu tiên (ep == 0)?"])
        S3 -- "Đúng (ep = 0)" --> S3a["Reset có seed: env.reset(seed=seed)"]
        S3 -- "Sai (ep > 0)" --> S3b["Reset tự nhiên: env.reset(seed=None)"]
        S3a --> S4["4. Chọn hành động a theo epsilon-greedy từ s"]
        S3b --> S4
    end

    S4 --> S5

    subgraph Flow3 ["LUỒNG 3: ĐI BƯỚC a, CHỌN a' & CẬP NHẬT Q-TABLE (BƯỚC 5)"]
        S5["5. Thực thi env.step(a) -> s', r, terminated, truncated"] --> S6(["6. Chạm đích hoặc rơi hố (terminated)?"])
        S6 -- "Có (terminated = True)" --> S6a["td_target = r; next_action = 0 (không bootstrap)"]
        S6 -- "Không (kể cả truncated)" --> S6b["Chọn a' theo epsilon-greedy từ s'; td_target = r + gamma * Q(s', a')"]
        S6a --> S7["7. Cập nhật Q(s, a) theo alpha; gán s = s', a = a'"]
        S6b --> S7
        S7 --> S8(["8. Kết thúc tập (terminated / truncated)?"])
        S8 -- "Chưa (đi tiếp với s, a mới)" --> S5
    end

    S8 -- "Đã kết thúc" --> S9

    subgraph Flow4 ["LUỒNG 4: CUỐI EPISODE & ĐÓNG GÓI (BƯỚC 6–7)"]
        S9["9. Ghi log & phân loại (win / hole / truncated)"] --> S10["10. Giảm epsilon = max(epsilon_min, epsilon * decay)"]
        S10 --> S11(["11. Đã chạy đủ num_episodes?"])
    end

    S11 -- "Chưa đủ (tập mới)" --> S3
    S11 -- "Đã đủ" --> Out(["12. Đóng gói build_train_result -> Đầu ra dict (Đánh giá Bước 7 với epsilon = 0)"])
```

### 4.2 Công thức cập nhật & 4 Quy tắc Kỹ thuật Cốt lõi
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma (1 - \mathbb{I}_{\text{terminated}}) Q(s', a') - Q(s, a) \right], \quad a' \sim \pi_{\varepsilon\text{-greedy}}(\cdot \mid s')$$

- **Bản chất On-policy (Bộ 5 `S-A-R-S'-A'`):** Chính sách thu thập dữ liệu (*behavior policy*) và chính sách mục tiêu (*target policy*) đều là $\varepsilon$-greedy. Hành động $a$ được chọn **trước vòng lặp** của mỗi episode; sau mỗi bước đi, hành động kế tiếp $a'$ được chọn theo $\varepsilon$-greedy trước khi cập nhật $Q(s, a)$, rồi gán trực tiếp $s \leftarrow s', a \leftarrow a'$ cho bước tiếp theo.
- **Rẽ nhánh `if terminated:` trước khi chọn `a'` (tránh `UnboundLocalError`):**
  - Khi `terminated == True` (chạm `G` hoặc rơi `H`), gán `td_target = reward` và `next_action = 0` (không dùng nữa vì vòng lặp dừng ngay).
  - Khi `terminated == False` (kể cả khi `truncated == True` do hết `max_steps_per_episode`), vẫn chọn `next_action = epsilon_greedy(...)` và giữ thành phần bootstrap $\gamma Q(s', a')$.
- **Chỉ gieo `seed` ở `ep == 0`:** Gọi `env.reset(seed=seed if ep == 0 else None)` để PRNG của Gymnasium tiến tự nhiên qua 10.000 episode, tránh lặp lại đúng 1 quỹ đạo ngẫu nhiên.
- **So sánh trực tiếp với Q-Learning (liên hệ Câu 2 Phần C):**
  - **Q-Learning (Off-policy):** Dùng $\max_{a'} Q(s', a')$ → giả định bước kế tiếp luôn hành động tối ưu, xu hướng **lạc quan** hơn.
  - **SARSA (On-policy):** Dùng $Q(s', a')$ với $a'$ từ $\varepsilon$-greedy → tính trực tiếp xác suất chọn nhầm/trượt ngã trong quá trình khám phá, xu hướng **thận trọng** và an toàn hơn trong môi trường rủi ro cao (`is_slippery=True`).

---

## 5. Smoke Test & Verification (Hướng Dẫn Kiểm Thử & Kết Quả Thực Nghiệm)

### 5.1 Câu lệnh & Kịch bản Smoke Test nhanh (~3.6 giây)
```bash
# macOS / Linux
.venv/bin/python -m pytest tests/test_sarsa.py -v

# Windows (PowerShell)
.\.venv\Scripts\python.exe -m pytest tests/test_sarsa.py -v
```

```python
from src import evaluate_policy, load_config, make_env, validate_train_result
from src.sarsa import train_sarsa

env = make_env(map_name="4x4", is_slippery=False, seed=42, max_episode_steps=100)
res = train_sarsa(env, {**load_config()["training"], "num_episodes": 3000, "epsilon_decay": 0.998, "seed": 42})
assert validate_train_result(res, n_states=16, n_actions=4)
assert evaluate_policy(env, res["Q"], num_episodes=200, seed=42)["win_rate"] == 1.0
env.close()
```

```text
tests/test_sarsa.py::test_sarsa_deterministic_4x4_reaches_100_percent PASSED        [ 25%]
tests/test_sarsa.py::test_sarsa_reproducibility_with_same_seed PASSED                [ 50%]
tests/test_sarsa.py::test_sarsa_truncation_outcome_separated_from_hole PASSED       [ 75%]
tests/test_sarsa.py::test_sarsa_slippery_nested_config_learns_policy PASSED         [100%]
============================== 4 passed in 3.63s ===============================
```

### 5.2 Kết quả huấn luyện thực tế (`notebooks/03-sarsa.ipynb`, `seed=42`)
| Kịch bản (`FrozenLake 4x4`) | Số tập Train | Tập Đánh giá ($\varepsilon=0$) | Tỉ lệ Thắng (`win_rate`) | Rơi hố (`hole_rate`) | Hết bước (`timeout_rate`) | Số bước TB (`avg_steps`) | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Không trơn (`is_slippery=False`)** | `3.000` | `200` | **100.0%** (`1.000`) | 0.0% | 0.0% | **6.00** | **ĐẠT (Tối ưu)** |
| **2. Băng trơn (`is_slippery=True`)** | `10.000` | `1.000` | **74.4%** (`0.744`) | **16.0%** | **9.6%** | **43.98** | **ĐẠT (Hội tụ, nhỉnh hơn Q-Learning)** |

- **Diễn tiến huấn luyện trên bản đồ `4x4` trơn (`10.000` episodes):** Tỉ lệ thắng trung bình 1.000 episode cuối đạt **`71.3%`** (`0.713`, độ lệch chuẩn `MA100 = 0.2446`); phân bố kết cục toàn quá trình train gồm `win = 39.15%`, `hole = 57.52%`, `truncated = 3.33%`.
- **Đối chiếu nhanh với Q-Learning trên cùng cấu hình (`is_slippery=True`, `seed=42`):** SARSA đạt tỉ lệ thắng cao hơn nhẹ (`74.4%` vs `72.4%`), đồng thời giảm cả tỉ lệ rơi hố (`16.0%` vs `16.5%`) lẫn tỉ lệ hết bước (`9.6%` vs `11.1%`).
- **Chính sách tham lam học được trên bản đồ `4x4` trơn** (`H` = hố, `G` = đích — agent chủ động đi tựa tường ở hàng trên và cột trái để giảm rủi ro trượt xuống hố):
  ```text
  ← ↑ ↑ ↑
  ← H → H
  ↑ ↓ ← H
  H → ↓ G
  ```
