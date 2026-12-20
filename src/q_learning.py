"""WP2.1 — Lê Minh Tân: Cài đặt thuật toán Q-Learning (Off-policy TD Control) trên FrozenLake."""

from __future__ import annotations

from typing import Any, Mapping

import gymnasium as gym
import numpy as np

from src.contract import build_train_result
from src.utils import classify_outcome, epsilon_greedy, extract_train_params, set_seed


# Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
def train_q_learning(
    env: gym.Env,
    config: Mapping[str, Any] | None,
    verbose: bool = False,
    log_every: int = 1000,
) -> dict[str, Any]:
    """Huấn luyện tác tử Q-Learning (Off-policy TD Control) trên môi trường FrozenLake.

    - Input:
        + env: Môi trường FrozenLake-v1 tạo bằng make_env(...), observation_space Discrete(16) hoặc Discrete(64), action_space Discrete(4).
        + config: Dict cấu hình YAML lồng nhau (load_config) hoặc dict phẳng; được chuẩn hóa bằng extract_train_params
          (num_episodes, max_steps_per_episode, alpha, gamma, epsilon_start, epsilon_min, epsilon_decay, seed).
        + verbose: In tiến trình huấn luyện (epsilon, win rate) sau mỗi log_every episode (mặc định False).
        + log_every: Số episode giữa 2 lần in tiến trình khi verbose=True (mặc định 1000).
    - Output:
        + result: Dict chuẩn build_train_result gồm:
            * "Q": Q-table đã học, np.ndarray shape (n_states, n_actions), ví dụ (16, 4).
            * "rewards": Tổng reward mỗi episode, list độ dài num_episodes (giá trị 0.0 hoặc 1.0).
            * "outcomes": Kết cục mỗi episode "win" | "hole" | "truncated", list độ dài num_episodes.
            * "epsilons": Epsilon đã dùng ở mỗi episode, list độ dài num_episodes.
            * "steps": Số bước đi mỗi episode, list độ dài num_episodes.
            * "algorithm": "q_learning"; "config": dict tham số đã chuẩn hóa.
    """
    params = extract_train_params(config)  # Hỗ trợ cả config YAML đầy đủ hoặc dict phẳng
    num_episodes = params["num_episodes"]
    max_steps = params["max_steps_per_episode"]
    alpha, gamma = params["alpha"], params["gamma"]
    epsilon_min, epsilon_decay = params["epsilon_min"], params["epsilon_decay"]

    # Bước 1 — Khởi tạo: Q-table toàn 0, epsilon = epsilon_start (1.0)
    rng = set_seed(params["seed"], env=env)
    n_states, n_actions = int(env.observation_space.n), int(env.action_space.n)
    Q = np.zeros((n_states, n_actions), dtype=float)
    epsilon = params["epsilon_start"]

    rewards: list[float] = []
    outcomes: list[str] = []
    epsilons: list[float] = []
    steps: list[int] = []

    # Bước 2 — Huấn luyện qua nhiều episode
    for ep in range(num_episodes):
        # 1. Reset môi trường (CHỈ gieo seed ở episode đầu tiên)
        state, _ = env.reset(seed=params["seed"] if ep == 0 else None)
        state = int(state)
        terminated = truncated = False
        ep_reward, ep_steps, last_reward = 0.0, 0, 0.0

        while not (terminated or truncated):
            # 2. Chọn hành động theo epsilon-greedy (behavior policy)
            action = epsilon_greedy(Q, state, epsilon, env=env, rng=rng)

            # 3. Nhận (s', r)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state, reward = int(next_state), float(reward)
            terminated, truncated = bool(terminated), bool(truncated)
            ep_steps += 1
            if ep_steps >= max_steps and not terminated:
                truncated = True  # Chạm giới hạn bước của cấu hình

            # 4. Cập nhật Q-table (target policy = greedy -> dùng max Q(s', .))
            #    terminated (GOAL/HOLE): không bootstrap; truncated: VẪN bootstrap
            if terminated:
                td_target = reward
            else:
                td_target = reward + gamma * float(np.max(Q[next_state]))
            Q[state, action] += alpha * (td_target - Q[state, action])

            ep_reward += reward
            last_reward = reward
            state = next_state  # 5. Lặp đến khi kết thúc episode

        # Ghi log episode và giảm dần epsilon sau mỗi episode
        rewards.append(ep_reward)
        outcomes.append(classify_outcome(last_reward, terminated, truncated))
        epsilons.append(epsilon)  # epsilon đã dùng trong episode này
        steps.append(ep_steps)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if verbose and (ep + 1) % log_every == 0:
            recent_win = float(np.mean(rewards[-log_every:]))
            print(
                f"  Episode {ep + 1:>6}/{num_episodes} | epsilon={epsilons[-1]:.4f} "
                f"| win rate {log_every} ep gần nhất = {recent_win:.3f}"
            )

    return build_train_result(
        Q=Q,
        rewards=rewards,
        outcomes=outcomes,
        epsilons=epsilons,
        steps=steps,
        algorithm="q_learning",
        config=params,
    )
