"""WP3.1 — Lưu Nhựt Tân: Cài đặt thuật toán SARSA (On-policy TD Control) trên FrozenLake."""

from __future__ import annotations

from typing import Any, Mapping

import gymnasium as gym
import numpy as np

from src.contract import build_train_result
from src.utils import classify_outcome, epsilon_greedy, extract_train_params, set_seed


# Q(s, a) <- Q(s, a) + alpha * [r + gamma * Q(s', a') - Q(s, a)]
def train_sarsa(
    env: gym.Env,
    config: Mapping[str, Any] | None = None,
    verbose: bool = False,
    log_every: int = 1000,
) -> dict[str, Any]:
    """Huấn luyện tác tử SARSA (On-policy TD Control) theo quy trình 7 bước trên FrozenLake.

    - Input:
        + env: Môi trường FrozenLake-v1 tạo bằng make_env(...), observation_space Discrete(16) hoặc Discrete(64), action_space Discrete(4).
        + config: Dict cấu hình YAML lồng nhau (load_config) hoặc dict phẳng; được chuẩn hóa bằng extract_train_params.
        + verbose: In tiến trình huấn luyện sau mỗi log_every episode (mặc định False).
        + log_every: Số episode giữa 2 lần in tiến trình khi verbose=True (mặc định 1000).
    - Output:
        + result: Dict chuẩn build_train_result (Q, rewards, outcomes, epsilons, steps, algorithm="sarsa", config).
    """
    # Bước 1–3: Thiết lập siêu tham số, xác định |S|, |A| và khởi tạo Q-table toàn 0
    params = extract_train_params(config)
    num_episodes = params["num_episodes"]
    max_steps = params["max_steps_per_episode"]
    alpha, gamma = params["alpha"], params["gamma"]
    epsilon_min, epsilon_decay = params["epsilon_min"], params["epsilon_decay"]
    seed = params["seed"]

    rng = set_seed(seed, env=env) if seed is not None else np.random.default_rng()
    n_states, n_actions = int(env.observation_space.n), int(env.action_space.n)
    Q = np.zeros((n_states, n_actions), dtype=float)
    epsilon = params["epsilon_start"]

    rewards: list[float] = []
    outcomes: list[str] = []
    epsilons: list[float] = []
    steps: list[int] = []

    # Bước 4–6: Huấn luyện qua num_episodes episode
    for ep in range(num_episodes):
        # Chỉ gieo seed ở episode đầu tiên để PRNG của Gymnasium tự tiến tiếp
        state, _ = env.reset(seed=seed if (seed is not None and ep == 0) else None)
        state = int(state)
        action = epsilon_greedy(Q, state, epsilon, env=env, rng=rng)

        terminated = truncated = False
        ep_reward, ep_steps, last_reward = 0.0, 0, 0.0

        while not (terminated or truncated):
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state, reward = int(next_state), float(reward)
            terminated, truncated = bool(terminated), bool(truncated)
            ep_steps += 1
            if ep_steps >= max_steps and not terminated:
                truncated = True

            # Rẽ nhánh trước khi chọn a': terminated không bootstrap; truncated vẫn bootstrap theo a'
            if terminated:
                td_target = reward
                next_action = 0  # Không dùng tiếp vì vòng lặp kết thúc ngay
            else:
                next_action = epsilon_greedy(Q, next_state, epsilon, env=env, rng=rng)
                td_target = reward + gamma * float(Q[next_state, next_action])

            Q[state, action] += alpha * (td_target - Q[state, action])

            ep_reward += reward
            last_reward = reward
            state, action = next_state, next_action

        rewards.append(ep_reward)
        outcomes.append(classify_outcome(last_reward, terminated, truncated))
        epsilons.append(epsilon)
        steps.append(ep_steps)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if verbose and log_every > 0 and (ep + 1) % log_every == 0:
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
        algorithm="sarsa",
        config=params,
    )
