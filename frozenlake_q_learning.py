import argparse
import numpy as np
import gymnasium as gym
from pathlib import Path

from frozenlake_utils import (
    make_env,
    epsilon_schedule,
    evaluate_greedy,
    plot_learning_curve,
    plot_policy_grid
)

def train_q_learning(
    episodes=10000,
    alpha=0.1,
    gamma=0.99,
    seed=0,
    is_slippery=True,
    eval_every=200,
    eval_episodes=50,
):
    env = make_env(seed, is_slippery=is_slippery)
    nS = env.observation_space.n
    nA = env.action_space.n
    Q = np.zeros((nS, nA), dtype=np.float64)

    returns = []
    eval_points = []
    eval_means = []

    for ep in range(episodes):
        s, _ = env.reset(seed=seed + ep)
        done = False
        eps = epsilon_schedule(ep, episodes)
        G = 0.0

        while not done:
            if np.random.rand() < eps:
                a = env.action_space.sample()
            else:
                a = int(np.argmax(Q[s]))

            s2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated

            # Q-learning target: r + gamma * max_a' Q[s']
            td_target = r + gamma * (np.max(Q[s2]) if not done else 0.0)
            Q[s, a] += alpha * (td_target - Q[s, a])

            s = s2
            G += r

        returns.append(G)

        # Periodic evaluation (greedy policy)
        if (ep + 1) % eval_every == 0:
            mean = evaluate_greedy(Q, is_slippery=is_slippery, n_eval=eval_episodes, seed=seed + 123)
            eval_points.append(ep + 1)
            eval_means.append(mean)

    env.close()
    return Q, np.array(returns), np.array(eval_points), np.array(eval_means)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slippery", action="store_true", help="Use slippery dynamics")
    args = parser.parse_args()

    Q, returns, eval_pts, eval_means = train_q_learning(
        episodes=args.episodes, alpha=args.alpha, gamma=args.gamma, 
        seed=args.seed, is_slippery=args.slippery
    )
    
    # Get environment description for visualization
    env = make_env(args.seed, is_slippery=args.slippery)
    desc = getattr(env.unwrapped, "desc", None)
    env.close()

    # Plot results
    plot_learning_curve(returns, eval_pts, eval_means, 
                       title="FrozenLake-v1 — Q-learning",
                       filename="frozenlake_q_learning_curve.pdf")
    
    plot_policy_grid(Q, desc, out_path="results/frozenlake_q_learning_policy.pdf",
                    title="FrozenLake-v1 — Q-learning (greedy policy)")
    
    Path("results").mkdir(exist_ok=True)
    np.save("results/frozenlake_Q.npy", Q)

    print("Saved: results/frozenlake_Q.npy, results/frozenlake_q_learning_curve.pdf, "
          "results/frozenlake_q_learning_policy.pdf")

if __name__ == "__main__":
    main()
