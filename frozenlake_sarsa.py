# SPDX-License-Identifier: MIT
# FrozenLake-v1 — Tabular SARSA (on-policy TD control)

import argparse
import numpy as np
import gymnasium as gym
from pathlib import Path

from frozenlake_utils import (
    make_env,
    epsilon_schedule,
    eps_greedy,
    evaluate_greedy,
    plot_learning_curve,
    plot_policy_grid
)

def train_sarsa(episodes=20000, alpha=0.1, gamma=0.95, seed=0, is_slippery=True,
                eval_every=1000, eval_episodes=200):
    rng = np.random.default_rng(seed)
    env = make_env(seed, is_slippery=is_slippery)
    nS = env.observation_space.n; nA = env.action_space.n
    Q = np.zeros((nS, nA), dtype=np.float64)

    returns, eval_pts, eval_means = [], [], []
    for ep in range(episodes):
        s, _ = env.reset(seed=seed+ep)
        eps = epsilon_schedule(ep, episodes)
        a = eps_greedy(Q, s, nA, eps, rng)

        done = False; G = 0.0
        while not done:
            s2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            if not done:
                a2 = eps_greedy(Q, s2, nA, eps, rng)
                td_target = r + gamma * Q[s2, a2]
            else:
                td_target = r
            Q[s, a] += alpha * (td_target - Q[s, a])
            s, a = s2, (a2 if not done else a)
            G += r
        returns.append(G)

        if (ep+1) % eval_every == 0:
            mean = evaluate_greedy(Q, is_slippery=is_slippery, n_eval=eval_episodes, seed=seed+123)
            eval_pts.append(ep+1); eval_means.append(mean)

    env.close()
    return Q, np.array(returns), np.array(eval_pts), np.array(eval_means)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100000)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slippery", action="store_true", help="Use slippery dynamics")
    args = ap.parse_args()

    Q, rets, epsx, evals = train_sarsa(episodes=args.episodes, alpha=args.alpha,
                                       gamma=args.gamma, seed=args.seed,
                                       is_slippery=args.slippery)

    # Plot curves
    plot_learning_curve(rets, epsx, evals, 
                       title="FrozenLake-v1 — SARSA",
                       filename="frozenlake_sarsa_curve.pdf")

    # Policy viz
    env = make_env(args.seed, is_slippery=args.slippery)
    desc = getattr(env.unwrapped, "desc", None)
    env.close()
    
    plot_policy_grid(Q, desc, out_path="results/frozenlake_sarsa_policy.pdf",
                     title="FrozenLake-v1 — SARSA (greedy policy)")
    
    np.save("results/frozenlake_SARSA_Q.npy", Q)
    print("Saved: results/frozenlake_sarsa_curve.pdf, results/frozenlake_sarsa_policy.pdf, results/frozenlake_SARSA_Q.npy")

if __name__ == "__main__":
    main()
