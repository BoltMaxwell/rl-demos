"""Self-play Q-learning for Iterated Prisoner's Dilemma.

Single shared Q-function with symmetric learning.
0 = Defect, 1 = Cooperate

Usage:
    python3 coop_selfplay.py
    python3 coop_selfplay.py --save results/selfplay.png
"""
import argparse
import numpy as np
from sklearn.utils import check_random_state
import matplotlib.pyplot as plt

from utils import (
    create_reward_structure, 
    initialize_Q, 
    plot_selfplay_results
)

rng = check_random_state(6)


def run_selfplay_qlearning(
    rewards,
    gamma=0.6,
    alpha=0.001,
    max_iter=2_000,
    list_epsilon=[0.01, 0.05, 0.1],
    n_curves=10,
    bad_init=False
):
    """Run self-play Q-learning with a single shared Q-function."""
    Q0 = initialize_Q(rewards, gamma, bad_init)
    dict_res = {}
    
    for epsilon in list_epsilon:
        list_diff_Q_final = []
        for idx_curve in range(n_curves):
            Q = Q0.copy()
            list_diff_Q = []
            
            a1 = 0
            a2 = 0
            
            for t in range(max_iter):
                best_action = Q[a1, a2].argmax()
                a1_old = a1
                a2_old = a2
                
                # Both agents use same policy with independent exploration
                if rng.rand(1) > epsilon:
                    a1 = best_action
                else:
                    a1 = 1 - best_action
                    
                if rng.rand(1) > epsilon:
                    a2 = best_action
                else:
                    a2 = 1 - best_action
                
                # Single Q-learning update
                Q[a1_old, a2_old, a1] += alpha * (
                    rewards[a1, a2] + gamma * Q[a1, a2].max() - Q[a1_old, a2_old, a1]
                )
                
                diff_Q = Q[:, :, 1] - Q[:, :, 0]
                list_diff_Q.append(diff_Q)
            
            list_diff_Q = np.array(list_diff_Q)
            list_diff_Q_final.append(list_diff_Q.copy())
        
        list_diff_Q_final = np.array(list_diff_Q_final)
        dict_res[epsilon] = list_diff_Q_final.copy()
    
    return dict_res


def main():
    parser = argparse.ArgumentParser(description='Self-play Q-learning for IPD')
    parser.add_argument('--max-iter', type=int, default=2_000,
                       help='Number of iterations')
    parser.add_argument('--n-curves', type=int, default=10,
                       help='Number of runs per epsilon')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("Self-play Q-learning: Single shared Q-function")
    print("="*60 + "\n")
    
    # Setup
    g = 1.8
    rewards = create_reward_structure(g)
    gamma = 0.6
    alpha = 0.001
    list_epsilon = [0.01, 0.05, 0.1]
    
    print(f"Parameters: g={g}, gamma={gamma}, alpha={alpha}, max_iter={args.max_iter}")
    print(f"Testing epsilon values: {list_epsilon}")
    print(f"Running {args.n_curves} curves per epsilon\n")
    
    # Run
    dict_res = run_selfplay_qlearning(
        rewards, gamma, alpha, args.max_iter, list_epsilon, args.n_curves
    )
    
    # Plot and save
    print("Generating plots...")
    fig = plot_selfplay_results(dict_res, list_epsilon, args.max_iter)
    fig.savefig("results/coop_selfplay.pdf", bbox_inches='tight', dpi=300)
    print("Plot saved to results/coop_selfplay.pdf")


if __name__ == '__main__':
    main()

