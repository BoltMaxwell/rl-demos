"""Decentralized Q-learning for Iterated Prisoner's Dilemma.

Two agents with separate Q-functions learning independently.
0 = Defect, 1 = Cooperate

Usage:
    python3 coop_decentralized.py
    python3 coop_decentralized.py --save results/decentralized.png
"""
import argparse
import numpy as np
from sklearn.utils import check_random_state
import matplotlib.pyplot as plt

from utils import (
    create_reward_structure, 
    initialize_Q, 
    plot_q_learning_results
)

rng = check_random_state(6)


def get_next_action(Q, a1, a2, epsilon):
    """Epsilon-greedy action selection."""
    best_action = Q[a1, a2].argmax()
    if rng.rand(1) > epsilon:
        next_action = best_action
    else:
        next_action = 1 - best_action
    return next_action


def run_decentralized_qlearning(
    rewards,
    gamma=0.6,
    alpha=0.001,
    max_iter=10_000,
    list_epsilon=[0., 0.001, 0.01, 0.05],
    n_curves=1,
    bad_init=False
):
    """Run decentralized Q-learning with two separate agents."""
    Q0 = initialize_Q(rewards, gamma, bad_init)
    dict_res = {}
    
    for epsilon in list_epsilon:
        list_diff_Q_final1 = []
        for idx_curve in range(n_curves):
            Q1 = Q0.copy()
            Q2 = Q0.copy()
            list_diff_Q1 = []
            
            a1 = 0
            a2 = 0
            
            for t in range(max_iter):
                next_action1 = get_next_action(Q1, a1, a2, epsilon)
                next_action2 = get_next_action(Q2, a2, a1, epsilon)
                
                Q1[a1, a2, next_action1] += alpha * (
                    rewards[next_action1, next_action2] + 
                    gamma * Q1[next_action1, next_action2].max() - 
                    Q1[a1, a2, next_action1]
                )
                
                Q2[a2, a1, next_action2] += alpha * (
                    rewards[next_action2, next_action1] + 
                    gamma * Q2[next_action2, next_action1].max() - 
                    Q2[a2, a1, next_action2]
                )
                
                a1 = next_action1
                a2 = next_action2
                
                diff_Q1 = Q2[:, :, 1] - Q2[:, :, 0]
                list_diff_Q1.append(diff_Q1)
            
            list_diff_Q1 = np.array(list_diff_Q1)
            list_diff_Q_final1.append(list_diff_Q1.copy())
        
        list_diff_Q_final1 = np.array(list_diff_Q_final1)
        dict_res[epsilon] = list_diff_Q_final1.copy()
    
    return dict_res


def main():
    parser = argparse.ArgumentParser(description='Decentralized Q-learning for IPD')
    parser.add_argument('--max-iter', type=int, default=10_000,
                       help='Number of iterations')
    parser.add_argument('--n-curves', type=int, default=1,
                       help='Number of runs per epsilon')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("Decentralized Q-learning: Two agents with separate Q-functions")
    print("="*60 + "\n")
    
    # Setup
    g = 1.8
    rewards = create_reward_structure(g)
    gamma = 0.6
    alpha = 0.001
    list_epsilon = [0., 0.001, 0.01, 0.05]
    
    print(f"Parameters: g={g}, gamma={gamma}, alpha={alpha}, max_iter={args.max_iter}")
    print(f"Testing epsilon values: {list_epsilon}")
    print(f"Running {args.n_curves} curve(s) per epsilon\n")
    
    # Run
    dict_res = run_decentralized_qlearning(
        rewards, gamma, alpha, args.max_iter, list_epsilon, args.n_curves
    )
    
    # Plot and save
    print("Generating plots...")
    fig = plot_q_learning_results(dict_res, list_epsilon, args.max_iter)
    fig.savefig("results/coop_decentralized.pdf", bbox_inches='tight', dpi=300)
    print("Plot saved to results/coop_decentralized.pdf")


if __name__ == '__main__':
    main()

