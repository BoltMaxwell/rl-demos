# rl-demos
Short Reinforcement Learning Demos

All plots save as PDF with 300 DPI by default.

## Cooperative Agents (Iterated Prisoner's Dilemma)

Three different approaches to learning cooperation in the IPD. Shared utilities in `utils.py`.

This demo adapted from https://github.com/QB3/ivado_bootcamp_tutorial/tree/main. This was my favorite demo from the IVADO bootcamp.

All scripts automatically save plots to the `results/` directory.

### 1. Decentralized Q-learning (`coop_decentralized.py`)
Two agents with separate Q-functions learning independently.
```bash
python3 coop_decentralized.py
python3 coop_decentralized.py --max-iter 20000 --n-curves 10
```
Saves to: `results/coop_decentralized.pdf`

### 2. Self-play Q-learning (`coop_selfplay.py`)
Single shared Q-function with symmetric learning.
```bash
python3 coop_selfplay.py
python3 coop_selfplay.py --max-iter 5000 --n-curves 20
```
Saves to: `results/coop_selfplay.pdf`

### 3. PPO (`coop_ppo.py`)
Deep RL with neural networks and actor-critic architecture.
```bash
python3 coop_ppo.py
python3 coop_ppo.py --episodes 200 --shared-rewards
```
Saves to: `results/coop_ppo_agent1.pdf` and `results/coop_ppo_agent2.pdf`

## FrozenLake

Classic Q-learning and SARSA implementations. Shared utilities in `frozenlake_utils.py`.

### Q-learning (`frozenlake_q_learning.py`)
Off-policy TD control with epsilon-greedy exploration.
```bash
python3 frozenlake_q_learning.py --episodes 100000 --slippery
python3 frozenlake_q_learning.py --episodes 50000 --alpha 0.2 --gamma 0.99
```

### SARSA (`frozenlake_sarsa.py`)
On-policy TD control.
```bash
python3 frozenlake_sarsa.py --episodes 100000 --slippery
python3 frozenlake_sarsa.py --episodes 50000 --alpha 0.15 --gamma 0.95
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
