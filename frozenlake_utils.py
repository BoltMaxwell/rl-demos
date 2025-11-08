"""Shared utilities for FrozenLake Q-learning and SARSA."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import gymnasium as gym


ACTIONS = ["←", "↓", "→", "↑"]
ACTION_VEC = {
    0: (-0.45, 0.0),   # left
    1: (0.0, 0.45),    # down
    2: (0.45, 0.0),    # right
    3: (0.0, -0.45),   # up
}


def make_env(seed: int, is_slippery: bool = True):
    """Create FrozenLake environment with seeded RNG."""
    env = gym.make("FrozenLake-v1", is_slippery=is_slippery)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def epsilon_schedule(t, t_max, eps_start=1.0, eps_final=0.05):
    """Linear epsilon decay schedule."""
    frac = min(1.0, t / t_max)
    return eps_final + (eps_start - eps_final) * (1.0 - frac)


def eps_greedy(Q, s, nA, eps, rng):
    """Epsilon-greedy action selection."""
    return rng.integers(nA) if (rng.random() < eps) else int(np.argmax(Q[s]))


def evaluate_greedy(Q, is_slippery=True, n_eval=100, seed=2025):
    """Evaluate greedy policy and return win rate."""
    env = make_env(seed, is_slippery=is_slippery)
    wins = 0
    for k in range(n_eval):
        s, _ = env.reset(seed=seed + k)
        done = False
        steps = 0
        while not done and steps < 200:
            a = int(np.argmax(Q[s]))
            s, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            steps += 1
        wins += r
    env.close()
    return wins / n_eval


def plot_learning_curve(returns, eval_pts, eval_means, out_dir="results", 
                        title="FrozenLake-v1", filename="frozenlake_curve.pdf"):
    """Plot learning curve with episode returns and evaluation points."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    plt.figure()
    x = np.arange(len(returns))
    plt.scatter(x, returns, s=6, alpha=0.08, label="episode return")
    
    # Rolling average
    if len(returns) > 100:
        k = 201
        sma = np.convolve(returns, np.ones(k) / k, mode="valid")
        xs = np.arange(k // 2, k // 2 + len(sma))
        plt.plot(xs, sma, linewidth=2, label=f"{k}-ep moving average")
    
    # Greedy eval points
    if len(eval_pts):
        plt.scatter(eval_pts, eval_means, s=35, label="greedy eval win rate")
    
    plt.xlabel("Episode")
    plt.ylabel("Return / Win rate")
    plt.ylim(-0.05, 1.05)
    plt.title(title)
    plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    plt.legend()
    plt.tight_layout()
    sns.despine(trim=True)
    plt.savefig(out / filename, dpi=300)
    plt.close()


def plot_policy_grid(Q, desc, out_path="results/frozenlake_policy.pdf", title=None):
    """Visualize greedy policy as arrows over state-value heatmap."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Fallback to default 4x4 if desc is missing
    if desc is None:
        desc = np.asarray([list("SFFF"), list("FHFH"), list("FFFH"), list("HFFG")], dtype="c")
    
    nrows, ncols = desc.shape
    values = Q.max(axis=1).reshape(nrows, ncols)
    
    # Identify special tiles
    holes = (desc == b"H")
    start = (desc == b"S")
    goal = (desc == b"G")
    
    # Plot value heatmap
    plt.figure(figsize=(6, 6))
    im = plt.imshow(values, origin="upper", cmap="Blues",
                    vmin=np.nanmin(values), vmax=np.nanmax(values))
    
    # Color overlays for special tiles
    overlay = np.zeros((*desc.shape, 4))
    overlay[..., 3] = 0.0  # transparent by default
    overlay[holes] = [0.1, 0.1, 0.1, 0.9]    # holes = near black
    overlay[start] = [0.8, 0.8, 0.8, 0.8]    # start = light gray
    overlay[goal] = [1.0, 0.84, 0.0, 0.9]    # goal = gold
    plt.imshow(overlay, origin="upper")
    
    # Draw greedy policy arrows
    xs, ys, us, vs = [], [], [], []
    for i in range(nrows):
        for j in range(ncols):
            ch = desc[i, j].decode()
            if ch in ("H", "G"):  # terminal tiles: no arrow
                continue
            idx = i * ncols + j
            a = int(np.argmax(Q[idx]))
            dx, dy = ACTION_VEC[a]
            xs.append(j)
            ys.append(i)
            us.append(dx)
            vs.append(dy)
    
    plt.quiver(xs, ys, us, vs, angles="xy", scale_units="xy", scale=1,
               width=0.010, color="k", pivot="mid")
    
    # Annotate S/G/H letters
    for i in range(nrows):
        for j in range(ncols):
            ch = desc[i, j].decode()
            if ch in ("S", "G", "H"):
                plt.text(j, i, ch, ha="center", va="center",
                        fontsize=14, fontweight="bold",
                        color=("white" if ch == "H" else "black"))
    
    plt.xticks(range(ncols))
    plt.yticks(range(nrows))
    plt.gca().set_xticks(np.arange(-.5, ncols, 1), minor=True)
    plt.gca().set_yticks(np.arange(-.5, nrows, 1), minor=True)
    plt.grid(which="minor", color="k", linewidth=0.5)
    plt.colorbar(im, fraction=0.046, pad=0.04, label="State value  maxₐ Q(s,a)")
    plt.title(title or "FrozenLake — Greedy Policy & State Values")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

