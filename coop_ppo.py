"""PPO for Iterated Prisoner's Dilemma.

Deep RL with neural networks and actor-critic architecture.
0 = Cooperate, 1 = Defect (note: reversed from Q-learning!)

Usage:
    python3 coop_ppo.py
    python3 coop_ppo.py --save results/ppo.png
    python3 coop_ppo.py --episodes 200 --shared-rewards
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("ERROR: PyTorch is required but not installed.")
    print("Install with: pip install torch")
    exit(1)


class IPD:
    """Iterated Prisoner's Dilemma environment."""
    def __init__(self, device, batch_size, shared_rewards=False):
        self.device = device
        self.n_actions = 2
        self.batch_size = batch_size
        self.payout = torch.Tensor([[3.0, 0], [5, 1]]).repeat(batch_size, 1, 1).to(device)
        self.last_obs_1 = torch.zeros((batch_size, 4))
        self.last_obs_2 = torch.zeros((batch_size, 4))
        self.last_rew_1 = 0.01 * torch.ones((batch_size, 1))
        self.last_rew_2 = 0.01 * torch.ones((batch_size, 1))
        self.shared_rewards = shared_rewards

    def step(self, actions):
        a1, a2 = actions
        a1 = torch.nn.functional.one_hot(a1, 2)
        a2 = torch.nn.functional.one_hot(a2, 2)

        obs_1 = torch.cat([a1, a2], dim=1)
        obs_2 = torch.cat([a2, a1], dim=1)

        a1 = a1.reshape(self.batch_size, 1, a1.shape[1])
        a2 = a2.reshape(self.batch_size, a2.shape[1], 1)
        a1 = a1.float()
        a2 = a2.float()

        payout_T = torch.transpose(self.payout, 2, 1)
        r1 = torch.bmm(torch.bmm(a1, self.payout), a2)
        r2 = torch.bmm(torch.bmm(a1, payout_T), a2)

        self.last_obs_1 = obs_1.float()
        self.last_obs_2 = obs_2.float()
        self.last_rew_1 = r1
        self.last_rew_2 = r2

        r1 = r1.flatten()
        r2 = r2.flatten()

        if self.shared_rewards:
            ret_rew = (r1 + r2, r1 + r2)
        else:
            ret_rew = (r1, r2)

        return (obs_1.float(), obs_2.float()), ret_rew

    def obs(self):
        return (
            self.last_obs_1.float().to(self.device),
            self.last_obs_2.float().to(self.device),
        )


class FCNet(nn.Module):
    """Fully connected network for actor-critic."""
    def __init__(self, in_size, out_size, device, hidden_size=40, num_hidden_layers=1):
        super(FCNet, self).__init__()

        layers = []
        current_size = in_size

        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(current_size, hidden_size))
            layers.append(nn.ReLU())
            current_size = hidden_size

        self.shared_net = nn.Sequential(*layers)
        self.policy_head = nn.Linear(current_size, out_size)
        self.value_head = nn.Linear(current_size, 1)
        self.to(device)

    def forward(self, x):
        shared_features = self.shared_net(x)
        logits = self.policy_head(shared_features)
        value = self.value_head(shared_features)
        return value, logits


class Agent:
    """Agent with network and policy."""
    def __init__(self, network, policy_fn):
        self.network = network
        self.policy_fn = policy_fn

    def act(self, obs):
        value, logits = self.network(obs)
        actions, log_probs = self.policy_fn(logits)
        return actions, value.squeeze(-1), log_probs


def epsilon_softmax_policy(logits, epsilon=0.1):
    """Epsilon-greedy softmax policy."""
    batch_size, num_actions = logits.shape
    explore_mask = torch.rand(batch_size) < epsilon

    probs = F.softmax(logits, dim=-1)
    exploit_actions = torch.multinomial(probs, 1).squeeze(-1)
    explore_actions = torch.randint(0, num_actions, (batch_size,))
    actions = torch.where(explore_mask, explore_actions, exploit_actions)

    return actions, F.log_softmax(logits, dim=-1)


def play_episodes(agents, env, num_steps=100):
    """Play episodes and collect batch data."""
    batch_data = {
        "obs": ([], []),
        "actions": ([], []),
        "rewards": ([], []),
        "values": ([], []),
        "log_probs": ([], []),
    }

    with torch.no_grad():
        for step in range(num_steps):
            curr_obs = env.obs()

            agent_1_output = agents[0].act(curr_obs[0])
            agent_2_output = agents[1].act(curr_obs[1])

            agent_actions = (agent_1_output[0], agent_2_output[0])
            agent_values = (agent_1_output[1], agent_2_output[1])
            agent_log_probs = (agent_1_output[2], agent_2_output[2])

            _, curr_reward = env.step(agent_actions)

            for agent_idx in range(2):
                batch_data["obs"][agent_idx].append(curr_obs[agent_idx])
                batch_data["actions"][agent_idx].append(agent_actions[agent_idx])
                batch_data["rewards"][agent_idx].append(curr_reward[agent_idx])
                batch_data["values"][agent_idx].append(agent_values[agent_idx])
                batch_data["log_probs"][agent_idx].append(agent_log_probs[agent_idx])

        last_values = (agents[0].act(curr_obs[0])[1], agents[1].act(curr_obs[1])[1])

    for k, v in batch_data.items():
        batch_data[k] = (torch.stack(v[0], dim=0), torch.stack(v[1], dim=0))

    return batch_data, last_values


def compute_gae(agent_batch_data, agent_last_values, gae_lambda, gamma):
    """Compute Generalized Advantage Estimation."""
    advantages = torch.zeros_like(agent_batch_data["rewards"])

    num_steps = len(agent_batch_data["rewards"])
    last_gae = 0
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_val = agent_last_values
        else:
            next_val = agent_batch_data["values"][t + 1]

        delta = agent_batch_data["rewards"][t] + gamma * next_val - agent_batch_data["values"][t]
        last_gae = delta + gamma * gae_lambda * last_gae
        advantages[t] = last_gae

    returns = advantages + agent_batch_data["values"]
    return advantages, returns


def get_agent_data(batch_data, agent_idx):
    """Extract data for a specific agent."""
    return {k: v[agent_idx] for k, v in batch_data.items()}


def add_advantages_returns(agent_data, agent_last_values, gae_lambda, gamma):
    """Add advantages and returns to agent data."""
    advantages, returns = compute_gae(agent_data, agent_last_values, gae_lambda, gamma)
    agent_data["advantages"] = advantages
    agent_data["returns"] = returns
    return agent_data


def create_minibatches(agent_data, num_minibatches):
    """Create minibatches for training."""
    minibatches = []
    num_steps, batch_size = agent_data["obs"].shape[:2]
    total_samples = num_steps * batch_size
    indices = torch.randperm(total_samples)
    minibatch_size = total_samples // num_minibatches

    for i in range(num_minibatches):
        start_idx = i * minibatch_size
        end_idx = (i + 1) * minibatch_size if i < num_minibatches - 1 else total_samples
        minibatch_indices = indices[start_idx:end_idx]

        minibatch_data = {}
        for key, value in agent_data.items():
            flat_value = value.view(-1, *value.shape[2:])
            minibatch_data[key] = flat_value[minibatch_indices]

        minibatches.append(minibatch_data)

    return minibatches


def compute_loss(agent_minibatch, network, clip_eps=0.2, value_coeff=0.5, entropy_coeff=0.01):
    """Compute PPO loss."""
    values, action_logits = network(agent_minibatch["obs"])
    actions = agent_minibatch["actions"].unsqueeze(-1)

    log_probs = F.log_softmax(action_logits, dim=-1)
    current_log_probs = log_probs.gather(dim=-1, index=actions).squeeze(-1)
    old_log_probs = agent_minibatch["log_probs"].gather(dim=-1, index=actions).squeeze(-1)

    probs = F.softmax(action_logits, dim=-1)
    entropy = -torch.sum(probs * log_probs, dim=-1)

    advantages = agent_minibatch["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    prob_ratio = torch.exp(current_log_probs - old_log_probs)
    clipped_ratio = prob_ratio.clip(1.0 - clip_eps, 1.0 + clip_eps)
    actor_loss = -torch.minimum(prob_ratio * advantages, clipped_ratio * advantages)

    old_values, returns = agent_minibatch["values"], agent_minibatch["returns"]
    value_pred_clipped = old_values + (values - old_values).clip(-clip_eps, clip_eps)
    value_losses = (values - returns) ** 2
    value_losses_clipped = (value_pred_clipped - returns) ** 2
    critic_loss = 0.5 * torch.maximum(value_losses, value_losses_clipped)

    total_loss = (
        actor_loss.mean() + value_coeff * critic_loss.mean() - entropy_coeff * entropy.mean()
    )

    return total_loss


def ppo_train_agent(
    agent_data, last_values, network, optimizer,
    clip_eps=0.2, value_coeff=0.5, entropy_coeff=0.01,
    gae_lambda=0.95, gamma=0.99, num_minibatches=16
):
    """Train agent using PPO."""
    agent_data = add_advantages_returns(agent_data, last_values, gae_lambda, gamma)
    data_minibatches = create_minibatches(agent_data, num_minibatches)

    for minibatch in data_minibatches:
        optimizer.zero_grad()
        loss = compute_loss(minibatch, network, clip_eps, value_coeff, entropy_coeff)
        loss.backward()
        optimizer.step()


def get_policy(network):
    """Extract policy probabilities for all states."""
    CC = torch.tensor([1.0, 0.0, 1.0, 0.0])
    DD = torch.tensor([0.0, 1.0, 0.0, 1.0])
    CD = torch.tensor([1.0, 0.0, 0.0, 1.0])
    DC = torch.tensor([0.0, 1.0, 1.0, 0.0])

    obs = torch.stack([CC, DD, CD, DC], dim=0)
    with torch.no_grad():
        _, logits = network(obs)
        probs = F.softmax(logits, dim=-1)

    return probs


def plot_defection_probabilities(policy_list, agent_id=0):
    """Plot evolution of defection probabilities by state."""
    state_names = ["CC", "DD", "CD", "DC"]

    defection_probs = []
    for policy in policy_list:
        defection_probs.append(policy[:, 1].numpy())

    defection_probs = np.array(defection_probs)

    plt.figure(figsize=(10, 6))

    for state_idx, state_name in enumerate(state_names):
        plt.plot(defection_probs[:, state_idx], label=f"State {state_name}", marker="o")

    plt.xlabel("Training Iteration")
    plt.ylabel("Probability of Defection")
    plt.title(f"Agent {agent_id+1}: Evolution of Defection Probabilities by State")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    plt.tight_layout()


def run_ppo(
    num_episodes=100, num_steps=16, batch_size=4,
    hidden_size=64, num_hidden_layers=2, lr=3e-4,
    epsilon=0.1, shared_rewards=True
):
    """Run PPO training on IPD."""
    device = "cpu"
    env = IPD(device, batch_size=batch_size, shared_rewards=shared_rewards)
    networks = [FCNet(4, 2, device, hidden_size=hidden_size, 
                     num_hidden_layers=num_hidden_layers) for _ in range(2)]
    optimizers = [torch.optim.Adam(network.parameters(), lr=lr) for network in networks]
    agents = [
        Agent(networks[0], lambda logits: epsilon_softmax_policy(logits, epsilon=epsilon)) 
        for _ in range(2)
    ]

    policies = ([], [])
    for episode in range(num_episodes):
        batch_data, last_values = play_episodes(agents, env, num_steps=num_steps)
        for agent_idx in range(2):
            ppo_train_agent(
                get_agent_data(batch_data, agent_idx),
                last_values[agent_idx],
                networks[agent_idx],
                optimizers[agent_idx],
            )

            curr_policy = get_policy(networks[agent_idx])
            policies[agent_idx].append(curr_policy)
        
        if (episode + 1) % 20 == 0:
            print(f"Episode {episode + 1}/{num_episodes} completed")

    return policies


def main():
    parser = argparse.ArgumentParser(description='PPO for IPD')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of training episodes')
    parser.add_argument('--shared-rewards', action='store_true',
                       help='Use shared rewards')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("PPO: Deep RL with neural networks")
    print("="*60 + "\n")
    
    # Setup
    num_steps = 16
    batch_size = 4
    hidden_size = 64
    num_hidden_layers = 2
    lr = 3e-4
    epsilon = 0.1
    
    print(f"Parameters: episodes={args.episodes}, steps={num_steps}, batch_size={batch_size}")
    print(f"Network: hidden_size={hidden_size}, layers={num_hidden_layers}")
    print(f"Training: lr={lr}, epsilon={epsilon}, shared_rewards={args.shared_rewards}\n")
    
    # Run
    print("Training agents...")
    policies = run_ppo(
        args.episodes, num_steps, batch_size, hidden_size, 
        num_hidden_layers, lr, epsilon, args.shared_rewards
    )
    
    # Plot and save
    print("\nGenerating plots...")
    
    plot_defection_probabilities(policies[0], agent_id=0)
    plt.savefig("results/coop_ppo_agent1.pdf", bbox_inches='tight', dpi=300)
    plt.close()

    plot_defection_probabilities(policies[1], agent_id=1)
    plt.savefig("results/coop_ppo_agent2.pdf", bbox_inches='tight', dpi=300)
    plt.close()

    print("Plots saved to results/coop_ppo_agent1.pdf and results/coop_ppo_agent2.pdf")

if __name__ == '__main__':
    main()

