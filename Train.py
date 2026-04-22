"""
Sequential Resource Allocation under Uncertainty
=================================================
Proximal Policy Optimization (PPO) agent for sequential decision-making
under uncertainty with asymmetric reward structure.

The agent learns an optimal allocation policy given:
  - A state space encoding current context and history
  - A discrete action space (allocation sizes)
  - A reward function with asymmetric risk-adjusted returns

This formulation applies to: portfolio allocation, network resource scheduling,
bandwidth allocation in wireless systems, and any sequential betting/allocation
problem where expected-value maximization under variance constraints is needed.

MDP Formulation:
  State:   (feature_dim,) — context vector at time t
  Action:  discrete allocation size in {0, 1, 2, 3, 4} (0=skip, 4=max allocation)
  Reward:  EV-adjusted return with variance penalty
  Episode: T=200 time steps

Author: Your Name
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import json
import os
from dataclasses import dataclass
from typing import List, Tuple

# ─── Configuration ────────────────────────────────────────────────────────────

@dataclass
class PPOConfig:
    # Environment
    feature_dim:    int   = 16      # State feature dimension
    action_dim:     int   = 5       # Allocation sizes: 0–4 units
    episode_length: int   = 200     # Time steps per episode
    variance_penalty: float = 0.1  # Penalize high-variance allocations

    # PPO Hyperparameters
    gamma:          float = 0.99    # Discount factor
    gae_lambda:     float = 0.95    # GAE lambda for advantage estimation
    clip_epsilon:   float = 0.2     # PPO clipping parameter
    entropy_coef:   float = 0.01    # Entropy bonus (exploration)
    value_coef:     float = 0.5     # Value function loss coefficient
    max_grad_norm:  float = 0.5

    # Training
    num_episodes:   int   = 3000
    ppo_epochs:     int   = 4       # Number of PPO update epochs per rollout
    minibatch_size: int   = 64
    learning_rate:  float = 3e-4
    rollout_steps:  int   = 512     # Steps per rollout buffer

    # Logging
    log_interval:   int   = 100
    save_path:      str   = "checkpoints/ppo_best.pth"
    results_path:   str   = "results_ppo/"
    seed:           int   = 42


CFG = PPOConfig()


# ─── Environment ──────────────────────────────────────────────────────────────

class AllocationEnvironment:
    """
    Sequential allocation environment under uncertainty.

    At each step, the agent observes a feature vector and must decide
    how many units to allocate (0 = skip, 4 = maximum allocation).

    The environment has a hidden "edge" parameter that determines expected
    return per unit. The agent must learn to infer edge from features and
    allocate proportionally (Kelly-like optimal strategy).

    Reward = (actual_return × allocation) - variance_penalty × allocation²

    This reward structure:
      1. Rewards positive-EV allocations
      2. Penalizes over-allocation (variance penalty)
      3. Discourages allocating on negative-EV opportunities (action=0 is valid)
    """

    def __init__(self, cfg: PPOConfig, seed: int = 42):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.t   = 0
        self.state = None
        self.episode_rewards = []
        self.reset()

    def reset(self) -> np.ndarray:
        self.t = 0
        self._sample_episode_params()
        self.state = self._get_state()
        return self.state

    def _sample_episode_params(self):
        """Sample hidden environment parameters for this episode."""
        # Base edge: probability that outcome is favorable
        self.base_edge = self.rng.uniform(0.45, 0.65)
        # Noise level: how much the edge varies step-to-step
        self.noise_scale = self.rng.uniform(0.05, 0.15)

    def _get_state(self) -> np.ndarray:
        """
        Construct feature vector encoding observable context.
        Includes: time features, noisy edge signals, momentum, history.
        """
        # Time encoding
        t_norm = self.t / self.cfg.episode_length
        time_features = np.array([
            np.sin(2 * np.pi * t_norm),
            np.cos(2 * np.pi * t_norm),
            t_norm
        ])

        # Noisy observations of the true edge (agent must infer signal from noise)
        edge_signals = self.base_edge + self.rng.normal(0, self.noise_scale, size=8)
        edge_signals = np.clip(edge_signals, 0, 1).astype(np.float32)

        # Random context features (regime indicators)
        context = self.rng.normal(0, 1, size=5).astype(np.float32)

        state = np.concatenate([time_features, edge_signals, context]).astype(np.float32)
        assert len(state) == self.cfg.feature_dim, f"State dim mismatch: {len(state)} vs {self.cfg.feature_dim}"
        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Execute action (allocation size 0-4).
        Returns: (next_state, reward, done)
        """
        # True edge for this step (with noise)
        true_edge = self.base_edge + self.rng.normal(0, self.noise_scale * 0.5)
        true_edge = np.clip(true_edge, 0.1, 0.9)

        # Outcome: +1 (win) or -1 (lose) based on true edge
        outcome = 1.0 if self.rng.random() < true_edge else -1.0

        # Reward: EV return minus variance penalty
        reward = outcome * action - self.cfg.variance_penalty * (action ** 2)

        self.t += 1
        done = self.t >= self.cfg.episode_length
        next_state = self._get_state() if not done else np.zeros(self.cfg.feature_dim, dtype=np.float32)

        return next_state, float(reward), done


# ─── Actor-Critic Network ─────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    """
    Shared-backbone Actor-Critic for PPO.

    Shared feature extractor → two heads:
      Actor:  policy π(a|s) — action probabilities
      Critic: value V(s) — state value estimate

    Shared backbone reduces parameter count and encourages
    representations useful for both policy and value estimation.
    """

    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )

        self.actor  = nn.Linear(128, action_dim)   # logits → softmax → policy
        self.critic = nn.Linear(128, 1)             # → scalar value

    def forward(self, x):
        features = self.shared(x)
        logits   = self.actor(features)
        value    = self.critic(features).squeeze(-1)
        return logits, value

    def get_action(self, state: torch.Tensor):
        """Sample action and return (action, log_prob, value, entropy)."""
        logits, value = self(state)
        dist  = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value, dist.entropy()

    def evaluate(self, states: torch.Tensor, actions: torch.Tensor):
        """Evaluate log_probs and values for stored (state, action) pairs during PPO update."""
        logits, values = self(states)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), values, dist.entropy()


# ─── Rollout Buffer ───────────────────────────────────────────────────────────

class RolloutBuffer:
    """Stores transitions for one rollout, computes GAE advantages."""

    def __init__(self):
        self.states, self.actions, self.rewards    = [], [], []
        self.log_probs, self.values, self.dones    = [], [], []

    def store(self, state, action, reward, log_prob, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)

    def compute_returns_and_advantages(self, last_value: float, gamma: float, gae_lambda: float):
        """Generalized Advantage Estimation (GAE)."""
        advantages = []
        gae = 0.0
        values = self.values + [last_value]

        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + gamma * values[t + 1] * (1 - self.dones[t]) - values[t]
            gae   = delta + gamma * gae_lambda * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, self.values)]
        return advantages, returns

    def to_tensors(self, advantages, returns, device):
        states    = torch.tensor(np.array(self.states),    dtype=torch.float32).to(device)
        actions   = torch.tensor(np.array(self.actions),   dtype=torch.long).to(device)
        log_probs = torch.tensor(np.array(self.log_probs), dtype=torch.float32).to(device)
        advs      = torch.tensor(np.array(advantages),     dtype=torch.float32).to(device)
        rets      = torch.tensor(np.array(returns),        dtype=torch.float32).to(device)
        advs      = (advs - advs.mean()) / (advs.std() + 1e-8)  # Normalize
        return states, actions, log_probs, advs, rets

    def clear(self):
        self.__init__()


# ─── PPO Update ───────────────────────────────────────────────────────────────

def ppo_update(model, optimizer, states, actions, old_log_probs, advantages, returns, cfg: PPOConfig, device):
    """
    PPO clipped objective update.
    Runs multiple epochs over the rollout buffer with minibatch sampling.
    """
    total_policy_loss, total_value_loss, total_entropy = 0, 0, 0
    n = len(states)

    for _ in range(cfg.ppo_epochs):
        # Shuffle and minibatch
        indices = torch.randperm(n)
        for start in range(0, n, cfg.minibatch_size):
            idx = indices[start: start + cfg.minibatch_size]

            new_log_probs, values, entropy = model.evaluate(states[idx], actions[idx])

            # Policy ratio
            ratio = torch.exp(new_log_probs - old_log_probs[idx])

            # Clipped surrogate objective
            surr1 = ratio * advantages[idx]
            surr2 = torch.clamp(ratio, 1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon) * advantages[idx]
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss (clipped)
            value_loss  = nn.functional.mse_loss(values, returns[idx])

            # Entropy bonus (encourage exploration)
            entropy_loss = -entropy.mean()

            loss = policy_loss + cfg.value_coef * value_loss + cfg.entropy_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss  += value_loss.item()
            total_entropy     += entropy.mean().item()

    return total_policy_loss, total_value_loss, total_entropy


# ─── Training Loop ────────────────────────────────────────────────────────────

def train(cfg: PPOConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs(cfg.results_path, exist_ok=True)

    env    = AllocationEnvironment(cfg, seed=cfg.seed)
    model  = ActorCritic(cfg.feature_dim, cfg.action_dim).to(device)
    optim_ = optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    buffer = RolloutBuffer()

    episode_rewards = []
    history = {'episode_reward': [], 'policy_loss': [], 'value_loss': []}

    state = env.reset()
    ep_reward = 0
    best_avg_reward = -np.inf
    episode = 0

    total_steps = cfg.num_episodes * cfg.episode_length
    step = 0

    print(f"Training PPO for {cfg.num_episodes} episodes...")

    while step < total_steps:
        # Collect rollout
        for _ in range(cfg.rollout_steps):
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            action, log_prob, value, _ = model.get_action(state_t)

            next_state, reward, done = env.step(action.item())
            buffer.store(state, action.item(), reward, log_prob.item(), value.item(), float(done))

            ep_reward += reward
            state = next_state
            step += 1

            if done:
                episode_rewards.append(ep_reward)
                history['episode_reward'].append(ep_reward)
                ep_reward = 0
                episode  += 1
                state = env.reset()

        # Compute advantages
        with torch.no_grad():
            last_val = model(torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device))[1].item()
        advantages, returns = buffer.compute_returns_and_advantages(last_val, cfg.gamma, cfg.gae_lambda)
        states_t, actions_t, lp_t, adv_t, ret_t = buffer.to_tensors(advantages, returns, device)

        # PPO update
        pl, vl, _ = ppo_update(model, optim_, states_t, actions_t, lp_t, adv_t, ret_t, cfg, device)
        history['policy_loss'].append(pl)
        history['value_loss'].append(vl)
        buffer.clear()

        if episode > 0 and episode % cfg.log_interval == 0:
            recent = np.mean(episode_rewards[-cfg.log_interval:])
            print(f"Episode {episode:5d} | Avg Reward: {recent:7.3f} | PL: {pl:.4f} | VL: {vl:.4f}")

            if recent > best_avg_reward:
                best_avg_reward = recent
                torch.save(model.state_dict(), cfg.save_path)
                print(f"  ✓ Best model saved (avg_reward={recent:.3f})")

    return model, history


# ─── Backtesting ──────────────────────────────────────────────────────────────

def backtest(model, cfg: PPOConfig, num_episodes: int = 200, seed: int = 100):
    """
    Out-of-sample backtest on held-out episodes.
    Returns per-episode cumulative returns.
    """
    device = next(model.parameters()).device
    model.eval()
    env = AllocationEnvironment(cfg, seed=seed)
    results = []

    for _ in range(num_episodes):
        state = env.reset()
        ep_reward = 0
        done = False
        while not done:
            with torch.no_grad():
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                logits, _ = model(state_t)
                action = logits.argmax(1).item()   # Greedy at test time
            state, reward, done = env.step(action)
            ep_reward += reward
        results.append(ep_reward)

    return results


# ─── Plots ────────────────────────────────────────────────────────────────────

def plot_results(history, backtest_returns, cfg: PPOConfig):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Training curve
    rewards = history['episode_reward']
    window  = 50
    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
    axes[0].plot(rewards, alpha=0.3, color='steelblue', label='Raw')
    axes[0].plot(range(window-1, len(rewards)), smoothed, color='steelblue', label=f'{window}-ep MA')
    axes[0].set_title('Training Reward')
    axes[0].set_xlabel('Episode')
    axes[0].legend()

    # Loss curves
    axes[1].plot(history['policy_loss'], label='Policy Loss', alpha=0.7)
    axes[1].plot(history['value_loss'],  label='Value Loss',  alpha=0.7)
    axes[1].set_title('PPO Losses')
    axes[1].set_xlabel('Update')
    axes[1].legend()

    # Backtest distribution
    axes[2].hist(backtest_returns, bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    axes[2].axvline(np.mean(backtest_returns), color='red', linestyle='--', label=f'Mean={np.mean(backtest_returns):.2f}')
    axes[2].axvline(0, color='black', linestyle=':', alpha=0.5, label='Break-even')
    axes[2].set_title('Backtest Return Distribution')
    axes[2].set_xlabel('Episode Return')
    axes[2].legend()

    plt.suptitle('PPO Sequential Allocation — Training & Backtest Results', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.results_path, 'ppo_results.png'), dpi=150)
    plt.close()
    print(f"Results plot saved → {cfg.results_path}ppo_results.png")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    model, history = train(CFG)

    print("\nRunning out-of-sample backtest...")
    backtest_returns = backtest(model, CFG, num_episodes=200, seed=999)
    print(f"Backtest | Mean: {np.mean(backtest_returns):.3f} | "
          f"Std: {np.std(backtest_returns):.3f} | "
          f"Win Rate: {np.mean(np.array(backtest_returns) > 0):.3f}")

    plot_results(history, backtest_returns, CFG)

    with open(os.path.join(CFG.results_path, 'backtest_results.json'), 'w') as f:
        json.dump({
            'mean_return':  float(np.mean(backtest_returns)),
            'std_return':   float(np.std(backtest_returns)),
            'win_rate':     float(np.mean(np.array(backtest_returns) > 0)),
            'num_episodes': len(backtest_returns)
        }, f, indent=2)

    print("\nDone.")


if __name__ == '__main__':
    main()
