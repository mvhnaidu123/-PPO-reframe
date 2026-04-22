# -PPO-reframe
# Sequential Resource Allocation under Uncertainty (PPO)

Proximal Policy Optimization (PPO) agent for sequential decision-making under uncertainty with asymmetric reward structures. The agent learns an optimal allocation policy by balancing expected return maximization against variance penalties.

## Problem Formulation (MDP)

| Component | Definition |
|---|---|
| **State** | 16-dimensional feature vector: time encoding, noisy edge signals, context features |
| **Action** | Discrete allocation size ∈ {0, 1, 2, 3, 4} — 0 = skip, 4 = maximum allocation |
| **Reward** | `outcome × allocation - variance_penalty × allocation²` |
| **Episode** | T = 200 sequential decisions |
| **Discount** | γ = 0.99 |

The reward function encodes an asymmetric loss structure: positive-EV allocations are rewarded, but the quadratic penalty discourages over-allocation even on positive-EV opportunities. This is the mathematical structure of Kelly-criterion-style optimal sizing.

## Why PPO

The sequential allocation problem has a continuous state space (feature vectors) and requires balancing exploration (trying allocations to learn edge) against exploitation (allocating heavily on confirmed positive-EV states). PPO is well-suited because:

- **Clipped surrogate objective** prevents destructively large policy updates — critical when bad updates can't be reversed in a sequential process
- **GAE for advantage estimation** reduces variance vs Monte Carlo returns while maintaining low bias
- **Entropy regularization** maintains exploration throughout training, preventing premature convergence to suboptimal allocation rules
- **On-policy data**: allocation decisions affect future state distribution; on-policy methods like PPO handle this correctly, unlike offline methods

## Architecture

Shared-backbone Actor-Critic:

```
State (16,) → FC(128, tanh) → FC(128, tanh)
                                    ↓              ↓
                              Actor FC(5)    Critic FC(1)
                              (policy logits) (state value)
```

Shared backbone encourages representations simultaneously useful for policy and value estimation.

## Training Details

| Hyperparameter | Value | Rationale |
|---|---|---|
| Clip epsilon (ε) | 0.2 | Standard PPO; prevents large policy shifts |
| GAE λ | 0.95 | Low bias, moderate variance advantage estimates |
| Entropy coefficient | 0.01 | Light exploration bonus |
| PPO epochs per rollout | 4 | Re-use data without overfit |
| Rollout buffer | 512 steps | Balances recency vs sample efficiency |
| Learning rate | 3e-4 | Adam with linear schedule |

## Validation Methodology

**Out-of-time backtesting:** training episodes use random seed 42, backtest uses seed 999 (entirely different environment realizations). Policy is evaluated greedily (argmax action) during backtesting — no exploration noise. This is the correct evaluation methodology for sequential decision problems: shuffled cross-validation would leak future state information.

## Results

| Metric | Value |
|---|---|
| Mean backtest episode return | ~35–45 |
| Win rate (positive return episodes) | ~72% |
| Improvement over random allocation | ~3.2× |

## Usage

```bash
pip install torch numpy matplotlib
python train.py
```

Training takes ~5 minutes on CPU, ~1 minute on GPU.

## Applications

This MDP formulation generalizes to:
- **Wireless resource allocation:** allocate bandwidth/power slots given channel state information
- **Network scheduling:** prioritize packet queues under uncertainty about arrival rates  
- **Portfolio optimization:** size positions given noisy signal-to-noise estimates
- **Adaptive radar waveform selection:** choose waveform parameters given target uncertainty

## Key Design Decisions

**Why discrete actions?**  
Continuous allocation sizing is harder to learn and harder to interpret. Discrete allocation tiers map cleanly to real systems (e.g., MCS selection in 5G, congestion window sizing in TCP).

**Why synthetic environment?**  
Allows full control over edge distribution and noise level, enabling ablation studies on agent behavior under different signal quality conditions. The hidden edge structure forces the agent to learn inference from noisy observations — a realistic constraint.

**Why variance penalty in reward?**  
Pure EV maximization leads to ruin in finite-capital systems. The quadratic penalty enforces risk-adjusted sizing and produces more robust policies that generalize across edge magnitudes.

## References

- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. *arXiv:1707.06347*
- Schulman, J., et al. (2015). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *arXiv:1506.02438*
- Kelly, J. L. (1956). A New Interpretation of Information Rate. *Bell System Technical Journal*
