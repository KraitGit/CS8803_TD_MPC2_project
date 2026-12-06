# Smooth Task Transitions in TD-MPC2 Without Additional Training

Final project of CS 8803 Deep Reinforcement Learning (Georgia Tech), Team 8.

A multi-task TD-MPC2 agent is told which task to solve by a learned task embedding.
We ask whether a walker can change task in mid-motion (stand, walk, run) more smoothly
than with an abrupt change of embedding. Everything runs at inference time on the frozen
official `mt30-317M` checkpoint. Nothing is trained.

## Methods

A switch from task $`A`$ to task $`B`$ happens at step $`T`$, with a transition window of $`W`$ steps.

| Method | What changes |
|---|---|
| Hard switch (baseline) | The embedding jumps from $`e_A`$ to $`e_B`$ at $`T`$. |
| Embedding interpolation | $`e(t) = (1-\alpha)\,e_A + \alpha\,e_B`$, with $`\alpha`$ rising from 0 to 1 over the $`W`$ steps before $`T`$. |
| Ramp in the planner objective | Embeddings stay pure. During the $`W`$ steps before $`T`$ the planner already optimises $`B`$ and tracks a target that rises gradually. |

The ramp replaces the planner score $`J_{e_B}`$ by

```math
J^{\mathrm{ramp}}_t = J_{e_B} - \lambda \sum_{i=0}^{H-1} \gamma^i \bigl(g_i - g^{\ast}(t)\bigr)^2, \qquad g^{\ast}(t) = \frac{t-(T-W)}{W},
```

where the progress variable $`g`$ is 0 in the steady state of $`A`$ and 1 in the steady state of $`B`$:

- **Speed ramp**: $`g`$ is the forward speed, read from the imagined latent state by a linear probe.
- **Predicted-reward ramp**: $`g`$ is the model's own predicted reward of task $`B`$. It needs no physical label.

An action-rate cost $`\lambda_a \sum_i \lVert a_i - a_{i-1} \rVert^2`$ can be added to the score.

## Repository Layout

```
.
├── src/
│   ├── agent.py         # frozen TD-MPC2 agent: embedding override, planner score with ramp and action-rate cost
│   ├── methods.py       # hard and early switch, embedding interpolation, speed ramp, predicted-reward ramp
│   ├── env.py           # never-reset walker episode with the true reward of every task
│   └── rollout.py       # one episode and its transition metrics
├── run.py               # compare methods on one transition
├── calibrate.py         # re-fit the calibration used by the ramp
├── calibration/         # fitted speed probe and steady-state levels
├── configs/             # environment dimensions of the mt30 checkpoint
├── requirements.txt
└── outputs/             # generated results (created at runtime)
```

## Setup

```bash
pip install -r requirements.txt
git clone https://github.com/nicklashansen/tdmpc2        # official code, used unmodified
huggingface-cli download nicklashansen/tdmpc2 multitask/mt30-317M.pt --local-dir checkpoints
```

A CUDA GPU is required.

## Usage

```bash
# accelerating transition
python run.py --from walk --to run --methods hard linear speed_ramp speed_ramp+cost reward_ramp --seeds 4

# decelerating transition (350 steps of run, then 200 of walk)
python run.py --from run --to walk --len 350 200 --methods hard speed_ramp speed_ramp+cost

# optional: re-fit calibration/walker.pt
python calibrate.py
```

Methods: `hard`, `early`, `linear`, `smoothstep`, `slerp`, `action_ema`, `speed_ramp`, `reward_ramp`.
A `+cost` suffix adds the action-rate cost.
