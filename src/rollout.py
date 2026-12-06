"""Run one switching episode and measure the transition."""
import random

import numpy as np
import torch

from .agent import task_index
from .env import ACTION_REPEAT, TASKS, Walker


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_episode(agent, switch, steps, seed, action_cost=0.0):
    """Returns per-step arrays: obs (before acting), action, speed, height, reward (true, per task)."""
    seed_everything(seed)
    env = Walker(seed)
    obs = env.reset()
    log = dict(obs=[], action=[], speed=[], height=[], reward=[])
    agent.action_cost, agent.prev_action = action_cost, None
    previous = None
    try:
        for t in range(steps):
            step = switch.plan(t)
            agent.model.embedding_override, agent.ramp = step.embedding, step.ramp
            with torch.autocast("cuda", dtype=torch.bfloat16):
                action = agent.act(obs, t0=(t == 0), eval_mode=True, task=task_index(step.task)).float()
            action = previous = switch.execute(t, action, previous)
            agent.prev_action = action.to(agent.device)
            log["obs"].append(obs.numpy())
            obs, reward = env.step(action.numpy())
            log["action"].append(action.numpy())
            log["speed"].append(env.speed)
            log["height"].append(env.height)
            log["reward"].append([reward[k] / ACTION_REPEAT for k in TASKS])   # reward as a rate in [0, 1]
    finally:
        agent.model.embedding_override, agent.ramp = None, None
        agent.action_cost, agent.prev_action = 0.0, None
    return {k: np.asarray(v, dtype=np.float32) for k, v in log.items()}


def _smooth(x, k=10):
    """Centred moving average with a shrinking window at the ends."""
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    lo = np.maximum(np.arange(len(x)) - k // 2, 0)
    hi = np.minimum(np.arange(len(x)) + (k - 1) // 2 + 1, len(x))
    return (c[hi] - c[lo]) / (hi - lo)


def transition_metrics(log, A, B, T, v_A, v_B, window=100):
    """Metrics of the report around the switch at step T (v_A, v_B: steady speeds of the two tasks)."""
    n = len(log["speed"])
    scheduled = np.where(np.arange(n) < T, TASKS.index(A), TASKS.index(B))
    reward = log["reward"][np.arange(n), scheduled]
    speed, speed_s = log["speed"], _smooth(log["speed"])
    change = ((log["action"][1:] - log["action"][:-1]) ** 2).sum(-1)
    near_B = [abs(speed[t:t + 10].mean() - v_B) <= 0.2 * abs(v_B - v_A) for t in range(T, n - 9)]
    low = (log["height"][50:] < 0.6).astype(int)
    return dict(
        window_reward=float(reward[max(T - window, 0):T + window].mean()),      # scheduled-task reward around T
        latency=int(near_B.index(True)) if True in near_B else n - T,          # steps after T until the speed is near v_B
        peak_accel=float(np.abs(np.diff(speed_s[max(T - window, 0):T + 150])).max()),   # m/s per step
        action_change=float(change[max(T - window, 1) - 1:T + window - 1].mean()),      # mean ||a_t - a_{t-1}||^2
        fall=int((np.convolve(low, np.ones(10, int), mode="valid") >= 10).any()),       # torso down for 10 steps
    )
