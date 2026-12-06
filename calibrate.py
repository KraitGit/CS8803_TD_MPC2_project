"""Fit what the ramp needs, on the frozen model (no weight is updated).

    python calibrate.py

Rolls out the baseline agent (single tasks and hard switches) and saves
    speed[task]            steady forward speed of each task
    probe[host] = (w, b)   linear probe  v_hat = w^T z + b  of the forward speed (ridge regression),
                           on latents encoded with the host task's embedding
    reward[host][task]     mean reward the model predicts for `host` in the steady state of `task`
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.agent import load_agent, math, task_embeddings, task_index
from src.env import TASKS
from src.methods import Switch
from src.rollout import run_episode

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--checkpoint", default=ROOT / "checkpoints/multitask/mt30-317M.pt")
p.add_argument("--out", default=ROOT / "calibration/walker.pt")
p.add_argument("--seeds", type=int, default=2, help="rollouts per schedule (seeds 3000, 3001, ...)")
p.add_argument("--ridge", type=float, default=1e-3)
args = p.parse_args()

STEADY = 200        # steps after which a single-task rollout counts as steady
STAND, WALK, RUN = TASKS
SCHEDULES = [(STAND, STAND), (WALK, WALK), (RUN, RUN), (WALK, RUN), (STAND, RUN), (RUN, WALK), (STAND, WALK)]

agent = load_agent(args.checkpoint)
model, dev = agent.model, agent.device
E = task_embeddings(agent, TASKS)

# ---- rollouts of the baseline agent: 200 steps of A, then 200 steps of B -----------------
episodes = []
for A, B in SCHEDULES:
    for seed in range(3000, 3000 + args.seeds):
        log = run_episode(agent, Switch("hard", A, B, 200, 0, E), 400, seed)
        episodes.append(dict(task=A if A == B else None, **{k: torch.from_numpy(log[k]).to(dev) for k in ("obs", "action", "speed")}))
        print(f"rollout {A} -> {B}, seed {seed}: final speed {log['speed'][-20:].mean():.2f} m/s", flush=True)

speed = {t: float(np.mean([e["speed"][STEADY:].mean().item() for e in episodes if e["task"] == t])) for t in TASKS}
print("steady speed:", {t: round(v, 3) for t, v in speed.items()})


@torch.no_grad()
def encode(host):
    """Latents and predicted rewards of every rollout under the host task's embedding."""
    model.embedding_override = E[host]
    task = torch.tensor([task_index(host)], device=dev)
    Z, R = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for e in episodes:
            z = model.encode(e["obs"], task)
            Z.append(z.float())
            R.append(math.two_hot_inv(model.reward(z, e["action"], task), agent.cfg).squeeze(-1))
    model.embedding_override = None
    return Z, R


probe, reward = {}, {}
for host in TASKS:
    Z, R = encode(host)
    # obs[t + 1] is the state reached with speed[t]
    X = torch.cat([z[1:] for z in Z]).double()
    y = torch.cat([e["speed"][:-1] for e in episodes]).double()
    mu, ym = X.mean(0), y.mean()
    gram = (X - mu).T @ (X - mu) + args.ridge * len(X) * torch.eye(X.shape[1], device=dev, dtype=torch.float64)
    w = torch.linalg.solve(gram, (X - mu).T @ (y - ym))
    b = ym - mu @ w
    r2 = 1 - ((X @ w + b - y) ** 2).sum() / ((y - ym) ** 2).sum()
    probe[host] = (w.float(), float(b))
    reward[host] = {t: float(torch.cat([r[STEADY:] for r, e in zip(R, episodes) if e["task"] == t]).mean()) for t in TASKS}
    print(f"host {host}: probe R^2 = {r2:.4f}, predicted reward = { {t: round(v, 3) for t, v in reward[host].items()} }")

Path(args.out).parent.mkdir(exist_ok=True)
torch.save(dict(speed=speed, probe=probe, reward=reward), args.out)
print("saved", args.out)
