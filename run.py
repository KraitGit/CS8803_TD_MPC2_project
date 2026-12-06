"""Compare task-switching methods on one walker transition.

    python run.py --from walk --to run --methods hard linear speed_ramp speed_ramp+cost reward_ramp --seeds 4

A "+cost" suffix adds the action-rate cost to the planner for the whole episode.
Writes per-episode metrics to outputs/<from>_<to>.csv and prints their means.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from src.agent import load_agent, task_embeddings
from src.env import TASKS
from src.methods import METHODS, Switch
from src.rollout import run_episode, transition_metrics

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--from", dest="A", default="walk", choices=["stand", "walk", "run"])
p.add_argument("--to", dest="B", default="run", choices=["stand", "walk", "run"])
p.add_argument("--methods", nargs="+", default=["hard", "linear", "speed_ramp", "speed_ramp+cost", "reward_ramp"],
               help="any of: " + ", ".join(METHODS) + " (optionally with +cost)")
p.add_argument("--seeds", type=int, default=4, help="number of seeds (2000, 2001, ...)")
p.add_argument("--len", type=int, nargs=2, default=[200, 200], metavar=("A", "B"), help="steps of each task")
p.add_argument("--W", type=int, default=100, help="transition window (steps)")
p.add_argument("--lam", type=float, default=7.0, help="ramp weight, predicted-reward variant")
p.add_argument("--lam-speed", type=float, default=0.3, help="ramp weight, speed variant, per (m/s)^2")
p.add_argument("--action-cost", type=float, default=0.05, help="lam_a of the +cost methods")
p.add_argument("--checkpoint", default=ROOT / "checkpoints/multitask/mt30-317M.pt")
p.add_argument("--calibration", default=ROOT / "calibration/walker.pt")
args = p.parse_args()

A, B, T = f"walker-{args.A}", f"walker-{args.B}", args.len[0]
agent = load_agent(args.checkpoint)
E = task_embeddings(agent, TASKS)
calib = torch.load(args.calibration, map_location=agent.device)
v_A, v_B = calib["speed"][A], calib["speed"][B]

rows = []
for seed in range(2000, 2000 + args.seeds):
    for name in args.methods:
        method, _, cost = name.partition("+")
        switch = Switch(method, A, B, T, args.W, E, calib, args.lam, args.lam_speed)
        log = run_episode(agent, switch, sum(args.len), seed, args.action_cost if cost else 0.0)
        rows.append(dict(method=name, seed=seed, **transition_metrics(log, A, B, T, v_A, v_B)))
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[-1].items()), flush=True)

out = ROOT / "outputs" / f"{args.A}_{args.B}.csv"
out.parent.mkdir(exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"\n{args.A} -> {args.B}, W = {args.W}, {args.seeds} seeds")
print(f"{'method':<18}{'window reward':>14}{'latency':>9}{'peak accel':>12}{'action change':>15}{'falls':>7}")
for name in args.methods:
    m = [r for r in rows if r["method"] == name]
    mean = lambda k: np.mean([r[k] for r in m])
    print(f"{name:<18}{mean('window_reward'):>14.3f}{mean('latency'):>9.0f}{mean('peak_accel'):>12.3f}"
          f"{mean('action_change'):>15.2f}{sum(r['fall'] for r in m):>5d}/{len(m)}")
print("saved", out)
