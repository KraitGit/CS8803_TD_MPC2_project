"""Frozen multi-task TD-MPC2 agent with two inference-time hooks.

1. Task embedding: `agent.model.embedding_override = e` feeds the vector `e` to every
   component (encoder, dynamics, reward, value, policy prior) instead of a task's own row.
2. Planner score: `agent.ramp` adds the progress penalty of the ramp and
   `agent.action_cost` adds the action-rate cost.

With both hooks unset the agent is the official one. No weight is ever updated.
"""
import contextlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Callable, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "tdmpc2" / "tdmpc2"          # clone of github.com/nicklashansen/tdmpc2, unmodified
sys.path.insert(0, str(OFFICIAL))
os.environ.setdefault("MUJOCO_GL", "egl")

import hydra
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from common import TASK_SET, math
from common.parser import parse_cfg
from common.world_model import WorldModel
from tdmpc2 import TDMPC2


class Ramp(NamedTuple):
    """Progress penalty lam * (g - target)^2 added to the planner score."""
    progress: Callable      # (predicted reward, next latent) -> g
    target: float           # g*(t)
    weight: float           # lam


# ---- hook 1: continuous task embedding ------------------------------------------------
_lookup = WorldModel.task_emb


def _task_emb(self, x, task):
    e = getattr(self, "embedding_override", None)
    if e is None:
        return _lookup(self, x, task)
    return torch.cat([x, e.expand(*x.shape[:-1], -1)], dim=-1)


WorldModel.task_emb = _task_emb

# The planner runs under bf16 autocast; keep the reward / value bins in fp32.
_two_hot_inv = math.two_hot_inv
math.two_hot_inv = lambda x, cfg: _two_hot_inv(x.float(), cfg)


# ---- hook 2: planner score ------------------------------------------------------------
class SwitchAgent(TDMPC2):
    ramp = None             # Ramp or None
    action_cost = 0.0       # lam_a
    prev_action = None      # last executed action

    @torch.no_grad()
    def _estimate_value(self, z, actions, task):
        """Score of the candidate action sequences, called by the official MPPI planner."""
        if self.ramp is None:
            value = super()._estimate_value(z, actions, task)
        else:
            value = self._ramp_value(z, actions, task)
        if self.action_cost > 0 and self.prev_action is not None:
            rate = (actions[1:] - actions[:-1]).pow(2).sum(-1).sum(0)
            rate = rate + (actions[0] - self.prev_action).pow(2).sum(-1)
            value = value - self.action_cost * rate.unsqueeze(1)
        return value

    def _ramp_value(self, z, actions, task):
        """J_e(a) - lam * sum_i gamma^i (g_i - g*)^2.

        The error of the last imagined step is assumed to persist beyond the horizon,
        so it also enters the terminal value with weight lam / (1 - gamma).
        """
        progress, target, lam = self.ramp
        gamma = self.discount[task]
        G, discount = 0, 1
        for i in range(self.cfg.horizon):
            reward = math.two_hot_inv(self.model.reward(z, actions[i], task), self.cfg)
            z = self.model.next(z, actions[i], task)
            err = (progress(reward, z) - target) ** 2
            G = G + discount * (reward - lam * err)
            discount = discount * gamma
        action, _ = self.model.pi(z, task)
        q = self.model.Q(z, action, task, return_type="avg")
        return G + discount * (q - lam * err / (1 - gamma))


# ---- loading --------------------------------------------------------------------------
def load_agent(checkpoint, model_size=317):
    """Official mt30 config + checkpoint, evaluation mode."""
    hydra.utils.get_original_cwd = lambda: str(ROOT)
    cfg = OmegaConf.load(OFFICIAL / "config.yaml")
    cfg.pop("defaults", None)
    cfg.task, cfg.model_size, cfg.checkpoint = "mt30", model_size, str(checkpoint)
    cfg.compile, cfg.enable_wandb, cfg.save_video, cfg.exp_name = False, False, False, "switch"
    cfg = parse_cfg(cfg)
    for k, v in json.loads((ROOT / "configs" / "mt30.json").read_text()).items():
        setattr(cfg, k, v)
    cfg.obs_shape = {k: tuple(v) for k, v in cfg.obs_shape.items()}
    with contextlib.redirect_stdout(io.StringIO()):
        agent = SwitchAgent(cfg)
        agent.load(cfg.checkpoint)
    agent.model.eval()
    return agent


def task_index(name):
    return TASK_SET["mt30"].index(name)


def task_embeddings(agent, tasks):
    """{task: embedding}, exactly the rows the model's own lookup returns (max-norm 1)."""
    emb = agent.model._task_emb
    idx = torch.tensor([task_index(t) for t in tasks], device=emb.weight.device)
    rows = F.embedding(idx, emb.weight.detach().clone(), max_norm=emb.max_norm, norm_type=emb.norm_type)
    return dict(zip(tasks, rows))
