"""Task-switching methods: what the planner is told at every step of a switch A -> B at step T.

    hard         embedding e_A before T, e_B from T on                      (baseline)
    early        hard switch W steps early                                  (control)
    action_ema   hard switch, executed actions smoothed for W steps after T (control)
    linear       e(t) = (1 - a) e_A + a e_B,  a rising 0 -> 1 on [T - W, T)
    smoothstep   same with a -> 3a^2 - 2a^3
    slerp        spherical interpolation, keeps the norm of e
    speed_ramp   ramp in the planner objective, progress = forward speed read from the latent
    reward_ramp  ramp in the planner objective, progress = the model's own predicted reward

Ramp: both embeddings stay pure. The faster of the two tasks hosts the ramp, and the
planner maximises  J_host - lam * sum_i gamma^i (g_i - g*(t))^2,  where the progress
variable g is 0 in the steady state of the slower task and 1 in that of the faster one.
    B faster: window [T - W, T), target g* rises 0 -> 1 (the agent arrives at T already at speed)
    B slower: window [T, T + W), target g* falls 1 -> 0
"""
from typing import NamedTuple, Optional

import torch

from .agent import Ramp

INTERPOLATION = ("linear", "smoothstep", "slerp")
RAMP = ("speed_ramp", "reward_ramp")
METHODS = ("hard", "early", "action_ema") + INTERPOLATION + RAMP


class Step(NamedTuple):
    task: str                   # task the planner is run for
    embedding: torch.Tensor     # task embedding fed to the model
    ramp: Optional[Ramp]


def slerp(a, b, t):
    na, nb = a.norm(), b.norm()
    omega = torch.arccos(torch.clamp((a / na) @ (b / nb), -1.0, 1.0))
    u = (torch.sin((1 - t) * omega) * a / na + torch.sin(t * omega) * b / nb) / torch.sin(omega)
    return u * ((1 - t) * na + t * nb)


def speed_progress(calib, host, anchor):
    """g = (v_hat(z') - v_anchor) / (v_host - v_anchor), v_hat = linear probe on the next imagined latent."""
    w, b = calib["probe"][host]
    v0, v1 = calib["speed"][anchor], calib["speed"][host]
    w, b = w / (v1 - v0), (b - v0) / (v1 - v0)
    return lambda reward, z: (z.float() @ w + b).unsqueeze(1)


def reward_progress(calib, host, anchor):
    """g = (R - r_anchor) / (r_host - r_anchor), R = predicted reward of the host task."""
    r0, r1 = calib["reward"][host][anchor], calib["reward"][host][host]
    return lambda reward, z: (reward - r0) / (r1 - r0)


class Switch:
    """Switch A -> B at step T with transition window W. `plan(t)` returns the Step for step t."""

    def __init__(self, method, A, B, T, W, embeddings, calib=None, lam=7.0, lam_speed=0.3, beta=0.8):
        assert method in METHODS, method
        self.method, self.A, self.B, self.T, self.W, self.E = method, A, B, T, W, embeddings
        self.beta = beta
        if method in RAMP:
            v = calib["speed"]
            self.accelerate = v[B] >= v[A]
            self.host, anchor = (B, A) if self.accelerate else (A, B)
            if method == "speed_ramp":      # weight given per (m/s)^2
                self.progress = speed_progress(calib, self.host, anchor)
                self.weight = lam_speed * (v[self.host] - v[anchor]) ** 2
            else:
                self.progress = reward_progress(calib, self.host, anchor)
                self.weight = lam

    def scheduled(self, t):
        return self.A if t < self.T else self.B

    def plan(self, t):
        A, B, T, W, E = self.A, self.B, self.T, self.W, self.E
        task = self.scheduled(t)
        if self.method == "early":
            task = A if t < T - W else B
        elif self.method in INTERPOLATION and T - W <= t < T:
            a = (t - (T - W)) / W
            if self.method == "slerp":
                return Step(task, slerp(E[A], E[B], a), None)
            if self.method == "smoothstep":
                a = 3 * a ** 2 - 2 * a ** 3
            return Step(task, (1 - a) * E[A] + a * E[B], None)
        elif self.method in RAMP:
            k = t - (T - W) if self.accelerate else t - T
            if 0 <= k < W:
                target = k / W if self.accelerate else 1 - k / W
                return Step(self.host, E[self.host], Ramp(self.progress, target, self.weight))
        return Step(task, E[task], None)

    def execute(self, t, action, previous):
        """Action sent to the environment; only action_ema changes the planned one."""
        if self.method == "action_ema" and previous is not None and self.T <= t < self.T + self.W:
            return self.beta * previous + (1 - self.beta) * action
        return action
