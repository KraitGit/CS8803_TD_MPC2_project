"""One never-reset walker episode.

Stand, walk and run share the same body, observation and action space, so switching
task only changes the reward. The environment returns the true reward of every task.
"""
import numpy as np
import torch
from dm_control import suite
from dm_control.suite import walker
from dm_control.suite.wrappers import action_scale

TASKS = ("walker-stand", "walker-walk", "walker-run")
_MOVE_SPEED = {"walker-stand": 0, "walker-walk": walker._WALK_SPEED, "walker-run": walker._RUN_SPEED}
ACTION_REPEAT = 2       # as in TD-MPC2: one agent step = 2 physics steps


class Walker:
    def __init__(self, seed):
        env = suite.load("walker", "stand", task_kwargs={"random": int(seed), "time_limit": float("inf")},
                         visualize_reward=False)
        self.env = action_scale.Wrapper(env, minimum=-1.0, maximum=1.0)
        self.physics = env.physics
        self.rewards = {t: walker.PlanarWalker(move_speed=v) for t, v in _MOVE_SPEED.items()}

    @staticmethod
    def _obs(time_step):
        return torch.from_numpy(np.concatenate([v.flatten() for v in time_step.observation.values()], dtype=np.float32))

    def reset(self):
        return self._obs(self.env.reset())

    def step(self, action):
        """Returns the next observation and {task: reward}, summed over the action repeat."""
        action = np.asarray(action, dtype=np.float64)
        reward = dict.fromkeys(TASKS, 0.0)
        for _ in range(ACTION_REPEAT):
            time_step = self.env.step(action)
            for t, task in self.rewards.items():
                reward[t] += float(task.get_reward(self.physics))
        return self._obs(time_step), reward

    @property
    def speed(self):
        return float(self.physics.horizontal_velocity())

    @property
    def height(self):
        return float(self.physics.torso_height())
