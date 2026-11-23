"""
vec_env.py
──────────
Vectorised wrapper over A1FlatEnv.

Spawns N independent environment instances across Python processes
(one process per env) using the standard multiprocessing API.
Each worker runs its own MuJoCo instance, so no GPU / CUDA required.

The interface mirrors the Isaac Gym batched env:
    obs     : (N, obs_dim)   np.float32
    rewards : (N,)
    dones   : (N,)   bool
    infos   : list[dict]

Usage:
    env = VecA1FlatEnv(num_envs=64, cfg=A1EnvConfig())
    obs = env.reset()
    obs, rews, dones, infos = env.step(actions)  # actions: (N, 12)
"""

import multiprocessing as mp
import copy
from multiprocessing import Pipe
from typing import List, Optional, Tuple
import numpy as np

from .config import A1EnvConfig
from .env import A1FlatEnv


# ---------------------------------------------------------------------------
# Worker process target
# ---------------------------------------------------------------------------

def _worker(conn, cfg: A1EnvConfig):
    """
    Worker process: owns a single A1FlatEnv and responds to commands
    sent by the parent via a multiprocessing.Pipe.

    Protocol (command, data):
        ("reset",  None)        → send obs
        ("step",   action)      → send (obs, rew, done, info)
        ("close",  None)        → break and exit
    """
    cfg = copy.deepcopy(cfg)
    env = A1FlatEnv(cfg=cfg)

    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            obs = env.reset()
            conn.send(obs)
        elif cmd == "step":
            obs, rew, done, info = env.step(data)
            if done:
                info["terminal_observation"] = obs.copy()
                obs = env.reset()  # auto-reset
            conn.send((obs, rew, done, info))
        elif cmd == "set_command_range":
            env.set_command_range(data[0], data[1])
            conn.send(True)
        elif cmd == "set_route_level":
            env.set_route_level(data)
            conn.send(True)
        elif cmd == "set_runtime":
            env.set_runtime(**data)
            conn.send(True)
        elif cmd == "close":
            env.close()
            break
        else:
            raise ValueError(f"Unknown command: {cmd}")


def _shard_worker(conn, cfg: A1EnvConfig, num_envs: int, seed: Optional[int]):
    """
    Worker process that owns a block of environments and steps them in turn.

    One message carries the actions of the whole block, and one reply carries its results,
    so the pipe cost is per worker, not per environment. The global NumPy stream of the
    worker is seeded from (seed, worker index) by the parent, so runs are reproducible.

    Protocol (command, data):
        ("reset",  None)              -> send stacked obs (n, obs_dim)
        ("step",   actions (n, a))    -> send (obs, rew, done, infos)
        ("set_command_range", (lo, hi)), ("set_route_level", level) -> send True
        ("close",  None)              -> exit
    """
    if seed is not None:
        np.random.seed(seed)
    envs = [A1FlatEnv(cfg=copy.deepcopy(cfg)) for _ in range(num_envs)]
    while True:
        cmd, data = conn.recv()
        if cmd == "step":
            obs_l, rew_l, done_l, info_l = [], [], [], []
            for env, a in zip(envs, data):
                obs, rew, done, info = _step_env(env, a)
                obs_l.append(obs); rew_l.append(rew); done_l.append(done); info_l.append(info)
            conn.send((np.stack(obs_l, axis=0), np.array(rew_l, dtype=np.float32),
                       np.array(done_l, dtype=bool), info_l, _critic_extras(envs)))
        elif cmd == "reset":
            conn.send((np.stack([env.reset() for env in envs], axis=0), _critic_extras(envs)))
        elif cmd == "set_runtime":
            for env in envs:
                env.set_runtime(**data)
            conn.send(True)
        elif cmd == "set_command_range":
            for env in envs:
                env.set_command_range(data[0], data[1])
            conn.send(True)
        elif cmd == "set_route_level":
            for env in envs:
                env.set_route_level(data)
            conn.send(True)
        elif cmd == "close":
            for env in envs:
                env.close()
            break
        else:
            raise ValueError(f"Unknown command: {cmd}")


def _step_env(env, action):
    """Step one environment with auto-reset. On termination the terminal observation (and the
    terminal privileged critic inputs, when enabled) go into info before the reset."""
    obs, rew, done, info = env.step(action)
    if done:
        info["terminal_observation"] = obs.copy()
        if env.critic_extra_dim:
            info["terminal_critic_extra"] = env.critic_extra()
        obs = env.reset()
    return obs, rew, done, info


def _critic_extras(envs):
    """(n, k) privileged critic inputs of the current states, or None when disabled."""
    if not envs[0].critic_extra_dim:
        return None
    return np.stack([env.critic_extra() for env in envs], axis=0)


# ---------------------------------------------------------------------------
# VecA1FlatEnv
# ---------------------------------------------------------------------------

class VecA1FlatEnv:
    """
    Vectorised A1 flat-ground environment.

    Runs in-process by default for maximum throughput (>3,500 steps/s)
    without IPC / serialization overhead. Multiprocessing mode can be
    enabled via in_process=False.
    """

    def __init__(
        self,
        num_envs: int = 16,
        cfg: Optional[A1EnvConfig] = None,
        in_process: bool = True,
        num_workers: int = 1,
        seed: Optional[int] = None,
    ):
        import copy
        self.num_envs   = num_envs
        self.cfg        = cfg or A1EnvConfig()
        self.num_workers = max(1, min(int(num_workers), num_envs))
        # num_workers > 1: blocks of environments in worker processes ("sharded" mode).
        self.sharded    = self.num_workers > 1
        self.in_process = in_process and not self.sharded
        self.last_critic_extra = None    # (N, critic_extra_dim) after each reset/step, or None
        if self.sharded:
            self._start_shards(seed)
            return

        if self.in_process:
            self.envs = [A1FlatEnv(cfg=copy.deepcopy(self.cfg)) for _ in range(num_envs)]
            self.obs_dim    = self.envs[0].observation_space_dim
            self.action_dim = self.envs[0].action_space_dim
            self.critic_extra_dim = self.envs[0].critic_extra_dim
            self._parent_conns = None
            self._processes    = None
        else:
            probe = A1FlatEnv(cfg=self.cfg)
            self.obs_dim    = probe.observation_space_dim
            self.action_dim = probe.action_space_dim
            self.critic_extra_dim = probe.critic_extra_dim
            probe.close()
            if self.critic_extra_dim:
                raise NotImplementedError("the privileged critic needs in-process or --num_workers mode")
            del probe

            ctx = mp.get_context("spawn")
            self._parent_conns, self._worker_conns = zip(
                *[Pipe() for _ in range(num_envs)]
            )
            self._processes = [
                ctx.Process(target=_worker, args=(wc, self.cfg), daemon=True)
                for wc in self._worker_conns
            ]
            for p in self._processes:
                p.start()

    # ------------------------------------------------------------------
    # Sharded mode (num_workers > 1)

    def _start_shards(self, seed: Optional[int]):
        import os
        probe = A1FlatEnv(cfg=self.cfg)
        self.obs_dim    = probe.observation_space_dim
        self.action_dim = probe.action_space_dim
        self.critic_extra_dim = probe.critic_extra_dim
        probe.close()
        del probe
        base, extra = divmod(self.num_envs, self.num_workers)
        sizes = [base + (1 if k < extra else 0) for k in range(self.num_workers)]
        self._bounds = np.cumsum([0] + sizes)
        # Single-threaded numerical libraries in each worker; the cores are shared by the workers.
        thread_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        saved = {v: os.environ.get(v) for v in thread_vars}
        for v in thread_vars:
            os.environ[v] = "1"
        # A spawned child re-imports the parent's main script (train.py imports PyTorch, about
        # 300 MB per process). The worker target lives in this module, so the main script is not
        # needed; it is hidden from the start-up data while the workers start.
        import sys
        import types
        main_mod = sys.modules["__main__"]
        sys.modules["__main__"] = types.ModuleType("__main__")
        try:
            ctx = mp.get_context("spawn")
            self._parent_conns, self._processes = [], []
            for k, n in enumerate(sizes):
                pc, wc = Pipe()
                wseed = None if seed is None else (int(seed) * 1000 + k) % (2**32)
                proc = ctx.Process(target=_shard_worker, args=(wc, self.cfg, n, wseed), daemon=True)
                proc.start()
                self._parent_conns.append(pc)
                self._processes.append(proc)
        finally:
            sys.modules["__main__"] = main_mod
            for v, val in saved.items():
                if val is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = val

    def _broadcast(self, cmd, data=None):
        for pc in self._parent_conns:
            pc.send((cmd, data))
        return [pc.recv() for pc in self._parent_conns]

    def _shard_step(self, actions):
        actions = np.asarray(actions)
        for k, pc in enumerate(self._parent_conns):
            pc.send(("step", actions[self._bounds[k]:self._bounds[k + 1]]))
        parts = [pc.recv() for pc in self._parent_conns]
        infos = []
        for p in parts:
            infos.extend(p[3])
        self.last_critic_extra = (np.concatenate([p[4] for p in parts], axis=0)
                                  if self.critic_extra_dim else None)
        return (np.concatenate([p[0] for p in parts], axis=0),
                np.concatenate([p[1] for p in parts]),
                np.concatenate([p[2] for p in parts]),
                infos)

    # ------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """Reset all environments and return stacked observations (N, obs_dim)."""
        if self.sharded:
            parts = self._broadcast("reset")
            self.last_critic_extra = (np.concatenate([p[1] for p in parts], axis=0)
                                      if self.critic_extra_dim else None)
            return np.concatenate([p[0] for p in parts], axis=0)
        if self.in_process:
            obs = np.stack([env.reset() for env in self.envs], axis=0)
            self.last_critic_extra = _critic_extras(self.envs)
            return obs
        else:
            for pc in self._parent_conns:
                pc.send(("reset", None))
            obs_list = [pc.recv() for pc in self._parent_conns]
            return np.stack(obs_list, axis=0)

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list]:
        """
        Step all environments.

        Parameters
        ----------
        actions : (N, action_dim) array

        Returns
        -------
        obs, rewards, dones, infos
        """
        if self.sharded:
            return self._shard_step(actions)
        if self.in_process:
            obs_list, rew_list, done_list, info_list = [], [], [], []
            for i, env in enumerate(self.envs):
                obs, rew, done, info = _step_env(env, actions[i])
                obs_list.append(obs)
                rew_list.append(rew)
                done_list.append(done)
                info_list.append(info)
            self.last_critic_extra = _critic_extras(self.envs)
            return (
                np.stack(obs_list, axis=0),
                np.array(rew_list, dtype=np.float32),
                np.array(done_list, dtype=bool),
                info_list,
            )
        else:
            for i, pc in enumerate(self._parent_conns):
                pc.send(("step", actions[i]))
            results = [pc.recv() for pc in self._parent_conns]
            obs_list, rew_list, done_list, info_list = zip(*results)
            return (
                np.stack(obs_list, axis=0),
                np.array(rew_list, dtype=np.float32),
                np.array(done_list, dtype=bool),
                list(info_list),
            )

    def set_command_range(self, lo: float, hi: float):
        """Update velocity command range for all parallel environments."""
        if self.sharded:
            self._broadcast("set_command_range", (lo, hi))
            return
        if self.in_process:
            for env in self.envs:
                env.set_command_range(lo, hi)
        else:
            for pc in self._parent_conns:
                pc.send(("set_command_range", (lo, hi)))
            for pc in self._parent_conns:
                pc.recv()

    def set_runtime(self, **values):
        """Push trainer-side values (schedules, caps) to every environment."""
        if self.sharded:
            self._broadcast("set_runtime", values)
        elif self.in_process:
            for env in self.envs:
                env.set_runtime(**values)
        else:
            for pc in self._parent_conns:
                pc.send(("set_runtime", values))
            for pc in self._parent_conns:
                pc.recv()

    def reward_term_names(self) -> List[str]:
        """Fixed reward-term list (ordinary terms + event terms) for constant CSV columns."""
        return A1FlatEnv._reward_names(None) + ["termination", "waypoint_bonus", "course_bonus", "cross_bonus", "stall",
                                                 "feet_edge", "zone_energy", "gap_land_bonus", "gap_height", "gap_foot", "hind_contact"]

    def set_route_level(self, level: float):
        """Update the route-curriculum level; each environment applies it at its next reset."""
        if self.sharded:
            self._broadcast("set_route_level", level)
            return
        if self.in_process:
            for env in self.envs:
                env.set_route_level(level)
        else:
            for pc in self._parent_conns:
                pc.send(("set_route_level", level))
            for pc in self._parent_conns:
                pc.recv()

    def close(self):
        if self.sharded:
            for pc in self._parent_conns:
                pc.send(("close", None))
            for p in self._processes:
                p.join(timeout=5)
            return
        if self.in_process:
            for env in self.envs:
                env.close()
        else:
            for pc in self._parent_conns:
                pc.send(("close", None))
            for p in self._processes:
                p.join(timeout=5)
