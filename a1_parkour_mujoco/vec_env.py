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
from multiprocessing import Pipe
from typing import List, Optional, Tuple
import numpy as np

from .config import A1EnvConfig
from .env import A1FlatEnv


# ---------------------------------------------------------------------------
# Worker process target
# ---------------------------------------------------------------------------

def _worker(conn, cfg_dict: dict):
    """
    Worker process: owns a single A1FlatEnv and responds to commands
    sent by the parent via a multiprocessing.Pipe.

    Protocol (command, data):
        ("reset",  None)        → send obs
        ("step",   action)      → send (obs, rew, done, info)
        ("close",  None)        → break and exit
    """
    # Rebuild cfg from dict (dataclasses aren't always pickle-safe in
    # nested form, so we pass plain dicts and reconstruct).
    cfg = A1EnvConfig(**{}) if not cfg_dict else _dict_to_cfg(cfg_dict)
    env = A1FlatEnv(cfg=cfg)

    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            obs = env.reset()
            conn.send(obs)
        elif cmd == "step":
            obs, rew, done, info = env.step(data)
            if done:
                obs = env.reset()  # auto-reset
            conn.send((obs, rew, done, info))
        elif cmd == "set_command_range":
            env.set_command_range(data[0], data[1])
            conn.send(True)
        elif cmd == "close":
            env.close()
            break
        else:
            raise ValueError(f"Unknown command: {cmd}")


def _cfg_to_dict(cfg: A1EnvConfig) -> dict:
    """Minimal serialisation: return the model_path and leave rest default."""
    return {"model_path": cfg.model_path}


def _dict_to_cfg(d: dict) -> A1EnvConfig:
    cfg = A1EnvConfig()
    if "model_path" in d:
        cfg.model_path = d["model_path"]
    return cfg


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
    ):
        import copy
        self.num_envs   = num_envs
        self.cfg        = cfg or A1EnvConfig()
        self.in_process = in_process

        if self.in_process:
            self.envs = [A1FlatEnv(cfg=copy.deepcopy(self.cfg)) for _ in range(num_envs)]
            self.obs_dim    = self.envs[0].observation_space_dim
            self.action_dim = self.envs[0].action_space_dim
            self._parent_conns = None
            self._processes    = None
        else:
            cfg_dict = _cfg_to_dict(self.cfg)
            probe = A1FlatEnv(cfg=self.cfg)
            self.obs_dim    = probe.observation_space_dim
            self.action_dim = probe.action_space_dim
            probe.close()
            del probe

            ctx = mp.get_context("spawn")
            self._parent_conns, self._worker_conns = zip(
                *[Pipe() for _ in range(num_envs)]
            )
            self._processes = [
                ctx.Process(target=_worker, args=(wc, cfg_dict), daemon=True)
                for wc in self._worker_conns
            ]
            for p in self._processes:
                p.start()

    # ------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """Reset all environments and return stacked observations (N, obs_dim)."""
        if self.in_process:
            return np.stack([env.reset() for env in self.envs], axis=0)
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
        if self.in_process:
            obs_list, rew_list, done_list, info_list = [], [], [], []
            for i, env in enumerate(self.envs):
                obs, rew, done, info = env.step(actions[i])
                if done:
                    obs = env.reset()
                obs_list.append(obs)
                rew_list.append(rew)
                done_list.append(done)
                info_list.append(info)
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
        if self.in_process:
            for env in self.envs:
                env.set_command_range(lo, hi)
        else:
            for pc in self._parent_conns:
                pc.send(("set_command_range", (lo, hi)))
            for pc in self._parent_conns:
                pc.recv()

    def close(self):
        if self.in_process:
            for env in self.envs:
                env.close()
        else:
            for pc in self._parent_conns:
                pc.send(("close", None))
            for p in self._processes:
                p.join(timeout=5)
