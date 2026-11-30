"""VecEnv multiprocessus pour les bars reelles Meteora (7 tetes).

Chaque worker charge un `RealBarsDataset` indexe et fait tourner `count`
environnements `LPEnv` v2. Le parent envoie des indices d'episodes au reset,
puis des actions 7 tetes a chaque pas. Les workers renvoient la fenetre
complete (64 x 49) pour que le modele BC/PPO v2 voie exactement les memes
observations qu'en mono-process.

Usage :
    vec = RealBarsVecEnv(bars_file, index_file, n_envs=128, n_workers=14,
                         env_kwargs={"reward_mode": "capital_pct", ...})
    windows = vec.reset(indices)          # [n_envs, 64, 49]
    windows, rewards, infos = vec.step(actions)  # actions [n_envs, 7]
    vec.close()
"""

from __future__ import annotations

import multiprocessing as mp
import pathlib
import pickle
import signal

import numpy as np

from meteora_lp.real_bars import RealBarsDataset, make_env, stable_seed

WINDOW = 64
N_FEATURES = 95


class EpisodeTimeout(Exception):
    pass


def _alarm_handler(signum, frame) -> None:  # noqa: ARG001
    raise EpisodeTimeout("worker timeout")


def _worker(
    conn,
    bars_file: str,
    index_file: str,
    count: int,
    env_kwargs: dict,
    step_timeout: float,
    reset_timeout: float,
    n_features: int,
) -> None:
    signal.signal(signal.SIGALRM, _alarm_handler)
    dataset = RealBarsDataset(bars_file, index_file)
    env_kwargs = dict(env_kwargs)
    fee_corrected = bool(env_kwargs.pop("fee_corrected", False))
    envs: list = [None] * count
    timed_out = [False] * count
    last_windows = np.zeros((count, WINDOW, n_features), dtype=np.float32)
    try:
        while True:
            command, payload = conn.recv()
            if command == "reset":
                windows = np.zeros((count, WINDOW, n_features), dtype=np.float32)
                for i, index in enumerate(payload):
                    timed_out[i] = False
                    signal.alarm(max(1, int(reset_timeout)))
                    try:
                        episode = dataset.episodes[int(index)]
                        bars, meta = dataset.read_episode(int(index))
                        seed = stable_seed(
                            episode["pool"], episode["epoch"], episode["half"], "vec"
                        )
                        if fee_corrected:
                            volume = float(sum(float(b["volume_sol"]) for b in bars))
                            fees = float(sum(float(b["fees_sol"]) for b in bars))
                            rate = fees / volume if volume > 0 else 0.0
                            env = make_env(
                                bars,
                                meta,
                                seed=seed,
                                fee_rate_observed=rate,
                                fee_rate_lp=rate,
                                protocol_share=0,
                                tvl_floor_sol=1000.0,
                                **env_kwargs,
                            )
                        else:
                            env = make_env(bars, meta, seed=seed, **env_kwargs)
                        envs[i] = env
                        windows[i] = env.window()
                    except EpisodeTimeout:
                        timed_out[i] = True
                        envs[i] = None
                    finally:
                        signal.alarm(0)
                last_windows[:] = windows
                conn.send(windows)
            elif command == "step":
                windows = np.zeros((count, WINDOW, n_features), dtype=np.float32)
                rewards = np.zeros(count, dtype=np.float64)
                infos = []
                for i, env in enumerate(envs):
                    if env is None or timed_out[i]:
                        windows[i] = last_windows[i]
                        infos.append({"timeout": True})
                        continue
                    signal.alarm(max(1, int(step_timeout)))
                    try:
                        window, reward, done, info = env.step_v2(payload[i])
                        windows[i] = window
                        rewards[i] = reward
                        last_windows[i] = window
                        infos.append(info)
                    except EpisodeTimeout:
                        timed_out[i] = True
                        windows[i] = last_windows[i]
                        infos.append({"timeout": True})
                    finally:
                        signal.alarm(0)
                conn.send((windows, rewards, infos))
            else:
                return
    finally:
        dataset.close()
        conn.close()


class RealBarsVecEnv:
    def __init__(
        self,
        bars_file: str | pathlib.Path,
        index_file: str | pathlib.Path,
        n_envs: int = 128,
        n_workers: int = 14,
        env_kwargs: dict | None = None,
        step_timeout: float = 2.0,
        reset_timeout: float = 5.0,
        n_features: int = N_FEATURES,
    ) -> None:
        self.bars_file = str(bars_file)
        self.index_file = str(index_file)
        self.n_envs = int(n_envs)
        self.n_workers = max(1, int(n_workers))
        self.n_features = int(n_features)
        self.window = WINDOW
        self.env_kwargs = dict(env_kwargs or {})
        self.step_timeout = float(step_timeout)
        self.reset_timeout = float(reset_timeout)
        payload = pickle.loads(pathlib.Path(index_file).read_bytes())
        self.episodes = payload["episodes"] if isinstance(payload, dict) else list(payload)
        chunks = [len(c) for c in np.array_split(np.arange(self.n_envs), self.n_workers) if len(c)]
        context = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        for count in chunks:
            parent, child = context.Pipe()
            process = context.Process(
                target=_worker,
                args=(
                    child,
                    self.bars_file,
                    self.index_file,
                    count,
                    self.env_kwargs,
                    self.step_timeout,
                    self.reset_timeout,
                    self.n_features,
                ),
                daemon=True,
            )
            process.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(process)
        self._sizes = chunks

    def reset(self, indices: list[int] | np.ndarray) -> np.ndarray:
        indices = [int(index) for index in indices]
        if len(indices) != self.n_envs:
            raise ValueError(f"{self.n_envs} indices attendus, recu {len(indices)}")
        offset = 0
        for conn, size in zip(self._conns, self._sizes):
            conn.send(("reset", indices[offset:offset + size]))
            offset += size
        return np.concatenate([conn.recv() for conn in self._conns], axis=0)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        if len(actions) != self.n_envs:
            raise ValueError(f"{self.n_envs} actions attendues, recu {len(actions)}")
        offset = 0
        for conn, size in zip(self._conns, self._sizes):
            conn.send(("step", actions[offset:offset + size]))
            offset += size
        results = [conn.recv() for conn in self._conns]
        windows = np.concatenate([result[0] for result in results], axis=0)
        rewards = np.concatenate([result[1] for result in results], axis=0)
        infos = [info for result in results for info in result[2]]
        return windows, rewards, infos

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for process in self._procs:
            process.join(timeout=5)
