"""Environnements LP vectorises : chaque worker (processus) execute un sous-ensemble d'episodes.

Seule la derniere ligne de features (la decision courante) est transmise entre processus.
Le moteur est en Python pur : le parallelisme par processus multiplie le debit de collecte.

Les options de chargement ``cache_entries``, ``cache_bytes``, ``index_dir`` et
``verify_files`` sont transmises a :class:`meteora_lp.hard_env.HardTokenDataset`.
Elles sont optionnelles : ``ppo.py`` peut continuer a appeler ``VecEnv`` sans les
fournir, les variables d'environnement ``METEORA_LP_CACHE_*`` prenant le relais.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np

from meteora_lp.env import EnvConfig, LPEnv, action_head_sizes, feature_dim


def _make_dataset(
    dataset_path: str | None,
    *,
    train: bool,
    max_fee_rate: float | None,
    min_tvl_usd: float | None,
    min_volume_24h: float | None,
    cache_entries: int | None,
    cache_bytes: int | None,
    index_dir: str | None,
    verify_files: bool | None,
):
    from meteora_lp.hard_env import HardTokenDataset
    from meteora_lp.loader import AUTO_INDEX_DIR

    return HardTokenDataset(
        dataset_path,
        train=train,
        max_fee_rate=max_fee_rate,
        min_tvl_usd=min_tvl_usd,
        min_volume_24h=min_volume_24h,
        cache_entries=cache_entries,
        cache_bytes=cache_bytes,
        index_dir=AUTO_INDEX_DIR if index_dir is None else index_dir,
        verify_files=verify_files,
    )


def _worker(
    conn,
    env_cfg: EnvConfig,
    count: int,
    env_kind: str = "base",
    dataset_path: str | None = None,
    max_fee_rate: float | None = None,
    min_tvl_usd: float | None = None,
    min_volume_24h: float | None = None,
    cache_entries: int | None = None,
    cache_bytes: int | None = None,
    index_dir: str | None = None,
    verify_files: bool | None = None,
) -> None:
    if env_kind == "hard":
        from meteora_lp.hard_env import HardTokenEnv

        dataset = _make_dataset(
            dataset_path,
            train=True,
            max_fee_rate=max_fee_rate,
            min_tvl_usd=min_tvl_usd,
            min_volume_24h=min_volume_24h,
            cache_entries=cache_entries,
            cache_bytes=cache_bytes,
            index_dir=index_dir,
            verify_files=verify_files,
        )
        envs = [HardTokenEnv(dataset, env_cfg) for _ in range(count)]
    else:
        envs = [LPEnv(env_cfg) for _ in range(count)]
    n_features = envs[0].n_features
    while True:
        command, payload = conn.recv()
        if command == "reset":
            conn.send(np.stack([env.reset(seed=seed)[-1] for env, seed in zip(envs, payload)]))
        elif command == "step":
            feats = np.empty((count, n_features), dtype=np.float32)
            rewards = np.zeros(count, dtype=np.float64)
            infos = []
            for i, env in enumerate(envs):
                window, reward, _, info = env.step(payload[i])
                feats[i] = window[-1]
                rewards[i] = reward
                infos.append(info)
            conn.send((feats, rewards, infos))
        else:
            conn.close()
            return


class LocalVecEnv:
    """Meme interface que VecEnv, execution dans le processus courant."""

    def __init__(
        self,
        env_cfg: EnvConfig,
        n_envs: int,
        env_kind: str = "base",
        dataset_path: str | None = None,
        max_fee_rate: float | None = None,
        min_tvl_usd: float | None = None,
        min_volume_24h: float | None = None,
        cache_entries: int | None = None,
        cache_bytes: int | None = None,
        index_dir: str | None = None,
        verify_files: bool | None = None,
    ) -> None:
        self.dataset = None
        if env_kind == "hard":
            from meteora_lp.hard_env import HardTokenEnv

            self.dataset = _make_dataset(
                dataset_path,
                train=True,
                max_fee_rate=max_fee_rate,
                min_tvl_usd=min_tvl_usd,
                min_volume_24h=min_volume_24h,
                cache_entries=cache_entries,
                cache_bytes=cache_bytes,
                index_dir=index_dir,
                verify_files=verify_files,
            )
            self.envs = [HardTokenEnv(self.dataset, env_cfg) for _ in range(n_envs)]
        else:
            self.envs = [LPEnv(env_cfg) for _ in range(n_envs)]
        self.n_features = self.envs[0].n_features
        self.action_head_sizes = tuple(self.envs[0].action_head_sizes)

    def reset(self, seeds: list[int]) -> np.ndarray:
        return np.stack([env.reset(seed=seed)[-1] for env, seed in zip(self.envs, seeds)])

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        feats = np.empty((len(self.envs), self.n_features), dtype=np.float32)
        rewards = np.zeros(len(self.envs), dtype=np.float64)
        infos = []
        for i, (env, action) in enumerate(zip(self.envs, actions)):
            window, reward, _, info = env.step(action)
            feats[i] = window[-1]
            rewards[i] = reward
            infos.append(info)
        return feats, rewards, infos

    def close(self) -> None:
        if self.dataset is not None:
            self.dataset.close()
        return None


class VecEnv:
    def __init__(
        self,
        env_cfg: EnvConfig,
        n_envs: int,
        n_workers: int,
        env_kind: str = "base",
        dataset_path: str | None = None,
        max_fee_rate: float | None = None,
        min_tvl_usd: float | None = None,
        min_volume_24h: float | None = None,
        cache_entries: int | None = None,
        cache_bytes: int | None = None,
        index_dir: str | None = None,
        verify_files: bool | None = None,
    ) -> None:
        self.n_envs = n_envs
        self.n_features = feature_dim(env_cfg)
        self.action_head_sizes = tuple(action_head_sizes(env_cfg))
        chunks = [len(c) for c in np.array_split(np.arange(n_envs), n_workers) if len(c)]
        context = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        for count in chunks:
            parent, child = context.Pipe()
            process = context.Process(
                target=_worker,
                args=(
                    child,
                    env_cfg,
                    count,
                    env_kind,
                    dataset_path,
                    max_fee_rate,
                    min_tvl_usd,
                    min_volume_24h,
                    cache_entries,
                    cache_bytes,
                    index_dir,
                    verify_files,
                ),
                daemon=True,
            )
            process.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(process)
        self._sizes = chunks

    def reset(self, seeds: list[int]) -> np.ndarray:
        offset = 0
        for conn, size in zip(self._conns, self._sizes):
            conn.send(("reset", seeds[offset:offset + size]))
            offset += size
        return np.concatenate([conn.recv() for conn in self._conns], axis=0)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        offset = 0
        for conn, size in zip(self._conns, self._sizes):
            conn.send(("step", actions[offset:offset + size]))
            offset += size
        results = [conn.recv() for conn in self._conns]
        feats = np.concatenate([r[0] for r in results], axis=0)
        rewards = np.concatenate([r[1] for r in results], axis=0)
        infos = [info for r in results for info in r[2]]
        return feats, rewards, infos

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for process in self._procs:
            process.join(timeout=5)
