"""Dataset indexe de bars 5 min reelles et fabrique d'environnement LP v2.

Le fichier ``bars.jsonl`` complet fait plusieurs Go : on ne le charge pas en RAM.
Un index pickle contient, pour chaque episode de 288 barres (24 h), les offsets
octets dans le fichier. Les workers du VecEnv lisent uniquement l'episode
demande, ce qui permet de streamer le dataset depuis le SSD.

Format d'index (pickle) ::

    {
      "bars_file": "...",
      "episodes": [
        {"pool": ..., "epoch": ..., "half": 0, "start": 123, "end": 456,
         "bars": 288, "name": ..., "bin_step": 20, "decimals": 6},
        ...
      ],
      "meta": {...}
    }

L'index est construit par ``build_index`` (voir aussi
``scripts/build_real_bars_index.py``).
"""

from __future__ import annotations

import json
import math
import pathlib
import pickle
import zlib
from collections import defaultdict

import numpy as np

from meteora_lp.dlmm.pool import PoolParams
from meteora_lp.env import MAX_BINS, EnvConfig, LPEnv
from meteora_lp.market import MarketPath

CAPITAL_SOL = 10.0
TVL_SOL = 1000.0
SOL_PRICE = 71.9
BARS_PER_EPISODE = 288
BARS_PER_EPOCH = 576


def stable_seed(*parts: object) -> int:
    payload = ":".join(str(part) for part in parts).encode()
    return zlib.crc32(payload) % (2**31)


def bars_to_path(
    bars: list[dict],
) -> tuple[MarketPath, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Construit le chemin de prix + les volumes/swaps horaires et 5 min."""
    p0 = float(bars[0]["open"])
    minutes = len(bars) * 5
    log_price = np.zeros(minutes + 1, dtype=np.float64)
    raw_volume = np.zeros(minutes, dtype=np.float64)
    hourly_volume = np.zeros(24, dtype=np.float64)
    hourly_swaps = np.zeros(24, dtype=np.float64)
    bar_volume = np.zeros(len(bars), dtype=np.float64)
    bar_swaps = np.zeros(len(bars), dtype=np.float64)
    total_fees = 0.0
    for index, bar in enumerate(bars):
        open_, high, low, close = (float(bar[k]) for k in ("open", "high", "low", "close"))
        for offset, price in enumerate((open_, high, low, close, close)):
            log_price[index * 5 + offset + 1] = math.log(max(price, 1e-18) / p0)
        volume = float(bar["volume_sol"])
        bar_volume[index] = volume
        bar_swaps[index] = float(bar["swaps"])
        raw_volume[index * 5:(index + 1) * 5] = volume / 5.0
        hour = index // 12
        if hour < 24:
            hourly_volume[hour] += volume
            hourly_swaps[hour] += float(bar["swaps"])
        total_fees += float(bar["fees_sol"])
    mean_volume = float(raw_volume.mean())
    activity = raw_volume / mean_volume if mean_volume > 0 else np.ones_like(raw_volume)
    activity = np.clip(activity, 0.0, 5.0)
    path = MarketPath(
        log_price=log_price,
        activity=activity,
        sigma=np.zeros(minutes, dtype=np.float64),
        params={
            "daily_sd": 0.0,
            "vol_sd": 0.0,
            "jump_comp": 0.0,
            "mirrored": False,
            "mean_reverting": False,
            "generator": "global_events_real_bars",
        },
    )
    total_volume = float(np.sum(hourly_volume))
    fee_rate = total_fees / total_volume if total_volume > 0 else 0.003
    return path, p0, hourly_volume, hourly_swaps, bar_volume, bar_swaps, fee_rate


def make_env(
    bars: list[dict],
    meta: dict,
    seed: int,
    *,
    reward_mode: str = "capital_pct",
    loss_penalty_coef: float = 1.0,
    decisions: int = 24,
    minutes_per_decision: int = 60,
    features_v2: bool = True,
    tvl_usd: float | None = None,
    fee_rate_observed: float | None = None,
    fee_rate_lp: float | None = None,
    protocol_share: int = 1000,
    base_factor: int | None = None,
    variable_fee_control: int = 40000,
    tvl_floor_sol: float = TVL_SOL,
    capital_sol: float | None = None,
    gas_sol: float | None = None,
    max_bins: int | None = None,
    in_range_bonus: float | None = None,
    out_of_range_penalty: float | None = None,
    reposition_penalty: float | None = None,
    flat_penalty: float | None = None,
    wallet_drawdown_penalty: float | None = None,
    wallet_terminal_penalty: float | None = None,
) -> LPEnv:
    path, p0, hourly_volume, hourly_swaps, bar_volume, bar_swaps, fee_rate = bars_to_path(bars)
    group = max(1, int(minutes_per_decision) // 5)
    if group == 1:
        obs_volume, obs_swaps = bar_volume, bar_swaps
    elif int(minutes_per_decision) == 60:
        obs_volume, obs_swaps = hourly_volume, hourly_swaps
    else:
        n = len(bar_volume) // group
        obs_volume = bar_volume[: n * group].reshape(n, group).sum(axis=1)
        obs_swaps = bar_swaps[: n * group].reshape(n, group).sum(axis=1)
    decimals = int(meta.get("decimals", 6))
    bin_step = int(meta.get("bin_step", 20))
    observed_fee_rate = float(fee_rate if fee_rate_observed is None else fee_rate_observed)
    if fee_rate_lp is not None:
        # Tarif LP impose : on cale le tarif de base pour que le modele de fees
        # du pool colle au taux observe, sans composante variable.
        target = max(0.0, min(float(fee_rate_lp), 0.99))
        base_rate_1e9 = int(round(target * 1e9))
        base_factor = max(0, base_rate_1e9 // max(1, bin_step * 10))
        variable_fee_control = 0
    elif base_factor is None:
        base_factor = 10000
    params = PoolParams(
        bin_step=bin_step,
        base_factor=base_factor,
        variable_fee_control=variable_fee_control,
        protocol_share=protocol_share,
    )
    tvl_value = float(tvl_usd or meta.get("tvl") or 0.0)
    # Le manifeste est en USD mais certaines petites pools ont une TVL obsolete.
    # Plancher 1000 SOL pour eviter qu'un capital de 10 SOL domine un pool mort.
    tvl_sol = max(float(tvl_floor_sol), tvl_value / SOL_PRICE) if tvl_value > 0 else float(tvl_floor_sol)
    cfg = EnvConfig(
        decisions=decisions,
        minutes_per_decision=minutes_per_decision,
        heads_v2=True,
        widths_v2=True,
        features_v2=features_v2,
        market_path=path,
        pool_params_override=params,
        p0_sol_fixed=p0 * 10.0 ** (decimals - 9),
        token_decimals=decimals,
        capital_sol_fixed=CAPITAL_SOL if capital_sol is None else float(capital_sol),
        gas_sol=0.5 if gas_sol is None else float(gas_sol),
        max_bins=MAX_BINS if max_bins is None else int(max_bins),
        in_range_bonus=0.0 if in_range_bonus is None else float(in_range_bonus),
        out_of_range_penalty=0.0 if out_of_range_penalty is None else float(out_of_range_penalty),
        reposition_penalty=0.0 if reposition_penalty is None else float(reposition_penalty),
        flat_penalty=0.0 if flat_penalty is None else float(flat_penalty),
        wallet_drawdown_penalty=0.0 if wallet_drawdown_penalty is None else float(wallet_drawdown_penalty),
        wallet_terminal_penalty=0.0 if wallet_terminal_penalty is None else float(wallet_terminal_penalty),
        tvl_sol_fixed=tvl_sol,
        retail_rate_fixed=2.0,
        turnover_fixed=min(20.0, float(np.sum(hourly_volume)) / tvl_sol),
        observed_volume_sol=obs_volume[:decisions],
        observed_swaps=obs_swaps[:decisions],
        observed_fee_rate=observed_fee_rate,
        sim_volume_sol=bar_volume,
        sim_swaps=bar_swaps,
        reward_mode=reward_mode,
        loss_penalty_coef=loss_penalty_coef,
        breakeven_gate=False,
        negative_penalty=0.0,
        drawdown_penalty=0.0,
        terminal_penalty=0.0,
    )
    env = LPEnv(cfg)
    env.reset(seed=seed)
    return env


def _prefix(line: bytes) -> bytes:
    """Prefixe stable d'une ligne de bar : pool + name + epoch (sans timestamp)."""
    marker = line.find(b'"timestamp"')
    return line if marker < 0 else line[:marker]


def build_index(
    bars_file: str | pathlib.Path,
    index_file: str | pathlib.Path | None = None,
    *,
    max_episodes: int | None = None,
) -> pathlib.Path:
    """Construit l'index des episodes a partir du JSONL de bars.

    Le fichier produit par ``build_real_bars_v2.py`` est groupe par (pool, epoch) :
    toutes les lignes d'un couple sont contigues. On profite de cette propriete
    pour indexer sans charger le fichier en RAM.
    """
    bars_path = pathlib.Path(bars_file)
    index_path = pathlib.Path(index_file) if index_file else bars_path.with_name("index.pkl")
    episodes: list[dict] = []
    meta_first: dict | None = None
    groups = 0

    with bars_path.open("rb") as handle:
        first = handle.readline()
        if not first:
            raise SystemExit(f"fichier vide: {bars_path}")
        try:
            obj = json.loads(first)
        except ValueError as exc:
            raise SystemExit(f"premiere ligne JSON invalide: {exc}") from exc
        prefix = _prefix(first)
        group_start = 0
        count = 1
        half1_start: int | None = None
        meta_first = {
            "name": obj.get("name"),
            "bin_step": int(obj.get("bin_step", 20)),
            "decimals": int(obj.get("decimals", 6)),
        }
        stopped_early = False
        while True:
            line_start = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.startswith(prefix):
                # flush du groupe precedent
                groups += 1
                _append_group(episodes, obj, group_start, line_start, count, half1_start, meta_first, max_episodes)
                if max_episodes is not None and len(episodes) >= max_episodes:
                    stopped_early = True
                    break
                # nouveau groupe
                try:
                    obj = json.loads(line)
                except ValueError:
                    prefix = b""
                    count = 1
                    group_start = line_start
                    half1_start = None
                    continue
                prefix = _prefix(line)
                group_start = line_start
                count = 1
                half1_start = None
                meta_first = {
                    "name": obj.get("name"),
                    "bin_step": int(obj.get("bin_step", 20)),
                    "decimals": int(obj.get("decimals", 6)),
                }
                continue
            if count == BARS_PER_EPISODE:
                half1_start = line_start
            count += 1
        if not stopped_early:
            groups += 1
            _append_group(episodes, obj, group_start, handle.tell(), count, half1_start, meta_first, max_episodes)

    data = {
        "bars_file": str(bars_path),
        "episodes": episodes,
        "meta": {
            "groups": groups,
            "episodes": len(episodes),
            "bars_per_episode": BARS_PER_EPISODE,
            "bars_per_epoch": BARS_PER_EPOCH,
        },
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = index_path.with_suffix(index_path.suffix + ".tmp")
    tmp.write_bytes(pickle.dumps(data))
    tmp.replace(index_path)
    return index_path


def _append_group(
    episodes: list[dict],
    obj: dict,
    start: int,
    end: int,
    count: int,
    half1_start: int | None,
    meta: dict,
    max_episodes: int | None,
) -> None:
    if count < BARS_PER_EPISODE:
        return
    pool = str(obj.get("pool"))
    epoch = int(obj.get("epoch", 0))
    half0_end = half1_start if half1_start is not None else end
    episodes.append(
        {
            "pool": pool,
            "epoch": epoch,
            "half": 0,
            "start": start,
            "end": half0_end,
            "bars": BARS_PER_EPISODE,
            **meta,
        }
    )
    if max_episodes is not None and len(episodes) >= max_episodes:
        return
    if count >= BARS_PER_EPOCH and half1_start is not None:
        episodes.append(
            {
                "pool": pool,
                "epoch": epoch,
                "half": 1,
                "start": half1_start,
                "end": end,
                "bars": BARS_PER_EPISODE,
                **meta,
            }
        )


class RealBarsDataset:
    """Acces aleatoire aux episodes indexes, avec un handle par processus."""

    def __init__(self, bars_file: str | pathlib.Path, index_file: str | pathlib.Path):
        self.bars_file = pathlib.Path(bars_file)
        self.index_file = pathlib.Path(index_file)
        payload = pickle.loads(self.index_file.read_bytes())
        if isinstance(payload, dict):
            self.episodes: list[dict] = payload["episodes"]
            self.meta = payload.get("meta", {})
        else:
            self.episodes = list(payload)
            self.meta = {}
        self.pool_meta: dict[str, dict] = {}
        meta_path = self.bars_file.parent / "meta.json"
        if meta_path.exists():
            try:
                meta_payload = json.loads(meta_path.read_text())
                if isinstance(meta_payload, dict):
                    self.pool_meta = meta_payload.get("pools", {})
            except (OSError, ValueError):
                self.pool_meta = {}
        self._handle = None

    def __len__(self) -> int:
        return len(self.episodes)

    def read_episode(self, index: int) -> tuple[list[dict], dict]:
        episode = self.episodes[int(index)]
        if self._handle is None:
            self._handle = self.bars_file.open("rb")
        self._handle.seek(int(episode["start"]))
        payload = self._handle.read(max(0, int(episode["end"]) - int(episode["start"])))
        bars: list[dict] = []
        for line in payload.splitlines():
            if len(bars) >= BARS_PER_EPISODE:
                break
            try:
                bars.append(json.loads(line))
            except ValueError:
                continue
        if len(bars) < BARS_PER_EPISODE:
            raise RuntimeError(
                f"episode incomplet {episode['pool']} {episode['epoch']}/{episode['half']}: "
                f"{len(bars)} barres"
            )
        pool_meta = self.pool_meta.get(str(episode["pool"]), {})
        meta = {
            "name": episode.get("name"),
            "bin_step": int(episode.get("bin_step", 20)),
            "decimals": int(episode.get("decimals", 6)),
            "tvl": float(pool_meta.get("tvl") or 0.0),
            "tax_bps": int(pool_meta.get("tax_bps") or 0),
            "launchpad": bool(pool_meta.get("launchpad") or False),
            "rug": bool(pool_meta.get("rug") or False),
            "dead": bool(pool_meta.get("dead") or False),
        }
        return bars, meta

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def split_indices(episodes: list[dict], test_fraction: float = 0.10, val_fraction: float = 0.10):
    """Split deterministe par pool, comme `train_bc_v2.split_pools`."""
    pools = sorted({str(episode["pool"]) for episode in episodes})
    n_test = max(1, int(round(len(pools) * test_fraction)))
    step = max(1, len(pools) // n_test)
    test_pools = set(pools[::step][:n_test])
    train_pools = [pool for pool in pools if pool not in test_pools]
    n_val = max(1, int(round(len(train_pools) * val_fraction)))
    vstep = max(1, len(train_pools) // n_val)
    val_pools = set(train_pools[::vstep][:n_val])
    train_indices = [i for i, ep in enumerate(episodes) if ep["pool"] not in test_pools and ep["pool"] not in val_pools]
    val_indices = [i for i, ep in enumerate(episodes) if ep["pool"] in val_pools]
    test_indices = [i for i, ep in enumerate(episodes) if ep["pool"] in test_pools]
    return {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
        "train_pools": sorted(set(pools) - test_pools - val_pools),
        "val_pools": sorted(val_pools),
        "test_pools": sorted(test_pools),
    }
