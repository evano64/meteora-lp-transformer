"""Environnement de fine-tuning sur les tokens reels ou le modele perd.

Chaque episode echantillonne un token perdant, puis cree une variante synthetique
de sa trajectoire (block bootstrap des rendements 5 min) pour eviter de memoriser
la trajectoire exacte du benchmark. Le masque "chute uniquement" et les frais
champ moyen sont appliques comme dans le benchmark.
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from dataclasses import replace

import numpy as np

from meteora_lp.dlmm.pool import PoolParams
from meteora_lp.dlmm.qmath import price_from_id
from meteora_lp.env import ACTION_TYPES, EnvConfig, LPEnv
from meteora_lp.loader import (
    AUTO_INDEX_DIR,
    JsonPayloadSource,
    LRUCache,
    ShardPayloadSource,
    TokenRecord,
    estimate_payload_bytes,
    load_json_index,
    load_shard_index,
    resolve_cache_limits,
)
from meteora_lp.market import MarketPath
from meteora_lp.meanfield import MeanFieldFeeModel

REPOSITION = ACTION_TYPES.index("reposition")
KEEP = ACTION_TYPES.index("keep")
SOL_PRICE = 71.9


def rebalance_bins(raw_bins: dict, bin_step: int, start_bin: int) -> dict:
    real = {}
    for key, (amount_x, amount_y, supply) in raw_bins.items():
        bin_id = int(key)
        value = int(supply) >> 64
        if value <= 0:
            continue
        try:
            price = price_from_id(bin_id, bin_step)
        except Exception:
            continue
        if price <= 0:
            continue
        if bin_id < start_bin:
            real[key] = (0, value, int(supply))
        elif bin_id > start_bin:
            real[key] = (((value << 64) // price), 0, int(supply))
        else:
            dy = value // 2
            real[key] = ((((value - dy) << 64) // price), dy, int(supply))
    return real


class HardTokenDataset:
    """Tokens perdants + variantes synthetiques generees a la volee.

    Les metadonnees sont indexees une fois (manifest ou index compact), puis les
    payloads sont lus a la demande. Le cache est un LRU borne en nombre
    d'entrees et en octets estimes, ce qui evite la croissance memoire sur les
    datasets a dizaines de milliers de fichiers. Un dataset converti en shards
    NumPy est reconnu automatiquement (``loader.json`` a la racine).
    """

    def __init__(
        self,
        path: str | pathlib.Path,
        train: bool = True,
        holdout: list[str] | None = None,
        max_fee_rate: float | None = None,
        min_tvl_usd: float | None = None,
        min_volume_24h: float | None = None,
        cache_entries: int | None = None,
        cache_bytes: int | None = None,
        index_dir: str | pathlib.Path | None | object = AUTO_INDEX_DIR,
        verify_files: bool | None = None,
        source: str = "auto",
    ) -> None:
        raw_path = pathlib.Path(path)
        self.dir = raw_path if raw_path.is_dir() else None
        self._records = False
        self._inline: dict[str, dict] = {}
        self._source: JsonPayloadSource | ShardPayloadSource | None = None
        self.samples = 0
        self.payload_loads = 0
        self.payload_load_seconds = 0.0
        self.payload_bytes_read = 0
        self.index_seconds = 0.0
        self.index_source = "file"
        self.format = "inline"

        entries, octets = resolve_cache_limits(cache_entries, cache_bytes)
        self.cache = LRUCache(entries, octets, weight=estimate_payload_bytes, name="payloads")
        # Compatibilite avec l'ancien attribut prive (lecture/len/get).
        self._cache = self.cache

        if self.dir is not None:
            has_shards = (self.dir / "loader.json").is_file()
            if source not in ("auto", "json", "shards"):
                raise ValueError(f"source inconnue : {source!r}")
            if source == "shards" and not has_shards:
                raise FileNotFoundError(f"loader.json introuvable dans {self.dir}")
            if has_shards and source in ("auto", "shards"):
                index = load_shard_index(self.dir)
                self._source = ShardPayloadSource(self.dir)
                self.format = "shards"
                self.index_source = "shards"
            else:
                index = load_json_index(self.dir, index_dir=index_dir, verify_files=verify_files)
                self._source = JsonPayloadSource(self.dir)
                self.format = "json"
                self.index_source = index.source
                self._inline = index.inline_payloads
            self.index_seconds = index.seconds
            self.meta = index.meta
            self.holdout = set(holdout if holdout is not None else index.holdout)
            self._records = True
            tokens: list[TokenRecord] | list[dict] = index.records
        else:
            data = json.loads(raw_path.read_text(encoding="utf-8"))
            self.meta = data.get("meta", {})
            self.holdout = set(holdout if holdout is not None else data.get("holdout", []))
            tokens = data["tokens"]
            if train:
                tokens = [token for token in tokens if token["name"] not in self.holdout]
            else:
                tokens = [token for token in tokens if token["name"] in self.holdout]
            self.index_seconds = 0.0
            self.index_source = "manifest-file"

        if self._records:
            selected = [record for record in tokens if record.ath_close > 0.0]
            if train:
                selected = [record for record in selected if (record.split or "train") == "train"]
            else:
                selected = [record for record in selected if record.split in ("val", "test")]
        else:
            selected = list(tokens)
        if max_fee_rate is not None:
            selected = [record for record in selected if float(record.get("fee_rate", 0.0)) <= max_fee_rate]
        if min_tvl_usd is not None:
            selected = [record for record in selected if float(record.get("tvl_usd", 0.0)) >= min_tvl_usd]
        if min_volume_24h is not None:
            selected = [record for record in selected if float(record.get("volume_24h_usd", 0.0)) >= min_volume_24h]
        self.tokens = selected
        if not self.tokens:
            raise RuntimeError(f"dataset vide (train={train}, holdout={self.holdout}, filtres qualite)")

    def payload_for(self, record: TokenRecord) -> dict:
        """Charge le payload d'un token, en passant par le cache LRU."""
        if record.inline:
            return self._inline.get(record.file, {})
        cached = self.cache.get(record.file)
        if cached is not None:
            return cached
        if self._source is None:
            raise RuntimeError("aucune source de payload configuree")
        before_bytes = getattr(self._source, "bytes_read", 0)
        started = time.perf_counter()
        payload = self._source.load(record)
        elapsed = time.perf_counter() - started
        after_bytes = getattr(self._source, "bytes_read", before_bytes)
        self.payload_loads += 1
        self.payload_load_seconds += elapsed
        self.payload_bytes_read += max(0, after_bytes - before_bytes)
        self.cache.put(record.file, payload)
        return payload

    def stats(self) -> dict:
        """Statistiques loader + cache (hits, misses, octets, temps de parsing)."""
        info = self.cache.stats()
        info.update(
            {
                "format": self.format,
                "tokens": len(self.tokens),
                "samples": self.samples,
                "index_source": self.index_source,
                "index_seconds": self.index_seconds,
                "payload_loads": self.payload_loads,
                "payload_load_seconds": self.payload_load_seconds,
                "payload_load_mean_ms": (
                    1000.0 * self.payload_load_seconds / self.payload_loads if self.payload_loads else 0.0
                ),
                "payload_bytes_read": self.payload_bytes_read,
            }
        )
        return info

    def reset_stats(self) -> None:
        """Remet a zero les compteurs de chargement et de cache (pas le contenu)."""
        self.samples = 0
        self.payload_loads = 0
        self.payload_load_seconds = 0.0
        self.payload_bytes_read = 0
        self.cache.reset_stats()
        if self._source is not None:
            self._source.loads = 0
            self._source.load_seconds = 0.0
            self._source.bytes_read = 0

    def close(self) -> None:
        """Libere le cache et les ressources de la source de payloads."""
        self.cache.clear(reset_stats=False)
        if self._source is not None:
            self._source.close()

    def sample(self, rng: np.random.Generator, decisions: int = 288, augment: bool = True) -> dict:
        self.samples += 1
        token = self.tokens[int(rng.integers(len(self.tokens)))]
        if isinstance(token, TokenRecord):
            payload = self.payload_for(token)
            token = {**token.to_dict(), **payload}
        base_bars = token["bars"]
        ath_close = float(token["ath_close"])
        if not augment:
            bars = [dict(bar) for bar in base_bars[:decisions]]
            while len(bars) < decisions:
                last = dict(bars[-1]) if bars else {"open": ath_close, "high": ath_close, "low": ath_close, "close": ath_close, "volume": 0.0}
                last["open"] = last["close"]
                bars.append(last)
        else:
            bars = self._synthetic_bars(token, rng, decisions)
        closes = [float(bar["close"]) for bar in bars]
        chute = [False] * len(bars)
        for t in range(1, len(bars)):
            if t <= 12:
                chute[t] = closes[t - 1] < ath_close
            else:
                chute[t] = closes[t - 1] < closes[t - 13]
        bin_step = int(token["bin_step"])
        decimals = int(token["decimals"])
        p0_raw = ath_close * (10.0 ** (9 - decimals))
        start_bin = math.floor(math.log(p0_raw) / math.log1p(bin_step / 1e4))
        real_bins = rebalance_bins(token["raw_bins"], bin_step, start_bin)
        fee_rate = float(token["fee_rate"]) * float(np.exp(rng.normal(0.0, 0.3)))
        fee_rate = float(np.clip(fee_rate, 5e-5, 0.03))
        tvl_sol = float(token["tvl_sol"]) * float(np.exp(rng.normal(0.0, 0.3)))
        tvl_sol = float(np.clip(tvl_sol, 10.0, 1e6))
        floor_value = int(token["floor_value"] * float(np.exp(rng.normal(0.0, 0.3))))
        lp_share = float(token["lp_share"])
        path = self._path_from(bars, ath_close)
        observed_volume = np.array([float(bar["volume"]) / SOL_PRICE for bar in bars], dtype=np.float64)
        fee_model = MeanFieldFeeModel(
            token["raw_bins"], floor_value, bin_step, decimals, fee_rate, lp_share, bars
        )
        return {
            "name": token["name"],
            "ath_close": ath_close,
            "bars": bars,
            "chute": chute,
            "path": path,
            "real_bins": real_bins,
            "existing_arrays": tuple(token["existing_arrays"]),
            "bin_step": bin_step,
            "decimals": decimals,
            "fee_rate": fee_rate,
            "tvl_sol": tvl_sol,
            "floor_value": floor_value,
            "lp_share": lp_share,
            "observed_volume": observed_volume,
            "fee_model": fee_model,
            "decisions": len(bars),
        }

    def _synthetic_bars(self, token: dict, rng: np.random.Generator, decisions: int) -> list[dict]:
        base_bars = token["bars"]
        ath_close = float(token["ath_close"])
        prices = [ath_close] + [float(bar["close"]) for bar in base_bars]
        returns = np.diff(np.log(np.maximum(prices, 1e-18)))
        if returns.size < 2:
            returns = rng.normal(-0.002, 0.01, size=max(2, decisions))
        block = int(rng.integers(6, 25))
        pieces = []
        while len(pieces) < decisions:
            start = int(rng.integers(0, max(1, len(returns) - block + 1)))
            pieces.extend(returns[start:start + block].tolist())
        ret = np.asarray(pieces[:decisions], dtype=np.float64)
        base_total = math.log(max(float(base_bars[-1]["close"]), 1e-18) / ath_close)
        # La fenetre de base fait 0.4 a 7 jours ; l'episode d'entrainement fait 1 jour.
        # On met le decline a l'echelle du nombre de jours, avec 20 % de scenarios de crash.
        horizon_scale = min(1.0, decisions / max(len(base_bars), 1))
        if rng.random() < 0.2:
            target = base_total * float(rng.uniform(0.8, 1.2))
        else:
            target = base_total * horizon_scale * float(rng.uniform(0.5, 1.5))
        target = float(np.clip(target, -3.5, 0.5))
        ret += (target - ret.sum()) / decisions
        volumes = np.array([float(bar["volume"]) for bar in base_bars], dtype=np.float64)
        if volumes.size == 0 or volumes.mean() <= 0:
            volumes = np.ones(max(1, len(base_bars)))
        vol_pieces = []
        while len(vol_pieces) < decisions:
            start = int(rng.integers(0, max(1, len(volumes) - block + 1)))
            vol_pieces.extend(volumes[start:start + block].tolist())
        volume = np.asarray(vol_pieces[:decisions], dtype=np.float64) * np.exp(rng.normal(0.0, 0.35, decisions))
        volume = np.maximum(volume, 0.0)
        bars = []
        price = ath_close
        for i in range(decisions):
            open_ = price
            price = max(price * math.exp(float(ret[i])), 1e-18)
            close = price
            wick = abs(float(rng.normal(0.0, 0.35))) * abs(float(ret[i]))
            high = max(open_, close) * math.exp(wick)
            low = min(open_, close) * math.exp(-wick)
            bars.append(
                {
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": float(volume[i]),
                }
            )
        return bars

    @staticmethod
    def _path_from(bars: list[dict], p0: float) -> MarketPath:
        n = len(bars)
        log_price = np.zeros(n * 5 + 1)
        volume = np.zeros(n * 5)
        for i, bar in enumerate(bars):
            open_ = float(bar["open"])
            close = float(bar["close"])
            for k, price in enumerate((open_, close, close, close, close)):
                log_price[i * 5 + k + 1] = math.log(price / p0)
            volume[i * 5:(i + 1) * 5] = float(bar["volume"]) / SOL_PRICE
        mean = float(volume.mean()) if volume.size and volume.mean() > 0 else 1.0
        return MarketPath(
            log_price=log_price,
            activity=volume / mean,
            sigma=np.zeros(n * 5),
            params={"generator": "hard_token_augmentation"},
        )


class HardTokenEnv(LPEnv):
    def __init__(self, dataset: HardTokenDataset, cfg: EnvConfig) -> None:
        self.dataset = dataset
        self.base_cfg = cfg
        super().__init__(cfg)

    def reset(self, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        sample = self.dataset.sample(rng, decisions=self.base_cfg.decisions, augment=True)
        pool_params = PoolParams(
            bin_step=int(sample["bin_step"]),
            base_factor=10000,
            filter_period=30,
            decay_period=600,
            reduction_factor=5000,
            variable_fee_control=20000,
            max_volatility_accumulator=350000,
            protocol_share=1000,
            collect_fee_mode=0,
            fee_scale=1e-9,
        )
        cfg = replace(
            self.base_cfg,
            decisions=sample["decisions"],
            market_path=sample["path"],
            pool_params_override=pool_params,
            p0_sol_fixed=sample["ath_close"],
            real_bins=sample["real_bins"],
            existing_bin_arrays=sample["existing_arrays"],
            token_decimals=sample["decimals"],
            tvl_sol_fixed=sample["tvl_sol"],
            observed_fee_rate=sample["fee_rate"],
            observed_volume_sol=sample["observed_volume"],
            synthetic_bg=False,
        )
        self.cfg = cfg
        self.fee_model = sample["fee_model"]
        self.chute = sample["chute"]
        self.token_name = sample["name"]
        self.external_fee_y = 0
        observation = super().reset(seed)
        self.last_info["token"] = self.token_name
        self.last_info["chute"] = bool(self.chute[0]) if self.chute else False
        return observation

    def step(self, action) -> tuple[np.ndarray, float, bool, dict]:
        a_type, a_width, a_side, a_shape = (int(value) for value in action)
        cfg = self.cfg
        t = self.decision
        requested = a_type
        gated = self.gated
        self.last_exec = None
        self.last_claim_exec = None
        if a_type == REPOSITION and (t >= len(self.chute) or not self.chute[t]):
            a_type = KEEP
        a_type, gate_blocked = self._gate_action(a_type)
        executed = self._apply_action(a_type, a_width, a_side, a_shape)
        volume_sol, swaps = self._simulate_interval()
        fee = self.fee_model.fee(self, t)
        fee_claimed = True
        if fee:
            if self.exec_cfg is not None:
                fee_claimed = self._apply_execution_claim(
                    int(fee), timestamp=float(t * cfg.minutes_per_decision * 60)
                )
            if fee_claimed:
                self.wallet_y += fee
                self.external_fee_y += fee
        flow_sol = volume_sol
        flow_swaps = swaps
        if cfg.observed_volume_sol is not None:
            flow_sol = float(cfg.observed_volume_sol[t])
        if cfg.observed_swaps is not None:
            flow_swaps = int(cfg.observed_swaps[t])
        self.decision += 1
        self.last_action = (a_type, a_width, a_side, a_shape)
        previous = self.snapshot
        self._feats.append(self._measure(volume_sol, swaps, flow_sol, flow_swaps))
        done = self.decision >= cfg.decisions
        reward = self._settle_reward(previous, executed, done)
        self.last_info["gated"] = gated
        self.last_info["gate_blocked"] = gate_blocked
        self.last_info["action_type"] = a_type
        self.last_info["requested_action_type"] = requested
        self.last_info["token"] = self.token_name
        self.last_info["chute"] = bool(self.chute[t]) if t < len(self.chute) else False
        self.last_info["external_fee_sol"] = self.external_fee_y / 1_000_000_000
        self.last_info["external_fee_claimed"] = bool(fee_claimed)
        return self.window(), reward, done, self.last_info
