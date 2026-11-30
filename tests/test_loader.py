"""Tests du loader borne, de l'index compact et des shards NumPy."""

from __future__ import annotations

import json
import math
import pathlib
import time
import tracemalloc

import numpy as np
import pytest

from meteora_lp.env import EnvConfig
from meteora_lp.hard_env import HardTokenDataset, HardTokenEnv
from meteora_lp.loader import (
    LRUCache,
    ShardPayloadSource,
    convert_to_shards,
    estimate_payload_bytes,
    load_json_index,
    load_shard_index,
)
from meteora_lp.vec_env import LocalVecEnv

ROOT = pathlib.Path(__file__).resolve().parents[1]
REAL_DATASET = ROOT / "runs" / "selected_dataset"
SYNTH_DATASET = ROOT / "runs" / "synthetic_30gb"


def _specs(count: int = 6) -> list[dict]:
    """Specs deterministes : train, val, test, puis token sans fichier."""
    specs = []
    for index in range(count):
        if index < count - 2:
            split = "train"
        elif index == count - 2:
            split = "val"
        else:
            split = "test"
        specs.append(
            {
                "name": f"TOK{index}",
                "pool": f"pool{index}",
                "split": split,
                "fee_rate": 0.002 + 0.001 * index,
                "tvl_usd": 50_000.0 + index,
                "volume_24h_usd": 10_000.0 + index,
                "ath_close": 0.001 * (index + 1),
                "file_ok": True,
                "inline": False,
            }
        )
    return specs


def _make_payload(spec: dict, index: int, n_bars: int = 96, seed: int = 0) -> tuple[dict, dict]:
    """Construit un payload bars/raw_bins et l'entree de manifest associee."""
    rng = np.random.default_rng(seed + index)
    ath = float(spec["ath_close"])
    price = ath if ath > 0 else 1e-9
    bin_step = 100
    decimals = 6
    bars = []
    for _ in range(n_bars):
        open_ = price
        close = max(open_ * math.exp(float(rng.normal(0.0, 0.004))), 1e-12)
        high = max(open_, close) * math.exp(abs(float(rng.normal(0.0, 0.002))))
        low = min(open_, close) * math.exp(-abs(float(rng.normal(0.0, 0.002))))
        volume = float(abs(rng.normal(500.0, 100.0)))
        bars.append({"open": open_, "high": high, "low": low, "close": close, "volume": volume})
        price = close
    start_bin = math.floor(math.log(price * (10.0 ** (9 - decimals))) / math.log1p(bin_step / 1e4))
    raw_bins = {}
    for offset, bin_id in enumerate(range(start_bin - 4, start_bin + 5)):
        # Grands entiers : verifie le round-trip u128 des shards.
        raw_bins[str(bin_id)] = (
            (1 << 80) + offset + index,
            (1 << 70) + offset + index,
            (1 << 100) + 12345 + offset + index,
        )
    payload = {"name": spec["name"], "pool": spec["pool"], "bars": bars, "raw_bins": raw_bins}
    token = {
        "name": spec["name"],
        "pool": spec["pool"],
        "file": f"tokens/{spec['name']}.json",
        "split": spec["split"],
        "ath_close": ath,
        "bin_step": bin_step,
        "decimals": decimals,
        "fee_rate": spec["fee_rate"],
        "lp_share": 0.9,
        "tvl_sol": 500.0 + index,
        "floor_value": 10**9 + index,
        "existing_arrays": [-2, -1, 0, 1],
        "tvl_usd": spec["tvl_usd"],
        "volume_24h_usd": spec["volume_24h_usd"],
    }
    return payload, token


def make_dataset(
    root: pathlib.Path,
    specs: list[dict] | None = None,
    n_bars: int = 96,
    seed: int = 0,
) -> pathlib.Path:
    """Ecrit un dataset JSON minimal compatible avec ``HardTokenDataset``."""
    specs = specs if specs is not None else _specs()
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokens").mkdir(exist_ok=True)
    manifest_tokens = []
    for index, spec in enumerate(specs):
        payload, token = _make_payload(spec, index, n_bars=n_bars, seed=seed)
        if spec.get("inline"):
            token["bars"] = payload["bars"]
            token["raw_bins"] = payload["raw_bins"]
        if spec.get("file_ok", True):
            (root / token["file"]).write_text(json.dumps(payload), encoding="utf-8")
        else:
            token["file"] = f"tokens/missing_{index}.json"
        manifest_tokens.append(token)
    manifest = {"meta": {"test": True}, "holdout": [], "tokens": manifest_tokens}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _snapshot(sample: dict) -> dict:
    """Sous-ensemble comparable d'un echantillon (hors objet fee_model)."""
    return {
        "name": sample["name"],
        "ath_close": sample["ath_close"],
        "bars": [
            (bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"])
            for bar in sample["bars"]
        ],
        "chute": list(sample["chute"]),
        "log_price": sample["path"].log_price.tolist(),
        "activity": sample["path"].activity.tolist(),
        "real_bins": {key: tuple(value) for key, value in sample["real_bins"].items()},
        "existing_arrays": tuple(sample["existing_arrays"]),
        "bin_step": sample["bin_step"],
        "decimals": sample["decimals"],
        "fee_rate": sample["fee_rate"],
        "tvl_sol": sample["tvl_sol"],
        "floor_value": sample["floor_value"],
        "lp_share": sample["lp_share"],
        "observed_volume": sample["observed_volume"].tolist(),
        "decisions": sample["decisions"],
        "liquidity_ids": list(sample["fee_model"].liquidity.ids),
        "liquidity_values": list(sample["fee_model"].liquidity.values),
    }


# ---------------------------------------------------------------------------
# Cache LRU
# ---------------------------------------------------------------------------


def test_lru_eviction_and_hits():
    cache = LRUCache(max_entries=2, weight=lambda value: 1)
    assert cache.put("a", {"value": 1})
    assert cache.put("b", {"value": 2})
    assert cache.get("a") == {"value": 1}
    assert cache.put("c", {"value": 3})
    assert cache.get("b") is None  # b etait le moins recemment utilise
    assert cache.get("a") == {"value": 1}
    assert cache.get("c") == {"value": 3}
    stats = cache.stats()
    assert stats["hits"] == 3
    assert stats["misses"] == 1
    assert stats["evictions"] == 1
    assert stats["entries"] == 2


def test_lru_byte_bound_and_oversize():
    cache = LRUCache(max_entries=100, max_bytes=1000, weight=lambda value: value)
    assert cache.put("a", 400)
    assert cache.put("b", 400)
    assert cache.put("c", 400)  # evince a
    assert cache.size_bytes <= 1000
    assert len(cache) == 2
    assert cache.get("a") is None
    assert not cache.put("huge", 1200)
    stats = cache.stats()
    assert stats["rejected"] == 1
    assert stats["evictions"] == 1


def test_lru_disabled():
    cache = LRUCache(max_entries=0, max_bytes=1000, weight=lambda value: 1)
    assert not cache.put("a", {"value": 1})
    assert cache.get("a") is None
    assert len(cache) == 0
    assert cache.stats()["rejected"] == 1


def test_cache_limits_from_env(monkeypatch):
    from meteora_lp.loader import resolve_cache_limits

    monkeypatch.setenv("METEORA_LP_CACHE_ENTRIES", "3")
    monkeypatch.setenv("METEORA_LP_CACHE_BYTES", "-1")
    assert resolve_cache_limits(None, None) == (3, None)
    assert resolve_cache_limits(1, 2048) == (1, 2048)
    monkeypatch.setenv("METEORA_LP_CACHE_ENTRIES", "-1")
    monkeypatch.setenv("METEORA_LP_CACHE_BYTES", "-1")
    with pytest.raises(ValueError):
        resolve_cache_limits(None, None)


def test_estimate_payload_bytes_grows_with_bars():
    small = {"bars": [{"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}] * 10, "raw_bins": {}}
    large = {"bars": small["bars"] * 10, "raw_bins": {}}
    assert estimate_payload_bytes(small) > 0
    assert estimate_payload_bytes(large) > estimate_payload_bytes(small)


# ---------------------------------------------------------------------------
# Index et cache du dataset
# ---------------------------------------------------------------------------


def test_index_cache_is_reused_and_corruption_falls_back(tmp_path):
    root = make_dataset(tmp_path / "ds")
    index_dir = tmp_path / "index"
    first = HardTokenDataset(root, index_dir=index_dir, cache_entries=1)
    assert first.index_source == "manifest"
    assert first.format == "json"
    second = HardTokenDataset(root, index_dir=index_dir, cache_entries=1)
    assert second.index_source == "index"
    assert [token.name for token in first.tokens] == [token.name for token in second.tokens]
    index_files = list(index_dir.glob("*.npz"))
    assert len(index_files) == 1
    index_files[0].write_bytes(b"corrupted")
    third = HardTokenDataset(root, index_dir=index_dir, cache_entries=1)
    assert third.index_source == "manifest"
    assert len(third.tokens) == 4


def test_index_rebuild_after_manifest_change(tmp_path):
    root = make_dataset(tmp_path / "ds")
    index_dir = tmp_path / "index"
    first = HardTokenDataset(root, index_dir=index_dir, cache_entries=1)
    assert len(first.tokens) == 4
    extra = {
        "name": "NEW",
        "pool": "new",
        "split": "train",
        "fee_rate": 0.001,
        "tvl_usd": 1.0,
        "volume_24h_usd": 1.0,
        "ath_close": 0.01,
        "file_ok": True,
        "inline": False,
    }
    make_dataset(root, _specs() + [extra])
    second = HardTokenDataset(root, index_dir=index_dir, cache_entries=1)
    assert len(second.tokens) == 5
    assert "NEW" in {token.name for token in second.tokens}


def test_verify_files_drops_deleted_tokens(tmp_path):
    root = make_dataset(tmp_path / "ds")
    index_dir = tmp_path / "index"
    first = HardTokenDataset(root, index_dir=index_dir, cache_entries=1)
    assert len(first.tokens) == 4
    (root / "tokens" / "TOK0.json").unlink()
    verified = HardTokenDataset(root, index_dir=index_dir, cache_entries=1, verify_files=True)
    assert {token.name for token in verified.tokens} == {"TOK1", "TOK2", "TOK3"}


def test_cache_reload_and_stats(tmp_path):
    root = make_dataset(tmp_path / "ds")
    dataset = HardTokenDataset(root, cache_entries=1, cache_bytes=10 * 1024 * 1024, index_dir=None)
    records = dataset.tokens
    first = dataset.payload_for(records[0])
    second = dataset.payload_for(records[0])
    assert second is first
    dataset.payload_for(records[1])
    assert dataset.payload_for(records[0]) is not first
    stats = dataset.stats()
    assert stats["entries"] == 1
    assert stats["hits"] == 1
    assert stats["misses"] == 3
    assert stats["evictions"] == 2
    assert stats["bytes"] <= 10 * 1024 * 1024
    assert stats["payload_loads"] == 3


def test_missing_file_and_ath_zero_are_filtered(tmp_path):
    specs = _specs()
    specs.append(
        {
            "name": "MISSING",
            "pool": "missing",
            "split": "train",
            "fee_rate": 0.001,
            "tvl_usd": 1.0,
            "volume_24h_usd": 1.0,
            "ath_close": 0.01,
            "file_ok": False,
            "inline": False,
        }
    )
    specs.append(
        {
            "name": "ZERO",
            "pool": "zero",
            "split": "train",
            "fee_rate": 0.001,
            "tvl_usd": 1.0,
            "volume_24h_usd": 1.0,
            "ath_close": 0.0,
            "file_ok": True,
            "inline": False,
        }
    )
    root = make_dataset(tmp_path / "ds", specs)
    dataset = HardTokenDataset(root, index_dir=None)
    names = {token.name for token in dataset.tokens}
    assert names == {"TOK0", "TOK1", "TOK2", "TOK3"}


def test_filters_and_splits_are_unchanged(tmp_path):
    specs = _specs()
    specs[1]["fee_rate"] = 0.04
    specs[2]["tvl_usd"] = 100.0
    specs[3]["volume_24h_usd"] = 1.0
    root = make_dataset(tmp_path / "ds", specs)
    unfiltered = HardTokenDataset(root, index_dir=None)
    assert len(unfiltered.tokens) == 4
    filtered = HardTokenDataset(
        root,
        index_dir=None,
        max_fee_rate=0.03,
        min_tvl_usd=10_000.0,
        min_volume_24h=100.0,
    )
    assert {token.name for token in filtered.tokens} == {"TOK0"}
    evaluation = HardTokenDataset(root, train=False, index_dir=None)
    assert {token.name for token in evaluation.tokens} == {"TOK4", "TOK5"}


def test_sampling_is_identical_with_and_without_cache(tmp_path):
    root = make_dataset(tmp_path / "ds")
    without = HardTokenDataset(root, cache_entries=0, index_dir=None)
    with_cache = HardTokenDataset(root, cache_entries=4, cache_bytes=10**9, index_dir=None)
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    for _ in range(8):
        left = without.sample(rng_a, decisions=48)
        right = with_cache.sample(rng_b, decisions=48)
        assert _snapshot(left) == _snapshot(right)
    assert with_cache.cache.stats()["hits"] > 0


def test_legacy_manifest_file_still_works(tmp_path):
    specs = _specs(4)
    payload, token = _make_payload(specs[0], 0, n_bars=48)
    token["bars"] = payload["bars"]
    token["raw_bins"] = payload["raw_bins"]
    manifest = {
        "meta": {},
        "holdout": [specs[1]["name"]],
        "tokens": [token, {**token, "name": specs[1]["name"]}],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    dataset = HardTokenDataset(path, cache_entries=1)
    assert len(dataset.tokens) == 1
    sample = dataset.sample(np.random.default_rng(0), decisions=24, augment=False)
    assert sample["name"] == specs[0]["name"]
    assert len(sample["bars"]) == 24


def test_no_memory_growth_with_bounded_cache(tmp_path):
    specs = _specs(24)
    root = make_dataset(tmp_path / "ds", specs, n_bars=600)
    dataset = HardTokenDataset(root, cache_entries=2, cache_bytes=2 * 1024 * 1024, index_dir=None)
    rng = np.random.default_rng(0)
    for _ in range(20):
        dataset.sample(rng, decisions=32, augment=False)
    tracemalloc.start()
    for _ in range(20):
        dataset.sample(rng, decisions=32, augment=False)
    first = tracemalloc.take_snapshot()
    for _ in range(300):
        dataset.sample(rng, decisions=32, augment=False)
    second = tracemalloc.take_snapshot()
    growth = sum(stat.size_diff for stat in second.compare_to(first, "filename"))
    tracemalloc.stop()
    assert len(dataset.cache) <= 2
    assert dataset.cache.size_bytes <= 2 * 1024 * 1024
    assert growth < 2 * 1024 * 1024


# ---------------------------------------------------------------------------
# Shards NumPy
# ---------------------------------------------------------------------------


def test_shard_roundtrip_is_exact(tmp_path):
    root = make_dataset(tmp_path / "ds")
    shard_dir = tmp_path / "shards"
    result = convert_to_shards(root, shard_dir, progress_every=0)
    assert result["tokens"] == 6
    json_ds = HardTokenDataset(root, cache_entries=0, index_dir=None)
    shard_ds = HardTokenDataset(shard_dir, cache_entries=0)
    assert shard_ds.format == "shards"
    assert shard_ds.index_source == "shards"
    assert [token.name for token in json_ds.tokens] == [token.name for token in shard_ds.tokens]
    by_name = {token.name: token for token in json_ds.tokens}
    for record in shard_ds.tokens:
        other = by_name[record.name]
        assert record.ath_close == other.ath_close
        assert record.existing_arrays == other.existing_arrays
        left = json_ds.payload_for(other)
        right = shard_ds.payload_for(record)
        assert left["bars"] == right["bars"]
        assert left["raw_bins"].keys() == right["raw_bins"].keys()
        for key in left["raw_bins"]:
            assert tuple(left["raw_bins"][key]) == right["raw_bins"][key]
    rng_a = np.random.default_rng(77)
    rng_b = np.random.default_rng(77)
    for _ in range(5):
        assert _snapshot(json_ds.sample(rng_a, decisions=48)) == _snapshot(
            shard_ds.sample(rng_b, decisions=48)
        )


def test_convert_refuses_existing_output_without_overwrite(tmp_path):
    root = make_dataset(tmp_path / "ds")
    shard_dir = tmp_path / "shards"
    convert_to_shards(root, shard_dir, progress_every=0)
    with pytest.raises(FileExistsError):
        convert_to_shards(root, shard_dir, progress_every=0)
    result = convert_to_shards(root, shard_dir, progress_every=0, overwrite=True)
    assert result["tokens"] == 6


def test_shard_detection_and_split_filters(tmp_path):
    root = make_dataset(tmp_path / "ds")
    shard_dir = tmp_path / "shards"
    convert_to_shards(root, shard_dir, progress_every=0)
    train = HardTokenDataset(shard_dir, train=True)
    evaluation = HardTokenDataset(shard_dir, train=False)
    assert len(train.tokens) == 4
    assert len(evaluation.tokens) == 2
    index = load_shard_index(shard_dir)
    assert len(index.records) == 6


def test_truncated_shard_is_rejected(tmp_path):
    root = make_dataset(tmp_path / "ds")
    shard_dir = tmp_path / "shards"
    convert_to_shards(root, shard_dir, progress_every=0)
    bars = shard_dir / "data" / "bars.f64"
    bars.write_bytes(bars.read_bytes()[:-8])
    with pytest.raises(RuntimeError, match="corrompu|tronque"):
        ShardPayloadSource(shard_dir)


# ---------------------------------------------------------------------------
# Integration vec_env / donnees reelles
# ---------------------------------------------------------------------------


def test_local_vec_env_passes_cache_options(tmp_path):
    root = make_dataset(tmp_path / "ds")
    cfg = EnvConfig(decisions=4, ctx=2)
    vec = LocalVecEnv(
        cfg,
        2,
        env_kind="hard",
        dataset_path=str(root),
        cache_entries=1,
        cache_bytes=1024 * 1024,
        index_dir=str(tmp_path / "index"),
    )
    try:
        observations = vec.reset([1, 2])
        assert observations.shape[0] == 2
        actions = np.zeros((2, 4), dtype=np.int64)
        features, rewards, infos = vec.step(actions)
        assert features.shape[0] == 2
        assert len(infos) == 2
        assert vec.dataset is not None
        assert vec.dataset.cache.max_entries == 1
    finally:
        vec.close()
    assert len(vec.dataset.cache) == 0


def test_local_vec_env_uses_index_env(tmp_path, monkeypatch):
    root = make_dataset(tmp_path / "ds")
    monkeypatch.setenv("METEORA_LP_INDEX_DIR", str(tmp_path / "index"))
    cfg = EnvConfig(decisions=2, ctx=2)
    first = LocalVecEnv(cfg, 1, env_kind="hard", dataset_path=str(root), cache_entries=1)
    try:
        assert first.dataset.index_source == "manifest"
    finally:
        first.close()
    second = LocalVecEnv(cfg, 1, env_kind="hard", dataset_path=str(root), cache_entries=1)
    try:
        assert second.dataset.index_source == "index"
    finally:
        second.close()


@pytest.mark.skipif(not (REAL_DATASET / "manifest.json").is_file(), reason="dataset reel absent")
def test_real_selected_dataset(tmp_path):
    train = HardTokenDataset(REAL_DATASET, train=True, index_dir=tmp_path / "index", cache_entries=2)
    evaluation = HardTokenDataset(REAL_DATASET, train=False, index_dir=tmp_path / "index", cache_entries=2)
    assert len(train.tokens) == 66
    assert len(evaluation.tokens) == 49
    assert train.index_source in ("manifest", "index")
    sample = train.sample(np.random.default_rng(0), decisions=288, augment=False)
    assert sample["name"]
    assert len(sample["bars"]) == 288
    assert len(train.cache) <= 2


@pytest.mark.skipif(not (SYNTH_DATASET / "manifest.json").is_file(), reason="dataset synthetique absent")
def test_synthetic_dataset_and_index(tmp_path):
    index_dir = tmp_path / "index"
    started = time.perf_counter()
    train = HardTokenDataset(SYNTH_DATASET, train=True, index_dir=index_dir, cache_entries=2)
    build_seconds = time.perf_counter() - started
    assert len(train.tokens) == 14_246
    assert train.index_source == "manifest"
    assert build_seconds < 30.0
    cached = HardTokenDataset(SYNTH_DATASET, train=True, index_dir=index_dir, cache_entries=2)
    assert cached.index_source == "index"
    assert len(cached.tokens) == 14_246
    sample = cached.sample(np.random.default_rng(1), decisions=32, augment=False)
    assert len(sample["bars"]) == 32
    assert len(cached.cache) <= 2


def test_index_rejects_empty_dataset(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"meta": {}, "tokens": []}), encoding="utf-8")
    index = load_json_index(root, index_dir=None)
    assert index.records == []
    with pytest.raises(RuntimeError, match="dataset vide"):
        HardTokenDataset(root, index_dir=None)
