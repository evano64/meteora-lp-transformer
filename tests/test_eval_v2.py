"""Tests du chargement des checkpoints legacy et v2 par le harness d'evaluation.

Couvre :

- checkpoint legacy sans metadonnees (features 35, tetes 3/5/5/3) ;
- checkpoints v2 factices (features 81 et 84, tetes 3/8/5/3) ;
- erreurs explicites quand les dimensions ou les tetes ne correspondent pas ;
- transmission des flags au `EnvConfig` construit pour chaque fold ;
- baselines sur la table de largeurs v2 ;
- rendu du rapport avec la config et les dimensions du checkpoint ;
- smoke CLI ``--limit 1`` sur un checkpoint existant du depot.
"""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (str(ROOT), str(ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import benchmark_top_tokens as bench  # noqa: E402
import eval_report  # noqa: E402
import evaluate_selected as es  # noqa: E402
from meteora_lp.env import EnvConfig, LPEnv, action_head_sizes, feature_dim  # noqa: E402
from meteora_lp.model import LPTransformer  # noqa: E402

CPU = torch.device("cpu")
MODEL_META = {"d_model": 16, "n_layers": 1, "n_heads": 2, "ff_dim": 32}
V2_ENV_FIELDS = (
    "features_v2",
    "widths_v2",
    "execution_model",
    "execution_failure_probability",
    "execution_slippage_bps",
    "execution_retry_attempts",
    "execution_charge_fee_on_failure",
)


def make_checkpoint(
    tmp_path: pathlib.Path,
    *,
    features_v2: bool = False,
    widths_v2: bool = False,
    execution_model: bool = False,
    metadata: bool = True,
    legacy_env: bool = False,
    n_features: int | None = None,
    head_sizes: tuple[int, ...] | None = None,
    decisions: int = 8,
    ctx: int = 4,
) -> tuple[pathlib.Path, int, tuple[int, ...]]:
    """Ecrit un petit checkpoint reellement chargeable par ``load_checkpoint``."""
    cfg = EnvConfig(
        decisions=decisions,
        ctx=ctx,
        features_v2=features_v2,
        widths_v2=widths_v2,
        execution_model=execution_model,
    )
    true_n = feature_dim(cfg)
    true_heads = action_head_sizes(cfg)
    model = LPTransformer(
        true_n,
        max_len=decisions + 1,
        d_model=MODEL_META["d_model"],
        n_layers=MODEL_META["n_layers"],
        n_heads=MODEL_META["n_heads"],
        ff_dim=MODEL_META["ff_dim"],
        head_sizes=true_heads,
    )
    env_payload = asdict(cfg)
    if legacy_env:
        for field in V2_ENV_FIELDS:
            env_payload.pop(field, None)
    payload: dict = {"model": model.state_dict(), "train": dict(MODEL_META), "env": env_payload}
    if metadata:
        payload.update(
            {
                "n_features": true_n if n_features is None else int(n_features),
                "action_head_sizes": list(true_heads if head_sizes is None else head_sizes),
                "features_v2": features_v2,
                "widths_v2": widths_v2,
                "execution_model": execution_model,
            }
        )
    suffix = f"_{true_n}_{'meta' if metadata else 'legacy'}_{features_v2}_{widths_v2}"
    path = tmp_path / f"ckpt{suffix}.pt"
    torch.save(payload, path)
    return path, true_n, true_heads


def make_bars(count: int = 16) -> list[dict]:
    bars = []
    price = 0.001
    for index in range(count):
        close = price * (1.0 + 0.01 * math.sin(index))
        bars.append(
            {
                "open": price,
                "high": max(price, close) * 1.002,
                "low": min(price, close) * 0.998,
                "close": close,
                "volume": 1_000.0,
            }
        )
        price = close
    return bars


def make_payload() -> dict:
    return {
        "bars": make_bars(16),
        "raw_bins": {str(100 + index): [0, 1_000_000, 1_000_000 << 64] for index in range(20)},
    }


def make_spec(tmp_path: pathlib.Path) -> es.TokenSpec:
    return es.TokenSpec(
        name="T",
        pool="pool",
        split="test",
        file=tmp_path / "token.json",
        fee_rate=0.003,
        lp_share=0.9,
        bin_step=10,
        decimals=6,
        tvl_sol=100.0,
        floor_value=1_000,
        window_start=0,
        window_end=0,
    )


def check_forward(model: LPTransformer, info: es.CheckpointInfo, context: int = 4) -> None:
    """Verifie que le modele accepte exactement la dimension annoncee."""
    tensor = torch.zeros(1, context, info.n_features)
    with torch.inference_mode():
        logits, values = model(tensor)
    assert values.shape == (1, context)
    assert tuple(head.shape[-1] for head in logits) == info.action_head_sizes


def test_legacy_checkpoint_without_metadata(tmp_path):
    path, true_n, true_heads = make_checkpoint(tmp_path, metadata=False, legacy_env=True)
    model, cfg, info = es.load_checkpoint(path, CPU)
    assert true_n == 35
    assert true_heads == (3, 5, 5, 3)
    assert info.n_features == 35
    assert info.feature_dim == 35
    assert info.action_head_sizes == (3, 5, 5, 3)
    assert info.layout == "legacy"
    assert info.features_v2 is False
    assert info.widths_v2 is False
    assert info.execution_model is False
    assert info.n_features_source == "state_dict"
    assert info.head_sizes_source == "state_dict"
    assert info.dimensions_match
    check_forward(model, info)
    env = LPEnv(cfg)
    assert env.n_features == 35
    assert env.action_head_sizes == (3, 5, 5, 3)
    assert env.reset(seed=0).shape == (4, 35)
    # Ancien point d'entree conserve pour les appelants externes.
    alias_model, alias_cfg = es.load_model(path, CPU)
    assert alias_model.n_features == 35
    assert alias_cfg.features_v2 is False


def test_v2_checkpoint_features_only_81(tmp_path):
    path, true_n, true_heads = make_checkpoint(tmp_path, features_v2=True, widths_v2=False)
    model, cfg, info = es.load_checkpoint(path, CPU)
    assert true_n == 81
    assert true_heads == (3, 5, 5, 3)
    assert info.n_features == 81
    assert info.feature_dim == 81
    assert info.action_head_sizes == (3, 5, 5, 3)
    assert info.layout == "features_v2"
    assert info.features_v2 is True
    assert info.widths_v2 is False
    assert info.n_features_source == "metadata"
    check_forward(model, info)
    assert LPEnv(cfg).reset(seed=0).shape == (4, 81)


def test_v2_checkpoint_features_and_widths_84(tmp_path):
    path, true_n, true_heads = make_checkpoint(
        tmp_path, features_v2=True, widths_v2=True, execution_model=True
    )
    model, cfg, info = es.load_checkpoint(path, CPU)
    assert true_n == 84
    assert true_heads == (3, 8, 5, 3)
    assert info.n_features == 84
    assert info.feature_dim == 84
    assert info.action_head_sizes == (3, 8, 5, 3)
    assert info.layout == "features_v2+widths_v2+execution_model"
    assert info.widths_v2 is True
    assert info.execution_model is True
    assert info.width_pcts[0] is None
    assert info.width_pcts[1] == pytest.approx(0.005)
    assert info.dimensions_match
    check_forward(model, info)
    env = LPEnv(cfg)
    assert env.n_features == 84
    assert env.action_head_sizes == (3, 8, 5, 3)
    assert env.width_pcts[0] is None
    assert env.reset(seed=0).shape == (4, 84)


def test_v2_flags_propagate_to_fold_env_bundle(tmp_path):
    """Le `EnvConfig` des folds reprend les flags du checkpoint, pas les defauts."""
    path, _, _ = make_checkpoint(tmp_path, features_v2=True, widths_v2=True)
    _, cfg, info = es.load_checkpoint(path, CPU)
    options = es.EvalOptions(capital_sol=5.0, gas_sol=0.01, context=8, env_template=cfg)
    bundle = es.build_env_bundle(make_spec(tmp_path), make_payload(), 0, 16, options)
    assert bundle.env.cfg.features_v2 is True
    assert bundle.env.cfg.widths_v2 is True
    assert bundle.env.n_features == 84
    assert bundle.env.action_head_sizes == (3, 8, 5, 3)
    assert bundle.env.reset(seed=7).shape == (8, 84)
    # Le template ne doit pas ecraser les champs propres au fold.
    assert bundle.env.cfg.decisions == len(bundle.window)
    assert bundle.env.cfg.p0_sol_fixed == pytest.approx(bundle.p0)


def test_v2_checkpoint_env_only_with_list_tuples(tmp_path):
    """Un checkpoint v2 sans metadonnees racine lit ses flags dans ``env``.

    Les tuples peuvent etre revenus sous forme de listes apres un passage JSON :
    le loader doit les coercer avant de construire ``EnvConfig``.
    """
    path, true_n, true_heads = make_checkpoint(
        tmp_path, features_v2=True, widths_v2=True, metadata=False
    )
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("capital_sol", "tvl_sol", "turnover", "retail_rate", "priority_micro"):
        checkpoint["env"][key] = list(checkpoint["env"][key])
    checkpoint["env"]["existing_bin_arrays"] = list(checkpoint["env"]["existing_bin_arrays"])
    env_only = tmp_path / "env_only.pt"
    torch.save(checkpoint, env_only)

    model, cfg, info = es.load_checkpoint(env_only, CPU)
    assert info.n_features == true_n == 84
    assert info.action_head_sizes == true_heads == (3, 8, 5, 3)
    assert info.features_v2 is True
    assert info.widths_v2 is True
    assert info.flag_sources["features_v2"] == "env"
    assert info.flag_sources["widths_v2"] == "env"
    assert info.n_features_source == "state_dict"
    assert isinstance(cfg.capital_sol, tuple)
    assert isinstance(cfg.existing_bin_arrays, tuple)
    check_forward(model, info)


def test_v2_checkpoint_env_and_top_level_flag_conflict_is_reported(tmp_path):
    """Un desaccord de flag est signale, et la valeur racine reste prioritaire."""
    path, _, _ = make_checkpoint(tmp_path, features_v2=True, widths_v2=False)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["env"]["features_v2"] = False
    conflicted = tmp_path / "flag_conflict.pt"
    torch.save(checkpoint, conflicted)

    _, cfg, info = es.load_checkpoint(conflicted, CPU)
    assert cfg.features_v2 is True
    assert info.features_v2 is True
    assert any("features_v2" in warning for warning in info.warnings)
    assert "features_v2" in es.format_checkpoint_summary(info)


def test_v2_baselines_use_active_width_table():
    cfg = EnvConfig(widths_v2=True)
    env = LPEnv(cfg)
    assert es.nearest_width_index(env.width_pcts, 0.20) == 6
    assert es.nearest_width_index(env.width_pcts, 0.02) == 3
    assert es.nearest_width_index(env.width_pcts, 0.005) == 1
    assert es.width_pct_at(env.width_pcts, 0) is None
    assert es.width_pct_at(env.width_pcts, 6) == pytest.approx(20.0)
    fixed = es._make_baseline("fixed_range_20pct", env)
    assert isinstance(fixed, es.ActiveFixedRange)
    assert fixed.width_index == 6
    random_policy = es._make_baseline("random", env)
    assert isinstance(random_policy, es.ActiveRandom)
    assert random_policy.head_sizes == (3, 8, 5, 3)
    generator = np.random.default_rng(0)
    for _ in range(20):
        action = random_policy.act({}, 0, generator)
        assert 0 <= action[0] < 3
        assert 0 <= action[1] < 8
        assert 0 <= action[2] < 5
        assert 0 <= action[3] < 3

    legacy_env = LPEnv(EnvConfig())
    assert es.nearest_width_index(legacy_env.width_pcts, 0.20) == 3
    assert es._make_baseline("fixed_range_20pct", legacy_env).width_index == 3


def test_v2_model_episode_smoke(tmp_path):
    """Inference v2 bout-en-bout : 84 features, tete largeur a 8, 2 seeds."""
    path, _, _ = make_checkpoint(tmp_path, features_v2=True, widths_v2=True)
    model, cfg, info = es.load_checkpoint(path, CPU)
    bars = make_bars(8)
    path_market = bench.Path(bench.path_from(bars, bars[0]["open"]))
    eval_cfg = replace(
        cfg,
        decisions=len(bars),
        ctx=8,
        market_path=path_market,
        p0_sol_fixed=bars[0]["open"],
        capital_sol_fixed=5.0,
        gas_sol=0.02,
        tvl_sol_fixed=100.0,
        turnover_fixed=5.0,
        retail_rate_fixed=1.0,
        priority_micro_fixed=100_000,
        synthetic_bg=True,
        features_v2=True,
        widths_v2=True,
    )
    bundle = es.EnvBundle(
        env=LPEnv(eval_cfg),
        liquidity=None,
        window=bars,
        p0=bars[0]["open"],
        p_end=bars[-1]["close"],
    )
    options = es.EvalOptions(capital_sol=5.0, gas_sol=0.02, context=8, env_template=eval_cfg)
    traces = es.run_model_group(bundle, make_spec(tmp_path), options, model, CPU, "transformer", [3, 4])
    assert len(traces) == 2
    for trace in traces:
        assert len(trace.equity) == len(bars)
        assert trace.env.n_features == info.n_features
        assert trace.env.action_head_sizes == (3, 8, 5, 3)


def test_dimension_mismatch_is_explicit(tmp_path):
    """Un checkpoint 84 charge avec les flags legacy doit echouer clairement."""
    path, true_n, true_heads = make_checkpoint(tmp_path, features_v2=True, widths_v2=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["features_v2"] = False
    checkpoint["widths_v2"] = False
    checkpoint["env"]["features_v2"] = False
    checkpoint["env"]["widths_v2"] = False
    broken = tmp_path / "broken_flags.pt"
    torch.save(checkpoint, broken)
    with pytest.raises(es.CheckpointError) as excinfo:
        es.load_checkpoint(broken, CPU)
    message = str(excinfo.value)
    assert "dimension d'entree incoherente" in message
    assert str(true_n) in message  # 84 attendu par les tenseurs
    assert "35" in message  # 35 demande par les flags legacy
    assert "features_v2=False" in message


def test_head_mismatch_is_explicit(tmp_path):
    """Une tete 8 declaree mais des tenseurs 5 doit echouer avant chargement."""
    path, _, _ = make_checkpoint(tmp_path, widths_v2=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["action_head_sizes"] = [3, 5, 5, 3]
    broken = tmp_path / "broken_heads.pt"
    torch.save(checkpoint, broken)
    with pytest.raises(es.CheckpointError) as excinfo:
        es.load_checkpoint(broken, CPU)
    message = str(excinfo.value)
    assert "action_head_sizes" in message
    assert "(3, 5, 5, 3)" in message
    assert "(3, 8, 5, 3)" in message


def test_position_embedding_mismatch_is_explicit(tmp_path):
    """Une config decisions incompatible avec les embeddings pos doit échouer."""
    path, _, _ = make_checkpoint(tmp_path, decisions=8)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["env"]["decisions"] = 16
    broken = tmp_path / "broken_positions.pt"
    torch.save(checkpoint, broken)
    with pytest.raises(es.CheckpointError) as excinfo:
        es.load_checkpoint(broken, CPU)
    message = str(excinfo.value)
    assert "embeddings de position" in message
    assert "17" in message


def test_metadata_vs_state_dict_mismatch(tmp_path):
    """Les metadonnees ne peuvent pas mentir sur les tenseurs sauvegardes."""
    path, true_n, _ = make_checkpoint(tmp_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["n_features"] = true_n + 46
    broken = tmp_path / "broken_metadata.pt"
    torch.save(checkpoint, broken)
    with pytest.raises(es.CheckpointError) as excinfo:
        es.load_checkpoint(broken, CPU)
    assert "metadata n_features" in str(excinfo.value)


def test_report_shows_checkpoint_config_and_dimensions(tmp_path):
    path, _, _ = make_checkpoint(tmp_path, features_v2=True, widths_v2=True, execution_model=True)
    _, _, info = es.load_checkpoint(path, CPU)
    meta = {
        "dataset": "runs/selected_dataset",
        "split": "test",
        "checkpoint": "models/fake_v2.pt",
        "checkpoint_sha256": info.sha256,
        "checkpoint_config": info.to_report(),
        "policies": ["transformer", "fixed_range_20pct"],
        "seeds": 1,
        "seed0": 1,
        "segment_days": 1.0,
        "segment_bars": 288,
        "min_segment_bars": 72,
        "capital_sol": 1.0,
        "gas_sol": 0.3,
        "initial_sol": 1.3,
        "fee_mode": "tvl_cap",
        "recenter_bins": True,
        "synthetic_bg": False,
        "device": "cpu",
        "runtime_s": 1.0,
        "n_tokens_ok": 1,
        "n_tokens_skipped": 0,
        "n_episodes": 2,
    }
    episodes = [
        {
            "name": "T",
            "pool": "pool",
            "policy": policy,
            "segment": 0,
            "segment_start_day": 0.0,
            "segment_end_day": 1.0,
            "days": 1.0,
            "final_pnl_pct": 1.0,
            "excess_vs_hodl_pct": 0.5,
            "profitable": True,
        }
        for policy in meta["policies"]
    ]
    report = es.sanitize_for_json(es.build_report(meta, episodes, [{"name": "T", "pool": "pool"}], []))
    markdown = eval_report.render_markdown(report)
    assert "## Configuration du checkpoint" in markdown
    assert "features_v2+widths_v2+execution_model" in markdown
    assert "**84**" in markdown
    assert "(3, 8, 5, 3)" in markdown
    assert "`features_v2=True`" in markdown
    assert "**oui**" in markdown

    comparison = eval_report.render_comparison([report])
    assert "Comparaison" in comparison
    assert "features_v2+widths_v2+execution_model" in comparison
    assert "84" in comparison
    assert "(3, 8, 5, 3)" in comparison

    csv_path = tmp_path / "report_v2.csv"
    eval_report.report_to_csv(report, csv_path)
    header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert header.endswith(
        "checkpoint_layout,checkpoint_n_features,checkpoint_action_head_sizes,features_v2,widths_v2,execution_model"
    )
    body = csv_path.read_text(encoding="utf-8")
    assert "features_v2+widths_v2+execution_model" in body


def test_legacy_report_without_config_is_backward_compatible():
    """Un ancien JSON sans meta.checkpoint_config reste rendu sans erreur."""
    report = {
        "meta": {
            "split": "test",
            "checkpoint": "models/old.pt",
            "policies": ["no_trade"],
            "fee_mode": "range",
        },
        "overall": {"no_trade": {"episodes": 1, "pnl_pct_median": 0.0}},
        "by_pool": [],
        "by_segment": [],
        "errors": [],
    }
    markdown = eval_report.render_markdown(report)
    assert "## Configuration du checkpoint" in markdown
    assert "Rapport antérieur" in markdown
    assert "No-trade 50/50" in markdown


def test_cli_check_config_without_dataset(tmp_path):
    """--check-config affiche la config et ne dépend pas du dataset."""
    path, _, _ = make_checkpoint(tmp_path, features_v2=True, widths_v2=True)
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "evaluate_selected.py"),
            "--checkpoint",
            str(path),
            "--check-config",
            "--dataset",
            str(tmp_path / "does_not_exist"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    stdout = completed.stdout
    assert "layout" in stdout
    assert "features_v2+widths_v2" in stdout
    assert "n_features      : 84" in stdout
    assert "(3, 8, 5, 3)" in stdout


@pytest.mark.skipif(
    not (ROOT / "models" / "grand_generaliste.pt").exists()
    or not (ROOT / "runs" / "selected_dataset" / "manifest.json").exists(),
    reason="checkpoint legacy ou dataset absent",
)
def test_cli_smoke_limit1_legacy(tmp_path):
    """Smoke CLI sur un checkpoint reel : 1 token, 1 seed, 1 politique."""
    out = tmp_path / "smoke_legacy.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate_selected.py"),
        "--checkpoint",
        str(ROOT / "models" / "grand_generaliste.pt"),
        "--limit",
        "1",
        "--seeds",
        "1",
        "--segment-days",
        "1",
        "--policies",
        "transformer",
        "--no-markdown",
        "--out",
        str(out),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(out.read_text(encoding="utf-8"))
    config = payload["meta"]["checkpoint_config"]
    assert config["layout"] == "legacy"
    assert config["n_features"] == 35
    assert config["feature_dim"] == 35
    assert config["action_head_sizes"] == [3, 5, 5, 3]
    assert config["features_v2"] is False
    assert payload["overall"]["transformer"]["episodes"] >= 1
    assert payload["meta"]["n_errors"] == 0
