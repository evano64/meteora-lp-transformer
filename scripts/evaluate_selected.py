"""Évaluation walk-forward robuste sur le split `test` de runs/selected_dataset.

Le harness corrige les fragilités du benchmark initial :

  - évalue **uniquement** les tokens du split `test` du manifest ;
  - découpe la fenêtre de chaque token en folds temporels (walk-forward) ;
  - 3 seeds par token/fold, agrégats médiane/moyenne/percentiles ;
  - métriques de risque : drawdown, temps sous l'eau, temps de breakeven ;
  - décomposition comptable frais / coûts / IL / excès vs HODL ;
  - baselines HODL 100% token, no-trade 50/50, fixed range 20%, periodic 1h, random ;
  - sortie JSON complète + Markdown lisible + CSV optionnel.

Hypothèses principales :
  - les bougies sont des barres 5 min post-ATH du dataset sélectionné ;
  - la liquidité concurrente est le snapshot on-chain du dataset, recentré au
    prix de début de fold (``--no-recenter-bins`` pour désactiver) ;
  - les frais sont le modèle "champ moyen" de benchmark_top_tokens.py :
    volume réel × fee rate × part LP × part agent × overlap du range. Par
    défaut (tvl_cap), la part agent est bornée par capital/(TVL+capital) ;
    --fee-mode range reproduit le modèle historique (borne haute) ;
  - le capital est réinitialisé à chaque fold (folds indépendants, pas de compounding).

Checkpoints legacy et v2 :
  - un checkpoint legacy (``env`` sans flags v2, pas de ``n_features``) est
    chargé avec 35 features et les têtes ``(3, 5, 5, 3)`` ; les dimensions sont
    déduites de ``in_proj`` et ``heads.N`` ;
  - un checkpoint v2 lit ``env``, ``n_features`` et ``action_head_sizes``,
    propage ``features_v2`` / ``widths_v2`` / ``execution_model`` au config de
    chaque fold et valide ``n_features == feature_dim(EnvConfig)`` avant de
    charger les poids ;
  - une incohérence de dimension ou de tête lève une ``CheckpointError``
    explicite (code retour 2), jamais une évaluation silencieusement fausse.

Exemples :
    # valider un checkpoint sans lancer d'évaluation
    python scripts/evaluate_selected.py --checkpoint models/grand_generaliste.pt --check-config

    # smoke test rapide sur un token, un seed, folds journaliers
    python scripts/evaluate_selected.py --checkpoint models/grand_generaliste.pt \
        --limit 1 --seeds 1 --segment-days 1 --out runs_agent/smoke.json

    # smoke test d'un checkpoint v2
    python scripts/evaluate_selected.py --checkpoint runs_agent/lp_v6_full_v2/latest.pt \
        --limit 1 --seeds 1 --segment-days 1 --out runs_agent/smoke_v2.json

    # évaluation complète du split test (34 tokens, 3 seeds, folds de 5 jours)
    python scripts/evaluate_selected.py --checkpoint models/grand_generaliste.pt \
        --seeds 3 --segment-days 5 --out runs_agent/eval_generaliste.json

    # baselines seules, sans checkpoint
    python scripts/evaluate_selected.py --limit 5 --out runs_agent/baselines.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field, fields, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for _path in (str(ROOT), str(SCRIPTS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import benchmark_top_tokens as bench  # noqa: E402
import eval_report  # noqa: E402
from meteora_lp import baselines  # noqa: E402
from meteora_lp.chain import BIN_ARRAY_RENT, POSITION_RENT  # noqa: E402
from meteora_lp.dlmm.pool import PoolParams  # noqa: E402
from meteora_lp.env import (  # noqa: E402
    ACTION_TYPES,
    SIDE_FRACTIONS,
    EnvConfig,
    LPEnv,
    action_head_sizes,
    bin_of_price,
    feature_dim,
    width_pcts as env_width_pcts,
)
from meteora_lp.model import LPTransformer  # noqa: E402
from meteora_lp.ppo import device_of  # noqa: E402
from replay_meanfield import PoolLiquidity  # noqa: E402

REPOSITION = ACTION_TYPES.index("reposition")
BARS_PER_DAY = bench.BARS_PER_DAY
MINUTES_PER_BAR = 5
# 0.2 SOL ne couvre pas toujours le loyer d'une position 20% (2 BinArray).
MIN_BASELINE_GAS_SOL = 0.3
BASELINE_POLICIES = ("hodl_token", "no_trade", "fixed_range_20pct", "periodic_1h", "random")
ANALYTIC_POLICIES = {"hodl_token", "no_trade"}
# Champs de `EnvConfig` qui sont des tuples dans le dataclass mais peuvent etre
# des listes apres un passage JSON.
_TUPLE_ENV_FIELDS: dict[str, type] = {
    "bg_refresh_minutes": int,
    "capital_sol": float,
    "tvl_sol": float,
    "turnover": float,
    "retail_rate": float,
    "priority_micro": float,
}
_HEAD_KEY = re.compile(r"^heads\.(\d+)\.weight$")
_FLAG_NAMES = ("features_v2", "widths_v2", "execution_model")


class CheckpointError(ValueError):
    """Checkpoint illisible, incomplet ou incompatible avec les dimensions."""


@dataclass(frozen=True)
class CheckpointInfo:
    """Metadonnees necessaires pour recharger un checkpoint sans ambiguite.

    Les checkpoints legacy n'ont ni ``n_features`` ni ``action_head_sizes`` :
    les valeurs sont alors deduites des tenseurs (``in_proj`` et ``heads.N``)
    et les flags v2 valent ``False``.
    """

    path: pathlib.Path
    sha256: str
    n_features: int
    action_head_sizes: tuple[int, ...]
    features_v2: bool
    widths_v2: bool
    execution_model: bool
    feature_dim: int
    width_pcts: tuple[float | None, ...]
    env_config: EnvConfig
    train: dict[str, Any]
    n_features_source: str
    head_sizes_source: str
    flag_sources: dict[str, str] = field(default_factory=dict)
    unknown_env_fields: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def layout(self) -> str:
        """Etiquette courte du layout : legacy ou combinaison de flags v2."""
        enabled = [name for name in _FLAG_NAMES if getattr(self, name)]
        return "+".join(enabled) if enabled else "legacy"

    @property
    def dimensions_match(self) -> bool:
        """Vrai si la dimension et les tetes deduites de la config concordent."""
        return (
            self.feature_dim == self.n_features
            and tuple(action_head_sizes(self.env_config)) == tuple(self.action_head_sizes)
        )

    def to_report(self) -> dict[str, Any]:
        """Representation JSON stable pour le rapport d'evaluation."""
        train_keys = ("d_model", "n_layers", "n_heads", "ff_dim")
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "layout": self.layout,
            "n_features": int(self.n_features),
            "feature_dim": int(self.feature_dim),
            "dimensions_match": bool(self.dimensions_match),
            "action_head_sizes": [int(size) for size in self.action_head_sizes],
            "width_pcts": [None if pct is None else float(pct) for pct in self.width_pcts],
            "features_v2": bool(self.features_v2),
            "widths_v2": bool(self.widths_v2),
            "execution_model": bool(self.execution_model),
            "n_features_source": self.n_features_source,
            "head_sizes_source": self.head_sizes_source,
            "flag_sources": dict(self.flag_sources),
            "unknown_env_fields": list(self.unknown_env_fields),
            "warnings": list(self.warnings),
            "decisions": int(self.env_config.decisions),
            "ctx": int(self.env_config.ctx),
            "minutes_per_decision": int(self.env_config.minutes_per_decision),
            "reward_mode": self.env_config.reward_mode,
            "breakeven_basis": self.env_config.breakeven_basis,
            "execution_failure_probability": float(self.env_config.execution_failure_probability),
            "execution_slippage_bps": float(self.env_config.execution_slippage_bps),
            "execution_retry_attempts": int(self.env_config.execution_retry_attempts),
            **{key: self.train.get(key) for key in train_keys},
        }


def _env_payload_from_checkpoint(checkpoint: Mapping[str, Any], path: pathlib.Path) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Filtre la config ``env`` du checkpoint sur les champs connus de ``EnvConfig``."""
    payload = checkpoint.get("env") or {}
    if not isinstance(payload, Mapping):
        raise CheckpointError(f"{path}: clé 'env' invalide ({type(payload).__name__}), dict attendu")
    known = {item.name for item in fields(EnvConfig)}
    data: dict[str, Any] = {}
    unknown: list[str] = []
    for key, value in payload.items():
        if key not in known:
            unknown.append(str(key))
            continue
        data[key] = value
    for key, cast in _TUPLE_ENV_FIELDS.items():
        if key in data and data[key] is not None:
            try:
                data[key] = tuple(cast(item) for item in data[key])
            except (TypeError, ValueError) as error:
                raise CheckpointError(f"{path}: champ env '{key}' invalide: {error!r}") from error
    if data.get("existing_bin_arrays") is not None:
        try:
            data["existing_bin_arrays"] = tuple(int(item) for item in data["existing_bin_arrays"])
        except (TypeError, ValueError) as error:
            raise CheckpointError(f"{path}: champ env 'existing_bin_arrays' invalide: {error!r}") from error
    return data, tuple(sorted(unknown))


def _resolve_flag(
    checkpoint: Mapping[str, Any],
    env_payload: Mapping[str, Any],
    name: str,
) -> tuple[bool, str]:
    """Lit un flag v2 depuis le checkpoint, avec repli sur ``env`` puis défaut legacy."""
    if checkpoint.get(name) is not None:
        return bool(checkpoint[name]), "checkpoint"
    if env_payload.get(name) is not None:
        return bool(env_payload[name]), "env"
    return False, "legacy"


def _state_dict_shapes(state: Mapping[str, Any], path: pathlib.Path) -> tuple[int, tuple[int, ...]]:
    """Deduit la dimension d'entree et les tailles de tetes depuis le state_dict."""
    in_proj = state.get("in_proj.weight")
    if not torch.is_tensor(in_proj) or in_proj.ndim != 2:
        raise CheckpointError(f"{path}: 'model.in_proj.weight' absent ou invalide")
    heads: list[tuple[int, int]] = []
    for key, tensor in state.items():
        match = _HEAD_KEY.match(str(key))
        if match and torch.is_tensor(tensor) and tensor.ndim == 2:
            heads.append((int(match.group(1)), int(tensor.shape[0])))
    if not heads:
        raise CheckpointError(f"{path}: aucune tête 'heads.N.weight' dans le state_dict")
    heads.sort()
    return int(in_proj.shape[1]), tuple(size for _, size in heads)


def load_checkpoint(path: pathlib.Path, device: torch.device) -> tuple[LPTransformer, EnvConfig, CheckpointInfo]:
    """Charge un checkpoint legacy ou v2 avec ses flags et ses dimensions exactes.

    Ordre de resolution :

    1. ``checkpoint["env"]`` fournit la configuration complete ;
    2. les flags ``features_v2`` / ``widths_v2`` / ``execution_model`` sont lus
       au niveau racine, sinon dans ``env``, sinon ``False`` (legacy) ;
    3. ``n_features`` et ``action_head_sizes`` viennent des metadonnees si
       presentes, sinon des tenseurs ``in_proj`` / ``heads.N`` ;
    4. la dimension et les tetes sont **validees** contre
       ``feature_dim(EnvConfig)`` et ``action_head_sizes(EnvConfig)`` avant le
       chargement des poids.

    Toute incoherence leve ``CheckpointError`` avec un message explicite plutot
    que de charger un modele aux mauvaises dimensions.

    Le checkpoint est lu avec ``weights_only=False`` car il contient la config
    ``env`` et les metadonnees : ne charger que des fichiers de confiance.
    """
    path = pathlib.Path(path)
    if not path.exists():
        raise CheckpointError(f"checkpoint introuvable: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:  # noqa: BLE001 - message utilisateur
        raise CheckpointError(f"{path}: lecture torch.load impossible: {error!r}") from error
    if not isinstance(checkpoint, Mapping):
        raise CheckpointError(f"{path}: le checkpoint doit etre un dict, recu {type(checkpoint).__name__}")
    state = checkpoint.get("model")
    if not isinstance(state, Mapping) or not state:
        raise CheckpointError(f"{path}: clé 'model' absente ou vide")

    env_payload, unknown_env = _env_payload_from_checkpoint(checkpoint, path)
    flags: dict[str, bool] = {}
    flag_sources: dict[str, str] = {}
    warnings: list[str] = []
    for name in _FLAG_NAMES:
        flags[name], source = _resolve_flag(checkpoint, env_payload, name)
        flag_sources[name] = source
        if source == "checkpoint" and name in env_payload and bool(env_payload[name]) != flags[name]:
            warnings.append(
                f"flag '{name}' contradictoire entre checkpoint ({flags[name]}) "
                f"et env ({bool(env_payload[name])}); la valeur checkpoint est retenue"
            )
    try:
        env_config = EnvConfig(**env_payload)
    except (TypeError, ValueError) as error:
        raise CheckpointError(f"{path}: EnvConfig invalide: {error!r}") from error
    env_config = replace(
        env_config,
        features_v2=flags["features_v2"],
        widths_v2=flags["widths_v2"],
        execution_model=flags["execution_model"],
    )

    state_n, state_heads = _state_dict_shapes(state, path)
    meta_n = checkpoint.get("n_features")
    if meta_n is None:
        n_features, n_source = state_n, "state_dict"
    else:
        try:
            n_features = int(meta_n)
        except (TypeError, ValueError) as error:
            raise CheckpointError(f"{path}: 'n_features' invalide: {meta_n!r}") from error
        n_source = "metadata"
        if n_features != state_n:
            raise CheckpointError(
                f"{path}: metadata n_features={n_features} mais in_proj attend {state_n} colonnes "
                "(checkpoint corrompu ou edite a la main)"
            )
    meta_heads = checkpoint.get("action_head_sizes")
    if meta_heads is None:
        head_sizes, head_source = state_heads, "state_dict"
    else:
        try:
            head_sizes = tuple(int(size) for size in meta_heads)
        except (TypeError, ValueError) as error:
            raise CheckpointError(f"{path}: 'action_head_sizes' invalide: {meta_heads!r}") from error
        head_source = "metadata"
        if head_sizes != state_heads:
            raise CheckpointError(
                f"{path}: metadata action_head_sizes={head_sizes} mais le state_dict contient {state_heads} "
                "(checkpoint corrompu ou edite a la main)"
            )

    expected_n = feature_dim(env_config)
    expected_heads = action_head_sizes(env_config)
    layout = (
        f"EnvConfig(features_v2={env_config.features_v2}, widths_v2={env_config.widths_v2}, "
        f"execution_model={env_config.execution_model})"
    )
    if expected_n != n_features:
        raise CheckpointError(
            f"{path}: dimension d'entree incoherente — le checkpoint attend n_features={n_features} "
            f"(source: {n_source}), mais {layout} demande {expected_n} colonnes. "
            "Verifier les flags features_v2/widths_v2 ou le checkpoint."
        )
    if len(head_sizes) != len(expected_heads) or tuple(head_sizes) != tuple(expected_heads):
        raise CheckpointError(
            f"{path}: tetes d'action incoherentes — le checkpoint attend {head_sizes} "
            f"(source: {head_source}), mais {layout} demande {tuple(expected_heads)}. "
            "Verifier le flag widths_v2 ou le checkpoint."
        )
    pos = state.get("pos")
    expected_positions = int(env_config.decisions) + 1
    if torch.is_tensor(pos) and (pos.ndim != 3 or int(pos.shape[1]) != expected_positions):
        raise CheckpointError(
            f"{path}: embeddings de position incoherents — le state_dict contient "
            f"{tuple(pos.shape)}, mais env.decisions={env_config.decisions} demande "
            f"{expected_positions} positions. Le checkpoint vient probablement d'une autre "
            "valeur de --decisions (ou d'un autre env)."
        )

    train = checkpoint.get("train") or {}
    if not isinstance(train, Mapping):
        raise CheckpointError(f"{path}: clé 'train' invalide")
    missing = [key for key in ("d_model", "n_layers", "n_heads") if key not in train]
    if missing:
        raise CheckpointError(f"{path}: metadata d'entrainement manquantes: {missing}")
    train_meta = dict(train)
    train_meta["ff_dim"] = int(train.get("ff_dim", 512))
    try:
        model = LPTransformer(
            n_features,
            max_len=int(env_config.decisions) + 1,
            d_model=int(train_meta["d_model"]),
            n_layers=int(train_meta["n_layers"]),
            n_heads=int(train_meta["n_heads"]),
            ff_dim=int(train_meta["ff_dim"]),
            head_sizes=tuple(head_sizes),
        ).to(device)
        model.load_state_dict(state)
    except (RuntimeError, ValueError) as error:
        raise CheckpointError(
            f"{path}: chargement des poids impossible avec n_features={n_features} et "
            f"action_head_sizes={tuple(head_sizes)}: {error}"
        ) from error
    model.eval()

    info = CheckpointInfo(
        path=path,
        sha256=_file_sha256(path),
        n_features=n_features,
        action_head_sizes=tuple(head_sizes),
        features_v2=bool(env_config.features_v2),
        widths_v2=bool(env_config.widths_v2),
        execution_model=bool(env_config.execution_model),
        feature_dim=expected_n,
        width_pcts=tuple(env_width_pcts(env_config)),
        env_config=env_config,
        train=train_meta,
        n_features_source=n_source,
        head_sizes_source=head_source,
        flag_sources=flag_sources,
        unknown_env_fields=unknown_env,
        warnings=tuple(warnings),
    )
    return model, env_config, info


def load_model(path: pathlib.Path, device: torch.device) -> tuple[LPTransformer, EnvConfig]:
    """Alias rétrocompatible de :func:`load_checkpoint` (modèle + ``EnvConfig``).

    L'ancien module réexportait ``evaluate.load_model``. Ce nom est conservé
    pour les appelants externes, mais il sait désormais charger le legacy et le
    v2 ; utiliser ``load_checkpoint`` quand la config et les dimensions doivent
    être auditées.
    """
    model, env_config, _ = load_checkpoint(path, device)
    return model, env_config


def format_checkpoint_summary(info: CheckpointInfo) -> str:
    """Resume texte de la config d'un checkpoint (logs et diagnostic)."""
    heads = ", ".join(str(size) for size in info.action_head_sizes)
    widths = ", ".join("1 bin" if pct is None else f"{100 * pct:g} %" for pct in info.width_pcts)
    lines = [
        f"checkpoint      : {info.path}",
        f"layout          : {info.layout}",
        f"n_features      : {info.n_features} (attendu {info.feature_dim}, source {info.n_features_source})",
        f"tetes d'action  : ({heads}) (source {info.head_sizes_source})",
        f"largeurs        : {widths}",
        f"features_v2     : {info.features_v2} (source {info.flag_sources.get('features_v2', '?')})",
        f"widths_v2       : {info.widths_v2} (source {info.flag_sources.get('widths_v2', '?')})",
        f"execution_model : {info.execution_model} (source {info.flag_sources.get('execution_model', '?')})",
        f"modele          : d_model={info.train.get('d_model')} n_layers={info.train.get('n_layers')} "
        f"n_heads={info.train.get('n_heads')} ff_dim={info.train.get('ff_dim')}",
    ]
    for warning in info.warnings:
        lines.append(f"attention       : {warning}")
    if info.unknown_env_fields:
        lines.append(f"champs env ignores: {', '.join(info.unknown_env_fields)}")
    return "\n".join(lines)


@dataclass(frozen=True)
class EvalOptions:
    """Paramètres d'exécution partagés par les épisodes d'un même run."""

    capital_sol: float = 10.0
    gas_sol: float = MIN_BASELINE_GAS_SOL
    priority_micro: int = 100_000
    fee_mode: str = "tvl_cap"
    fee_order: str = "high_first"
    recenter_bins: bool = True
    synthetic_bg: bool = False
    context: int = 64
    minutes_per_decision: int = MINUTES_PER_BAR
    env_template: EnvConfig | None = None
    """Config du checkpoint : flags v2, execution et reward a conserver."""


@dataclass(frozen=True)
class TokenSpec:
    """Métadonnées d'un token du manifest, indépendantes des bougies."""

    name: str
    pool: str
    split: str
    file: pathlib.Path
    fee_rate: float
    lp_share: float
    bin_step: int
    decimals: int
    tvl_sol: float
    floor_value: int
    window_start: int
    window_end: int

    @classmethod
    def from_entry(cls, dataset_dir: pathlib.Path, entry: Mapping[str, Any]) -> "TokenSpec":
        """Construit et valide les métadonnées depuis une entrée de manifest."""
        pool = str(entry.get("pool") or "").strip()
        name = str(entry.get("name") or pool or "?").strip()
        if not pool:
            raise ValueError("entrée de manifest sans adresse de pool")
        relative = entry.get("file") or f"tokens/{pool}.json"
        path = pathlib.Path(str(relative))
        if not path.is_absolute():
            path = dataset_dir / path
        fee_rate = float(entry.get("fee_rate") or entry.get("fee_rate_hint") or 0.0)
        if not math.isfinite(fee_rate) or fee_rate < 0:
            fee_rate = 0.0
        lp_share = float(entry.get("lp_share") or 0.9)
        if not math.isfinite(lp_share):
            lp_share = 0.9
        lp_share = min(1.0, max(0.0, lp_share))
        bin_step = int(entry.get("bin_step") or 1)
        decimals = int(entry.get("decimals") or 6)
        if bin_step <= 0:
            raise ValueError(f"{name}: bin_step invalide ({bin_step})")
        if not 0 <= decimals <= 18:
            raise ValueError(f"{name}: decimals invalide ({decimals})")
        tvl_sol = float(entry.get("tvl_sol") or 0.0)
        if not math.isfinite(tvl_sol) or tvl_sol < 0:
            tvl_sol = 0.0
        floor_value = int(entry.get("floor_value") or 0)
        return cls(
            name=name,
            pool=pool,
            split=str(entry.get("split") or "?"),
            file=path,
            fee_rate=fee_rate,
            lp_share=lp_share,
            bin_step=bin_step,
            decimals=decimals,
            tvl_sol=tvl_sol,
            floor_value=floor_value,
            window_start=int(entry.get("window_start") or 0),
            window_end=int(entry.get("window_end") or 0),
        )


@dataclass(frozen=True)
class EpisodeContext:
    """Identité d'un épisode (token, fold, politique, seed)."""

    name: str
    pool: str
    policy: str
    seed: int
    segment: int
    segment_start_day: float
    segment_end_day: float
    days: float
    p0: float
    p_end: float


@dataclass
class Trace:
    """Trace d'un épisode dans l'environnement LP."""

    env: LPEnv
    equity: list[float] = field(default_factory=list)
    in_range: list[bool] = field(default_factory=list)
    has_position: list[bool] = field(default_factory=list)
    fees_external_sol: float = 0.0
    requested_width_pct: float | None = None
    effective_width_pct: float | None = None
    effective_width_bins: int | None = None


@dataclass(frozen=True)
class EnvBundle:
    """Environnement et liquidité construits pour un fold."""

    env: LPEnv
    liquidity: PoolLiquidity | None
    window: list[dict[str, Any]]
    p0: float
    p_end: float


def split_segments(bars: Sequence[Any], segment_bars: int, min_bars: int) -> list[tuple[int, int]]:
    """Découpe ``bars`` en folds ``[start, end)`` de ``segment_bars``.

    Le dernier fold trop court est fusionné avec le précédent ; une fenêtre
    entière plus courte que ``min_bars`` ne produit aucun fold.
    """
    if segment_bars <= 0:
        raise ValueError("segment_bars doit être > 0")
    if min_bars <= 0:
        raise ValueError("min_bars doit être > 0")
    total = len(bars)
    if total < min_bars:
        return []
    segments: list[tuple[int, int]] = []
    for start in range(0, total, segment_bars):
        end = min(start + segment_bars, total)
        if end - start >= min_bars:
            segments.append((start, end))
        elif segments:
            previous_start, _ = segments[-1]
            segments[-1] = (previous_start, end)
    return segments


def recenter_bins(
    raw_bins: Mapping[str, Sequence[int]],
    bin_step: int,
    decimals: int,
    p0: float,
    snapshot_price: float,
) -> dict[str, Sequence[int]]:
    """Décale les bins du snapshot pour les centrer sur le prix de début de fold.

    Le snapshot on-chain est pris à la fin de la fenêtre du dataset ; on estime
    son bin actif avec le dernier close puis on translate tous les identifiants
    de bins de ``start_bin - snapshot_bin``. La forme de la liquidité autour du
    prix est conservée, sa position historique est approximée.
    """
    if not raw_bins:
        return {}
    if p0 <= 0 or snapshot_price <= 0:
        return {str(key): list(value) for key, value in raw_bins.items()}
    factor = 10.0 ** (9 - decimals)
    start_bin = bin_of_price(p0 * factor, bin_step)
    snapshot_bin = bin_of_price(snapshot_price * factor, bin_step)
    shift = start_bin - snapshot_bin
    return {str(int(key) + shift): list(value) for key, value in raw_bins.items()}


def load_manifest(path: pathlib.Path) -> dict[str, Any]:
    """Charge et valide un manifest de dataset."""
    if not path.exists():
        raise FileNotFoundError(f"manifest introuvable: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("tokens"), list):
        raise ValueError(f"{path}: manifest invalide (clé 'tokens' manquante)")
    return payload


def select_token_entries(
    manifest: Mapping[str, Any],
    split: str,
    limit: int | None = None,
    token_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Sélectionne les entrées du split demandé, triées par nom puis pool.

    ``token_filter`` accepte une liste séparée par des virgules ; un token est
    retenu si l'un des fragments apparaît dans son nom ou son adresse.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"split inconnu: {split}")
    entries = [dict(entry) for entry in manifest.get("tokens", []) if isinstance(entry, Mapping)]
    entries = [entry for entry in entries if str(entry.get("split")) == split]
    if token_filter:
        needles = [part.strip().lower() for part in token_filter.split(",") if part.strip()]
        if needles:
            entries = [
                entry
                for entry in entries
                if any(
                    needle in str(entry.get("name", "")).lower() or needle in str(entry.get("pool", "")).lower()
                    for needle in needles
                )
            ]
    entries.sort(key=lambda entry: (str(entry.get("name", "")).lower(), str(entry.get("pool", ""))))
    if limit is not None:
        entries = entries[:limit]
    return entries


def load_token_payload(path: pathlib.Path) -> dict[str, Any]:
    """Charge un fichier token et valide ``bars`` / ``raw_bins``."""
    if not path.exists():
        raise FileNotFoundError(f"fichier token introuvable: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: le token doit être un objet JSON")
    bars = payload.get("bars")
    raw_bins = payload.get("raw_bins")
    if not isinstance(bars, list) or not bars:
        raise ValueError(f"{path}: 'bars' vide ou absent")
    if not isinstance(raw_bins, dict) or not raw_bins:
        raise ValueError(f"{path}: 'raw_bins' vide ou absent")
    for index, bar in enumerate(bars):
        if not isinstance(bar, Mapping):
            raise ValueError(f"{path}: bougie {index} invalide")
        for key in ("open", "high", "low", "close", "volume"):
            if key not in bar:
                raise ValueError(f"{path}: bougie {index} sans '{key}'")
        if not math.isfinite(float(bar["close"])) or float(bar["close"]) <= 0:
            raise ValueError(f"{path}: close non positif à la bougie {index}")
    return payload


def build_env_bundle(
    spec: TokenSpec,
    payload: Mapping[str, Any],
    start: int,
    end: int,
    options: EvalOptions,
) -> EnvBundle:
    """Construit l'environnement LP et la liquidité concurrente pour un fold."""
    all_bars = payload["bars"]
    bars = list(all_bars[start:end])
    if len(bars) < 2:
        raise ValueError(f"{spec.name}: fold trop court ({len(bars)} bougies)")
    p0 = float(bars[0]["open"])
    if p0 <= 0:
        p0 = float(bars[0]["close"])
    if p0 <= 0 or not math.isfinite(p0):
        raise ValueError(f"{spec.name}: prix de départ invalide ({p0})")
    p_end = float(bars[-1]["close"])
    snapshot_price = float(all_bars[-1]["close"])
    raw_bins = payload["raw_bins"]
    if options.recenter_bins:
        bins = recenter_bins(raw_bins, spec.bin_step, spec.decimals, p0, snapshot_price)
    else:
        bins = {str(key): list(value) for key, value in raw_bins.items()}

    factor = 10.0 ** (9 - spec.decimals)
    start_bin = bin_of_price(p0 * factor, spec.bin_step)
    real_bins = bench.rebalance_bins(bins, spec.bin_step, start_bin)
    if not real_bins:
        raise ValueError(f"{spec.name}: aucun bin exploitable après rebalance")

    values = [int(value[2]) >> 64 for value in bins.values() if len(value) >= 3 and (int(value[2]) >> 64) > 0]
    if not values:
        raise ValueError(f"{spec.name}: liquidité nulle dans le snapshot")
    total_value = sum(values)
    floor_value = spec.floor_value if spec.floor_value > 0 else int(total_value / len(values))
    tvl_sol = spec.tvl_sol if spec.tvl_sol > 0 else total_value / 1_000_000_000
    liquidity = PoolLiquidity(bins, floor_value=floor_value)

    path = bench.Path(bench.path_from(bars, p0))
    params = PoolParams(
        bin_step=spec.bin_step,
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
    observed_volume = np.array(
        [float(bar.get("volume", 0.0)) / bench.SOL_PRICE for bar in bars],
        dtype=np.float64,
    )
    observed_volume = np.nan_to_num(observed_volume, nan=0.0, posinf=0.0, neginf=0.0)
    template = options.env_template if options.env_template is not None else EnvConfig()
    config = replace(
        template,
        decisions=len(bars),
        minutes_per_decision=options.minutes_per_decision,
        ctx=options.context,
        market_path=path,
        pool_params_override=params,
        tvl_sol_fixed=float(tvl_sol),
        turnover_fixed=0.0,
        capital_sol_fixed=float(options.capital_sol),
        p0_sol_fixed=p0,
        retail_rate_fixed=0.01,
        priority_micro_fixed=int(options.priority_micro),
        existing_bin_arrays=tuple(sorted({int(key) // 70 for key in bins})),
        real_bins=real_bins,
        synthetic_bg=bool(options.synthetic_bg),
        observed_fee_rate=float(spec.fee_rate),
        observed_volume_sol=observed_volume,
        observed_swaps=None,
        gas_sol=float(options.gas_sol),
        token_decimals=int(spec.decimals),
        mirror=False,
    )
    return EnvBundle(env=LPEnv(config), liquidity=liquidity, window=bars, p0=p0, p_end=p_end)


def fee_share_cap(capital_sol: float, tvl_sol: float) -> float:
    """Part maximale des frais du pool, bornée par la part de TVL de l'agent.

    Le snapshot statique a tendance à surestimer la part de l'agent dans son
    range (les autres LP se repositionnent et comblent les trous). Borner par
    ``capital / (tvl + capital)`` donne une hypothèse conservatrice, proche de
    la part de TVL réelle.
    """
    if tvl_sol <= 0 or capital_sol <= 0:
        return 1.0
    return min(1.0, float(capital_sol) / (float(tvl_sol) + float(capital_sol)))


def fee_for_bar_capped(
    env: LPEnv,
    liquidity: PoolLiquidity,
    bar: Mapping[str, Any],
    spec: TokenSpec,
    options: EvalOptions,
) -> int:
    """Frais de la bougie avec part agent bornée par la part de TVL.

    Même formule de champ moyen que ``benchmark_top_tokens.fee_for_bar``, mais
    ``share = min(share_range, capital / (tvl + capital))``.
    """
    position = env.position
    if position is None:
        return 0
    bounds = bench.position_price_bounds(env, spec.bin_step)
    if bounds is None:
        return 0
    raw_factor = 10.0 ** (9 - spec.decimals)
    low = float(bar["low"]) * raw_factor
    high = float(bar["high"]) * raw_factor
    close = float(bar["close"]) * raw_factor
    if high <= 0 or close <= 0:
        return 0
    if high - low <= 1e-18:
        overlap = 1.0 if bounds[0] <= close <= bounds[1] else 0.0
    else:
        overlap = max(0.0, min(high, bounds[1]) - max(low, bounds[0])) / (high - low)
        overlap = min(1.0, overlap)
    if overlap <= 0:
        return 0
    amount_x, amount_y = position.amounts(env.pool)
    agent_value = amount_x * close + amount_y
    if agent_value <= 0:
        return 0
    real_value = liquidity.range_value(position.lower_bin_id, position.upper_bin_id)
    share = agent_value / (real_value + agent_value)
    share = min(share, fee_share_cap(options.capital_sol, spec.tvl_sol))
    fee_sol = (
        (float(bar.get("volume", 0.0)) / bench.SOL_PRICE)
        * spec.fee_rate
        * spec.lp_share
        * share
        * overlap
    )
    return int(fee_sol * 1_000_000_000)


def compute_fee(
    env: LPEnv,
    liquidity: PoolLiquidity | None,
    bar: Mapping[str, Any],
    spec: TokenSpec | None,
    options: EvalOptions,
) -> int:
    """Frais externes de la bougie attribués à la position courante."""
    if liquidity is None or spec is None or spec.fee_rate <= 0:
        return 0
    if options.fee_mode == "perbin":
        return bench.per_bin_fee_for_bar(
            env,
            liquidity,
            bar,
            spec.bin_step,
            spec.decimals,
            spec.fee_rate,
            spec.lp_share,
            options.fee_order,
        )
    if options.fee_mode == "tvl_cap":
        return fee_for_bar_capped(env, liquidity, bar, spec, options)
    return bench.fee_for_bar(
        env,
        liquidity,
        bar,
        spec.bin_step,
        spec.decimals,
        spec.fee_rate,
        spec.lp_share,
    )


def choose_actions(
    logits: Sequence[torch.Tensor],
    sample: bool,
    generators: Sequence[torch.Generator] | None = None,
) -> list[list[int]]:
    """Choisit une action par ligne du batch.

    En mode ``sample``, on échantillonne d'abord le type d'action ; les têtes
    largeur/côté/forme ne sont tirées que pour un reposition, ce qui accélère
    fortement l'inférence. Les générateurs CPU rendent chaque seed indépendant
    du nombre de seeds évalués dans le batch.
    """
    if not logits:
        raise ValueError("logits vides")
    cpu_logits = [head.detach().to(device="cpu", dtype=torch.float32) for head in logits]
    batch = int(cpu_logits[0].shape[0])
    if batch == 0:
        return []
    if not sample:
        return [[int(head[index].argmax(-1).item()) for head in cpu_logits] for index in range(batch)]
    probabilities = [torch.softmax(head, dim=-1) for head in cpu_logits]
    actions: list[list[int]] = []
    for index in range(batch):
        generator = generators[index] if generators is not None else None
        type_index = int(torch.multinomial(probabilities[0][index], 1, generator=generator).item())
        if type_index == REPOSITION:
            values = [type_index]
            for head_probs in probabilities[1:]:
                values.append(int(torch.multinomial(head_probs[index], 1, generator=generator).item()))
            actions.append(values)
        else:
            actions.append([type_index, 0, 0, 0])
    return actions


def _forward_last_logits(
    model: Any,
    history: Sequence[np.ndarray],
    max_len: int,
    device: torch.device,
) -> list[torch.Tensor]:
    sequence = np.stack(list(history[-max_len:])).astype(np.float32, copy=False)[None]
    tensor = torch.from_numpy(sequence).to(device)
    with torch.inference_mode():
        logits, _ = model(tensor)
    return [head[:, -1] for head in logits]


def nearest_width_index(width_pcts: Sequence[float | None], target_pct: float) -> int:
    """Index de la largeur active la plus proche de ``target_pct``.

    ``width_pcts`` est la table de l'environnement (legacy ou v2). L'entree
    ``None`` (1 bin) est ignoree : on cherche un pourcentage comparable.
    """
    candidates = [(index, float(pct)) for index, pct in enumerate(width_pcts) if pct is not None]
    if not candidates:
        return 0
    return min(candidates, key=lambda item: abs(item[1] - float(target_pct)))[0]


def width_pct_at(width_pcts: Sequence[float | None], index: int) -> float | None:
    """Pourcentage de largeur d'un index, ou ``None`` pour la largeur 1 bin."""
    if not width_pcts:
        return None
    pct = width_pcts[int(index)]
    return None if pct is None else 100.0 * float(pct)


@dataclass
class ActiveFixedRange:
    """Range fixe sur la table de largeurs active (legacy ou v2)."""

    width_index: int

    def act(self, info: dict, decision: int, rng: np.random.Generator) -> list[int]:
        if decision == 0:
            return [REPOSITION, self.width_index, baselines.MID_SIDE, 0]
        return [0, 0, 0, 0]


@dataclass
class ActivePeriodic:
    """Reposition periodique, largeur choisie dans la table active."""

    width_pcts: tuple[float | None, ...]
    every: int = 12
    coverage: float = 2.0

    def act(self, info: dict, decision: int, rng: np.random.Generator) -> list[int]:
        if decision % self.every:
            return [0, 0, 0, 0]
        return [REPOSITION, self._width(info), baselines.MID_SIDE, 0]

    def _width(self, info: dict) -> int:
        values = [float(pct) for pct in self.width_pcts if pct is not None]
        low, high = (min(values), max(values)) if values else (0.02, 0.35)
        target = self.coverage * float(info["vol_slow"]) * math.sqrt(self.every)
        return nearest_width_index(self.width_pcts, float(np.clip(target, low, high)))


@dataclass
class ActiveRandom:
    """Actions uniformes sur les tetes actives (8 largeurs en mode v2)."""

    head_sizes: tuple[int, ...]

    def act(self, info: dict, decision: int, rng: np.random.Generator) -> list[int]:
        return [int(rng.integers(size)) for size in self.head_sizes]


def affordable_width_index(env: LPEnv, target_index: int) -> int:
    """Plus grande largeur cible qui tient dans le gas disponible.

    Une position large peut nécessiter plusieurs BinArray et donc un loyer
    initial supérieur au gas du checkpoint. Le baseline ``fixed_range_20pct``
    retombe alors sur la largeur immédiatement inférieure réalisable, au lieu
    de rester sans position pendant tout l'épisode.
    """
    target = min(len(env.width_pcts) - 1, max(0, int(target_index)))
    for index in range(target, -1, -1):
        width = env._width_bins(index)
        lower, upper = env._range_bounds(width, SIDE_FRACTIONS[baselines.MID_SIDE])
        arrays = env._new_bin_arrays(lower, upper)
        cost = (
            env.fees.open_cost()
            + POSITION_RENT
            + len(arrays) * (BIN_ARRAY_RENT + env.fees.bin_array_cost())
        )
        if env.gas >= cost:
            return index
    return target


def run_episode(
    bundle: EnvBundle,
    spec: TokenSpec | None,
    options: EvalOptions,
    policy_name: str,
    policy: Any | None,
    seed: int,
    model: Any | None,
    device: torch.device,
) -> Trace:
    """Joue un épisode (politique baseline ou modèle) et renvoie sa trace."""
    env = bundle.env
    env.reset(seed=seed)
    env.external_fee_y = 0
    trace = Trace(env=env)
    if policy_name == "fixed_range_20pct":
        target_index = nearest_width_index(env.width_pcts, 0.20)
        width_index = affordable_width_index(env, target_index)
        policy = ActiveFixedRange(width_index=width_index)
        trace.requested_width_pct = 20.0
        trace.effective_width_pct = width_pct_at(env.width_pcts, width_index)
        trace.effective_width_bins = int(env._width_bins(width_index))
    rng = np.random.default_rng(seed + 7919)
    history: list[np.ndarray] = []
    generator: torch.Generator | None = None
    sample = not policy_name.endswith("_argmax")
    if model is not None:
        observation = env.window()
        history = [observation[-1]]
        generator = torch.Generator().manual_seed(seed + 17)
    info = env.last_info
    done = False
    step = 0
    while not done:
        if step >= len(bundle.window):
            raise RuntimeError(f"{policy_name}: l'environnement dépasse la fenêtre du fold")
        if model is not None:
            logits = _forward_last_logits(model, history, int(model.max_len), device)
            action = choose_actions(logits, sample, [generator])[0]
        else:
            if policy is None:
                raise ValueError(f"{policy_name}: politique baseline manquante")
            action = [int(value) for value in policy.act(info, step, rng)]
        observation, _, done, info = env.step(action)
        if model is not None:
            history.append(observation[-1])
        fee = compute_fee(env, bundle.liquidity, bundle.window[step], spec, options)
        if fee:
            env.wallet_y += int(fee)
            env.external_fee_y += int(fee)
            trace.fees_external_sol += int(fee) / 1_000_000_000
        trace.equity.append(float(info["equity_sol"]) + int(fee) / 1_000_000_000)
        trace.in_range.append(bool(info["in_range"]))
        trace.has_position.append(bool(info["has_position"]))
        step += 1
    if step != len(bundle.window):
        raise RuntimeError(f"{policy_name}: {step} pas joués pour {len(bundle.window)} bougies")
    return trace


def run_model_group(
    bundle: EnvBundle,
    spec: TokenSpec,
    options: EvalOptions,
    model: Any,
    device: torch.device,
    policy_name: str,
    seeds: Sequence[int],
) -> list[Trace]:
    """Évalue plusieurs seeds du modèle en un seul batch (vitesse GPU)."""
    if not seeds:
        return []
    envs = [LPEnv(bundle.env.cfg) for _ in seeds]
    traces: list[Trace] = []
    histories: list[list[np.ndarray]] = []
    generators: list[torch.Generator] = []
    for env, seed in zip(envs, seeds):
        observation = env.reset(seed=seed)
        env.external_fee_y = 0
        histories.append([observation[-1]])
        traces.append(Trace(env=env))
        generators.append(torch.Generator().manual_seed(seed + 17))
    sample = not policy_name.endswith("_argmax")
    max_len = int(model.max_len)
    done = False
    step = 0
    while not done:
        if step >= len(bundle.window):
            raise RuntimeError(f"{policy_name}: l'environnement dépasse la fenêtre du fold")
        sequence = np.stack([np.stack(history[-max_len:]) for history in histories]).astype(np.float32, copy=False)
        tensor = torch.from_numpy(sequence).to(device)
        with torch.inference_mode():
            logits, _ = model(tensor)
        actions = choose_actions([head[:, -1] for head in logits], sample, generators)
        for index, env in enumerate(envs):
            observation, _, done, info = env.step(actions[index])
            histories[index].append(observation[-1])
            fee = compute_fee(env, bundle.liquidity, bundle.window[step], spec, options)
            if fee:
                env.wallet_y += int(fee)
                env.external_fee_y += int(fee)
                traces[index].fees_external_sol += int(fee) / 1_000_000_000
            traces[index].equity.append(float(info["equity_sol"]) + int(fee) / 1_000_000_000)
            traces[index].in_range.append(bool(info["in_range"]))
            traces[index].has_position.append(bool(info["has_position"]))
        step += 1
    if step != len(bundle.window):
        raise RuntimeError(f"{policy_name}: {step} pas joués pour {len(bundle.window)} bougies")
    return traces


def decompose_pnl(fees_sol: float, costs_sol: float, excess_sol: float) -> dict[str, float]:
    """Décomposition exacte ``excès = frais - coûts - IL``.

    L'IL est le résidu signé : positif = perte d'arbitrage / divergence,
    négatif = composition de position plus favorable que le HODL 50/50.
    """
    return {
        "fees_sol": float(fees_sol),
        "costs_sol": float(costs_sol),
        "excess_sol": float(excess_sol),
        "il_sol": float(fees_sol) - float(costs_sol) - float(excess_sol),
    }


def drawdown_stats(equities: Sequence[float], initial: float, hours_per_step: float) -> dict[str, Any]:
    """Calcule drawdown max, temps sous l'eau et temps de breakeven.

    ``equities`` contient les valeurs après chaque pas ; ``initial`` est la
    valeur de départ (incluse dans la courbe). Le drawdown est renvoyé en
    pourcentage positif.
    """
    values = [float(initial)] + [float(value) for value in equities if math.isfinite(float(value))]
    if not values or initial <= 0 or not math.isfinite(initial):
        return {
            "max_drawdown_pct": None,
            "underwater_pct": None,
            "underwater_hours": None,
            "time_to_breakeven_hours": None,
            "breakeven_reached": False,
        }
    epsilon = 1e-12 * max(1.0, abs(initial))
    peak = values[0]
    worst = 0.0
    underwater_steps = 0
    for value in values[1:]:
        peak = max(peak, value)
        if peak > 0:
            worst = max(worst, (peak - value) / peak)
        if value < peak - epsilon:
            underwater_steps += 1
    first_below = next((index for index, value in enumerate(values) if value < initial - epsilon), None)
    recovery = None
    if first_below is not None:
        recovery = next(
            (index for index in range(first_below + 1, len(values)) if values[index] >= initial - epsilon),
            None,
        )
    if first_below is None:
        time_to_breakeven = 0.0
        reached = True
    elif recovery is None:
        time_to_breakeven = None
        reached = False
    else:
        time_to_breakeven = float((recovery - first_below) * hours_per_step)
        reached = True
    return {
        "max_drawdown_pct": 100.0 * worst,
        "underwater_pct": 100.0 * underwater_steps / len(values),
        "underwater_hours": float(underwater_steps * hours_per_step),
        "time_to_breakeven_hours": time_to_breakeven,
        "breakeven_reached": reached,
    }


def _in_range_stats(in_range: Sequence[bool], has_position: Sequence[bool]) -> tuple[float, float, float | None]:
    if not in_range:
        return 0.0, 0.0, None
    in_range_pct = 100.0 * sum(bool(value) for value in in_range) / len(in_range)
    position_pct = 100.0 * sum(bool(value) for value in has_position) / len(has_position)
    open_steps = sum(bool(value) for value in has_position)
    both = sum(bool(a) and bool(b) for a, b in zip(in_range, has_position))
    in_range_when_open = 100.0 * both / open_steps if open_steps else None
    return in_range_pct, position_pct, in_range_when_open


def finalize_episode(
    ctx: EpisodeContext,
    trace: Trace,
    options: EvalOptions,
    spec: TokenSpec | None = None,
) -> dict[str, Any]:
    """Transforme une trace d'environnement en métriques d'épisode."""
    env = trace.env
    p_final = float(env._p_ext_raw(env.decision * env.cfg.minutes_per_decision))
    position = env.position
    if position is not None:
        amount_x, amount_y = position.amounts(env.pool)
        pending_x, pending_y = position.peek_pending_fees(env.pool)
        claimed_x, claimed_y = position.claimed_x, position.claimed_y
    else:
        amount_x = amount_y = pending_x = pending_y = claimed_x = claimed_y = 0

    final_equity_raw = (
        env.wallet_x * p_final
        + env.wallet_y
        + env.gas
        + env.rent_locked
        + amount_x * p_final
        + amount_y
        + pending_x * p_final
        + pending_y
    )
    hodl_raw = env.x0 * p_final + env.y0 + env.gas0
    initial_raw = env.h0
    internal_fee_raw = (env.closed_fee_x + claimed_x + pending_x) * p_final + (
        env.closed_fee_y + claimed_y + pending_y
    )
    fees_sol = trace.fees_external_sol + internal_fee_raw / 1_000_000_000
    costs_sol = (env.gas0 - env.gas - env.rent_locked) / 1_000_000_000
    excess_sol = (final_equity_raw - hodl_raw) / 1_000_000_000
    decomposition = decompose_pnl(fees_sol, costs_sol, excess_sol)
    initial_sol = initial_raw / 1_000_000_000
    final_sol = final_equity_raw / 1_000_000_000
    hodl_sol = hodl_raw / 1_000_000_000
    final_pnl_pct = 100.0 * (final_equity_raw / initial_raw - 1.0)
    hodl_pnl_pct = 100.0 * (hodl_raw / initial_raw - 1.0)
    excess_pct = 100.0 * excess_sol / initial_sol
    token_hold_pct = 100.0 * (p_final / ctx.p0 - 1.0) if ctx.p0 > 0 else 0.0
    in_range_pct, position_pct, in_range_when_open = _in_range_stats(trace.in_range, trace.has_position)
    risk = drawdown_stats(
        trace.equity,
        initial=initial_sol,
        hours_per_step=env.cfg.minutes_per_decision / 60.0,
    )
    return {
        "name": ctx.name,
        "pool": ctx.pool,
        "policy": ctx.policy,
        "policy_kind": "env",
        "seed": ctx.seed,
        "segment": ctx.segment,
        "segment_start_day": ctx.segment_start_day,
        "segment_end_day": ctx.segment_end_day,
        "days": ctx.days,
        "p0": ctx.p0,
        "p_end": p_final,
        "initial_sol": initial_sol,
        "final_equity_sol": final_sol,
        "hodl_sol": hodl_sol,
        "final_pnl_pct": final_pnl_pct,
        "hodl_pnl_pct": hodl_pnl_pct,
        "excess_vs_hodl_pct": excess_pct,
        "token_hold_pnl_pct": token_hold_pct,
        "excess_vs_token_hold_pct": final_pnl_pct - token_hold_pct,
        "profitable": bool(final_pnl_pct > 0),
        "beats_hodl": bool(excess_pct > 0),
        "fees_sol": decomposition["fees_sol"],
        "fees_pct": 100.0 * decomposition["fees_sol"] / initial_sol,
        "fees_external_sol": trace.fees_external_sol,
        "fees_internal_sol": internal_fee_raw / 1_000_000_000,
        "costs_sol": decomposition["costs_sol"],
        "costs_pct": 100.0 * decomposition["costs_sol"] / initial_sol,
        "il_sol": decomposition["il_sol"],
        "il_pct": 100.0 * decomposition["il_sol"] / initial_sol,
        "decomposition_valid": True,
        "repositions": int(env.repositions),
        "in_range_pct": in_range_pct,
        "in_range_when_open_pct": in_range_when_open,
        "position_pct": position_pct,
        "max_drawdown_pct": risk["max_drawdown_pct"],
        "underwater_pct": risk["underwater_pct"],
        "underwater_hours": risk["underwater_hours"],
        "time_to_breakeven_hours": risk["time_to_breakeven_hours"],
        "breakeven_reached": risk["breakeven_reached"],
        "final_position_open": bool(position is not None),
        "requested_width_pct": trace.requested_width_pct,
        "effective_width_pct": trace.effective_width_pct,
        "effective_width_bins": trace.effective_width_bins,
        "fee_share_cap_pct": (
            100.0 * fee_share_cap(options.capital_sol, spec.tvl_sol) if spec is not None else None
        ),
    }


def analytic_curve(
    prices: Sequence[float],
    p0: float,
    capital_sol: float,
    gas_sol: float,
    weight: float,
) -> list[float]:
    """Valeur d'un portefeuille ``weight`` en token + ``1-weight`` en SOL."""
    if p0 <= 0:
        raise ValueError("p0 doit être > 0")
    weight = min(1.0, max(0.0, float(weight)))
    token_sol = capital_sol * weight
    stable_sol = capital_sol - token_sol
    tokens = token_sol / p0
    return [float(tokens * price + stable_sol + gas_sol) for price in prices]


def analytic_episode(
    ctx: EpisodeContext,
    prices: Sequence[float],
    capital_sol: float,
    gas_sol: float,
    weight: float,
) -> dict[str, Any]:
    """Épisode déterministe HODL/no-trade, sans simulateur LP.

    ``weight=0.5`` correspond au no-trade 50/50 (référence HODL de l'environnement),
    ``weight=1.0`` au HODL 100% token.
    """
    if not prices:
        raise ValueError("prix vides")
    initial = capital_sol + gas_sol
    if initial <= 0:
        raise ValueError("capital initial nul")
    curve = analytic_curve(prices, ctx.p0, capital_sol, gas_sol, weight)
    final_sol = curve[-1]
    hodl_sol = analytic_curve([ctx.p_end], ctx.p0, capital_sol, gas_sol, 0.5)[0]
    excess_sol = final_sol - hodl_sol
    is_reference = abs(float(weight) - 0.5) < 1e-12
    final_pnl_pct = 100.0 * (final_sol / initial - 1.0)
    hodl_pnl_pct = 100.0 * (hodl_sol / initial - 1.0)
    excess_pct = 100.0 * excess_sol / initial
    token_hold_pct = 100.0 * (ctx.p_end / ctx.p0 - 1.0) if ctx.p0 > 0 else 0.0
    risk = drawdown_stats(curve[1:], initial=initial, hours_per_step=MINUTES_PER_BAR / 60.0)
    return {
        "name": ctx.name,
        "pool": ctx.pool,
        "policy": ctx.policy,
        "policy_kind": "analytic",
        "seed": ctx.seed,
        "segment": ctx.segment,
        "segment_start_day": ctx.segment_start_day,
        "segment_end_day": ctx.segment_end_day,
        "days": ctx.days,
        "p0": ctx.p0,
        "p_end": ctx.p_end,
        "initial_sol": initial,
        "final_equity_sol": final_sol,
        "hodl_sol": hodl_sol,
        "final_pnl_pct": final_pnl_pct,
        "hodl_pnl_pct": hodl_pnl_pct,
        "excess_vs_hodl_pct": excess_pct,
        "token_hold_pnl_pct": token_hold_pct,
        "excess_vs_token_hold_pct": final_pnl_pct - token_hold_pct,
        "profitable": bool(final_pnl_pct > 0),
        "beats_hodl": bool(excess_pct > 0),
        "fees_sol": 0.0,
        "fees_pct": 0.0,
        "fees_external_sol": 0.0,
        "fees_internal_sol": 0.0,
        "costs_sol": 0.0,
        "costs_pct": 0.0,
        "il_sol": 0.0 if is_reference else None,
        "il_pct": 0.0 if is_reference else None,
        "decomposition_valid": bool(is_reference),
        "repositions": 0,
        "in_range_pct": 0.0,
        "in_range_when_open_pct": None,
        "position_pct": 0.0,
        "max_drawdown_pct": risk["max_drawdown_pct"],
        "underwater_pct": risk["underwater_pct"],
        "underwater_hours": risk["underwater_hours"],
        "time_to_breakeven_hours": risk["time_to_breakeven_hours"],
        "breakeven_reached": risk["breakeven_reached"],
        "final_position_open": False,
        "requested_width_pct": None,
        "effective_width_pct": None,
        "effective_width_bins": None,
        "fee_share_cap_pct": None,
    }


def _finite_values(episodes: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for episode in episodes:
        value = episode.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def _stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p05": None,
            "p95": None,
            "trimmed_mean": None,
        }
    array = np.asarray(values, dtype=np.float64)
    lower, upper = np.percentile(array, [5, 95])
    trimmed = array[(array >= lower) & (array <= upper)]
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p05": float(lower),
        "p95": float(upper),
        "trimmed_mean": float(trimmed.mean()) if trimmed.size else float(array.mean()),
    }


def _pct_true(episodes: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [bool(episode.get(key)) for episode in episodes if key in episode]
    if not values:
        return None
    return 100.0 * sum(values) / len(values)


def _mean_or_none(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _median_or_none(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


def aggregate_episodes(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Agrège une liste d'épisodes : médiane/moyenne/percentiles et risque."""
    if not episodes:
        return {
            "episodes": 0,
            "tokens": 0,
            "segments": 0,
        }
    pnl = _finite_values(episodes, "final_pnl_pct")
    excess = _finite_values(episodes, "excess_vs_hodl_pct")
    fees = _finite_values(episodes, "fees_pct")
    il = _finite_values(episodes, "il_pct")
    costs = _finite_values(episodes, "costs_pct")
    repositions = _finite_values(episodes, "repositions")
    in_range = _finite_values(episodes, "in_range_pct")
    in_range_open = _finite_values(episodes, "in_range_when_open_pct")
    position = _finite_values(episodes, "position_pct")
    drawdown = _finite_values(episodes, "max_drawdown_pct")
    underwater = _finite_values(episodes, "underwater_pct")
    underwater_hours = _finite_values(episodes, "underwater_hours")
    breakeven = _finite_values(episodes, "time_to_breakeven_hours")
    equity = _finite_values(episodes, "final_equity_sol")
    effective_width = _finite_values(episodes, "effective_width_pct")
    effective_width_bins = _finite_values(episodes, "effective_width_bins")
    fee_cap = _finite_values(episodes, "fee_share_cap_pct")
    pnl_stats = _stats(pnl)
    return {
        "episodes": len(episodes),
        "tokens": len({str(episode.get("pool")) for episode in episodes}),
        "segments": len({(str(episode.get("pool")), episode.get("segment")) for episode in episodes}),
        "pnl_pct_median": pnl_stats["median"],
        "pnl_pct_mean": pnl_stats["mean"],
        "pnl_pct_trimmed_mean": pnl_stats["trimmed_mean"],
        "pnl_pct_p05": pnl_stats["p05"],
        "pnl_pct_p95": pnl_stats["p95"],
        "profitable_pct": 100.0 * sum(value > 0 for value in pnl) / len(pnl) if pnl else None,
        "negative_episodes_pct": 100.0 * sum(value < 0 for value in pnl) / len(pnl) if pnl else None,
        "flat_episodes_pct": 100.0 * sum(value == 0 for value in pnl) / len(pnl) if pnl else None,
        "excess_vs_hodl_pct_median": _median_or_none(excess),
        "excess_vs_hodl_pct_mean": _mean_or_none(excess),
        "beats_hodl_pct": 100.0 * sum(value > 0 for value in excess) / len(excess) if excess else None,
        "fees_pct_median": _median_or_none(fees),
        "fees_pct_mean": _mean_or_none(fees),
        "il_pct_median": _median_or_none(il),
        "il_pct_mean": _mean_or_none(il),
        "costs_pct_median": _median_or_none(costs),
        "repositions_median": _median_or_none(repositions),
        "repositions_mean": _mean_or_none(repositions),
        "in_range_pct_median": _median_or_none(in_range),
        "in_range_when_open_pct_median": _median_or_none(in_range_open),
        "position_pct_median": _median_or_none(position),
        "max_drawdown_pct_median": _median_or_none(drawdown),
        "max_drawdown_pct_mean": _mean_or_none(drawdown),
        "underwater_pct_median": _median_or_none(underwater),
        "underwater_hours_median": _median_or_none(underwater_hours),
        "breakeven_reached_pct": _pct_true(episodes, "breakeven_reached"),
        "time_to_breakeven_hours_median": _median_or_none(breakeven),
        "time_to_breakeven_hours_mean": _mean_or_none(breakeven),
        "final_equity_sol_median": _median_or_none(equity),
        "effective_width_pct_median": _median_or_none(effective_width),
        "effective_width_bins_median": _median_or_none(effective_width_bins),
        "fee_share_cap_pct_median": _median_or_none(fee_cap),
    }


def aggregate_pool_medians(pools: Sequence[Mapping[str, Any]], policy: str) -> dict[str, Any]:
    """Agrège les médianes par pool avec un poids égal par token."""
    pnl: list[float] = []
    excess: list[float] = []
    for pool in pools:
        by_policy = pool.get("policies", {}) if isinstance(pool.get("policies"), Mapping) else {}
        aggregate = by_policy.get(policy, {}) if isinstance(by_policy, Mapping) else {}
        value = aggregate.get("pnl_pct_median")
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            pnl.append(float(value))
        value = aggregate.get("excess_vs_hodl_pct_median")
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            excess.append(float(value))
    return {
        "pools": len(pnl),
        "pnl_pct_median": _median_or_none(pnl),
        "pnl_pct_mean": _mean_or_none(pnl),
        "excess_vs_hodl_pct_median": _median_or_none(excess),
        "profitable_pools_pct": 100.0 * sum(value > 0 for value in pnl) / len(pnl) if pnl else None,
        "beats_hodl_pools_pct": 100.0 * sum(value > 0 for value in excess) / len(excess) if excess else None,
    }


def aggregate_by_pool(episodes: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> list[dict[str, Any]]:
    """Agrégats par token/pool, pour chaque politique."""
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for episode in episodes:
        groups[(str(episode.get("pool")), str(episode.get("name")))].append(episode)
    rows: list[dict[str, Any]] = []
    for (pool, name), items in sorted(groups.items(), key=lambda item: (item[0][1].lower(), item[0][0])):
        rows.append(
            {
                "name": name,
                "pool": pool,
                "days": max(float(item.get("segment_end_day") or 0.0) for item in items),
                "segments": len({item.get("segment") for item in items}),
                "policies": {
                    policy: aggregate_episodes([item for item in items if item.get("policy") == policy])
                    for policy in policies
                },
            }
        )
    return rows


def aggregate_by_segment(episodes: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> list[dict[str, Any]]:
    """Agrégats par fold relatif (J+0, J+5, …), pour chaque politique."""
    groups: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for episode in episodes:
        groups[int(episode.get("segment") or 0)].append(episode)
    rows: list[dict[str, Any]] = []
    for segment, items in sorted(groups.items()):
        rows.append(
            {
                "segment": segment,
                "day_start": min(float(item.get("segment_start_day") or 0.0) for item in items),
                "day_end": max(float(item.get("segment_end_day") or 0.0) for item in items),
                "days": max(float(item.get("days") or 0.0) for item in items),
                "tokens": len({str(item.get("pool")) for item in items}),
                "policies": {
                    policy: aggregate_episodes([item for item in items if item.get("policy") == policy])
                    for policy in policies
                },
            }
        )
    return rows


def sanitize_for_json(value: Any) -> Any:
    """Convertit numpy/path/NaN en types JSON stricts (NaN -> null)."""
    if isinstance(value, Mapping):
        return {str(key): sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return [sanitize_for_json(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def build_report(
    meta: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
    token_rows: Sequence[Mapping[str, Any]],
    errors: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble le rapport final JSON."""
    policies = list(meta.get("policies", []))
    overall = {
        policy: aggregate_episodes([episode for episode in episodes if episode.get("policy") == policy])
        for policy in policies
    }
    pools = aggregate_by_pool(episodes, policies)
    segments = aggregate_by_segment(episodes, policies)
    equal_token = {policy: aggregate_pool_medians(pools, policy) for policy in policies}
    return {
        "meta": dict(meta),
        "tokens": list(token_rows),
        "episodes": list(episodes),
        "overall": overall,
        "overall_equal_token": equal_token,
        "by_pool": pools,
        "by_segment": segments,
        "errors": list(errors),
    }


def _display_path(path: pathlib.Path) -> str:
    """Chemin relatif au repo si possible, absolu sinon."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _file_sha256(path: pathlib.Path) -> str:
    """Empreinte courte du checkpoint pour l'audit du rapport."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _make_baseline(policy: str, env: LPEnv | None = None) -> Any:
    """Instancie une politique baseline sur la table de largeurs de l'environnement."""
    width_pcts = tuple(env.width_pcts) if env is not None else None
    head_sizes = tuple(env.action_head_sizes) if env is not None else None
    if policy == "fixed_range_20pct":
        target = nearest_width_index(width_pcts, 0.20) if width_pcts else 3
        return ActiveFixedRange(width_index=target)
    if policy == "periodic_1h":
        return ActivePeriodic(width_pcts=width_pcts or (0.02, 0.05, 0.10, 0.20, 0.35), every=12)
    if policy == "random":
        return ActiveRandom(head_sizes=head_sizes or (3, 5, 5, 3))
    raise ValueError(f"baseline inconnue: {policy}")


def _episode_seed(seed0: int, token_index: int, segment_index: int, seed_index: int) -> int:
    """Seed déterministe et reproductible pour un token/fold/seed."""
    return int(seed0 + token_index * 1009 + segment_index * 97 + seed_index)


def _resolve_policies(args: argparse.Namespace, has_model: bool) -> list[str]:
    """Croise les politiques demandées avec celles disponibles."""
    model_policies: list[str] = []
    if has_model:
        if args.policy_mode in {"sample", "both"}:
            model_policies.append("transformer")
        if args.policy_mode in {"argmax", "both"}:
            model_policies.append("transformer_argmax")
    available = model_policies + list(BASELINE_POLICIES)
    if args.policies:
        requested = [part.strip() for part in args.policies.split(",") if part.strip()]
        unknown = [policy for policy in requested if policy not in available]
        if unknown:
            raise ValueError(
                f"politiques inconnues: {unknown}; disponibles: {available}"
                + (" (checkpoint requis pour transformer)" if not has_model else "")
            )
        available = [policy for policy in available if policy in requested]
    if not available:
        raise ValueError("aucune politique sélectionnée")
    return available


def _resolve_options(args: argparse.Namespace, env_cfg: EnvConfig | None) -> EvalOptions:
    """Fusionne les options CLI avec les défauts du checkpoint."""
    capital = args.capital_sol
    if capital is None:
        capital = getattr(env_cfg, "capital_sol_fixed", None) if env_cfg is not None else None
    if capital is None:
        capital = 10.0
    gas = args.gas_sol
    if gas is None:
        checkpoint_gas = getattr(env_cfg, "gas_sol", None) if env_cfg is not None else None
        gas = max(float(checkpoint_gas), MIN_BASELINE_GAS_SOL) if checkpoint_gas is not None else MIN_BASELINE_GAS_SOL
    capital = float(capital)
    gas = float(gas)
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError(f"capital_sol invalide: {capital}")
    if not math.isfinite(gas) or gas < 0:
        raise ValueError(f"gas_sol invalide: {gas}")
    priority = args.priority_micro if args.priority_micro is not None else 100_000
    if priority < 0:
        raise ValueError(f"priority_micro invalide: {priority}")
    return EvalOptions(
        capital_sol=capital,
        gas_sol=gas,
        priority_micro=int(priority),
        fee_mode=args.fee_mode,
        fee_order=args.fee_order,
        recenter_bins=not args.no_recenter_bins,
        synthetic_bg=bool(args.synthetic_bg),
        env_template=env_cfg,
    )


def _resolve_device(name: str) -> torch.device:
    """Résout `auto`/`cpu`/`cuda` en device torch valide."""
    if name == "auto":
        return device_of()
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA demandé mais indisponible")
    return device


def build_parser() -> argparse.ArgumentParser:
    """Construit le parser de la CLI d'évaluation."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=pathlib.Path, default=ROOT / "runs" / "selected_dataset")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None)
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="charge le checkpoint, affiche sa config/dimensions et quitte (sans dataset)",
    )
    parser.add_argument("--limit", type=int, default=None, help="limiter le nombre de tokens du split")
    parser.add_argument("--token", type=str, default=None, help="filtre nom/adresse, séparé par des virgules")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed0", type=int, default=10_000)
    parser.add_argument("--segment-days", type=float, default=5.0, help="taille d'un fold walk-forward en jours")
    parser.add_argument("--min-segment-bars", type=int, default=72)
    parser.add_argument("--policies", type=str, default=None, help="liste séparée par des virgules")
    parser.add_argument("--policy-mode", choices=("sample", "argmax", "both"), default="sample")
    parser.add_argument("--capital-sol", type=float, default=None, help="défaut: capital_sol_fixed du checkpoint")
    parser.add_argument(
        "--gas-sol",
        type=float,
        default=None,
        help=f"défaut: max(gas_sol du checkpoint, {MIN_BASELINE_GAS_SOL}) pour que fixed_range_20pct puisse ouvrir",
    )
    parser.add_argument("--priority-micro", type=int, default=None)
    parser.add_argument(
        "--fee-mode",
        choices=("tvl_cap", "range", "perbin"),
        default="tvl_cap",
        help="tvl_cap = part agent bornée par capital/(tvl+capital), range = modèle historique, perbin = répartition par bin",
    )
    parser.add_argument("--fee-order", choices=("high_first", "low_first"), default="high_first")
    parser.add_argument("--no-recenter-bins", action="store_true", help="ne pas recentrer le snapshot sur le prix du fold")
    parser.add_argument("--synthetic-bg", action="store_true", help="ajouter un background synthétique (moins statique)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="JSON de sortie")
    parser.add_argument("--markdown", type=pathlib.Path, default=None, help="Markdown de sortie")
    parser.add_argument("--no-markdown", action="store_true")
    parser.add_argument("--csv", type=pathlib.Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI : évalue, agrège, écrit JSON/Markdown/CSV."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds doit être >= 1")
    if args.segment_days <= 0:
        parser.error("--segment-days doit être > 0")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être >= 1")
    segment_bars = max(1, int(round(args.segment_days * BARS_PER_DAY)))
    if segment_bars < args.min_segment_bars:
        parser.error("--segment-days est trop petit pour --min-segment-bars")
    if args.check_config:
        if args.checkpoint is None:
            parser.error("--check-config nécessite --checkpoint")
        checkpoint = args.checkpoint.resolve()
        try:
            _, _, info = load_checkpoint(checkpoint, torch.device("cpu"))
        except CheckpointError as error:
            print(f"checkpoint incompatible: {error}", file=sys.stderr)
            return 2
        print(format_checkpoint_summary(info), flush=True)
        return 0

    dataset = args.dataset
    manifest_path = dataset / "manifest.json"
    try:
        manifest = load_manifest(manifest_path)
        entries = select_token_entries(manifest, args.split, args.limit, args.token)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"erreur dataset: {error}", file=sys.stderr)
        return 2
    if not entries:
        print(f"aucun token dans le split '{args.split}'", file=sys.stderr)
        return 2

    try:
        device = _resolve_device(args.device)
    except (ValueError, RuntimeError) as error:
        print(f"erreur device: {error}", file=sys.stderr)
        return 2

    checkpoint = args.checkpoint.resolve() if args.checkpoint is not None else None
    model = None
    env_cfg = None
    checkpoint_info: CheckpointInfo | None = None
    if checkpoint is not None:
        if not checkpoint.exists():
            print(f"checkpoint introuvable: {checkpoint}", file=sys.stderr)
            return 2
        try:
            model, env_cfg, checkpoint_info = load_checkpoint(checkpoint, device)
        except CheckpointError as error:
            print(f"checkpoint incompatible: {error}", file=sys.stderr)
            return 2
        except Exception as error:  # noqa: BLE001 - message utilisateur
            print(f"impossible de charger le checkpoint {checkpoint}: {error!r}", file=sys.stderr)
            return 2
        print(format_checkpoint_summary(checkpoint_info), flush=True)
        for warning in checkpoint_info.warnings:
            print(f"attention: {warning}", file=sys.stderr)
        if env_cfg.minutes_per_decision != MINUTES_PER_BAR:
            print(
                f"attention: le checkpoint utilise {env_cfg.minutes_per_decision} min/décision; "
                f"le dataset est en {MINUTES_PER_BAR} min, on force {MINUTES_PER_BAR}.",
                file=sys.stderr,
            )

    try:
        policies = _resolve_policies(args, model is not None)
    except ValueError as error:
        print(f"erreur politiques: {error}", file=sys.stderr)
        return 2
    try:
        options = _resolve_options(args, env_cfg)
    except ValueError as error:
        print(f"erreur options: {error}", file=sys.stderr)
        return 2

    if checkpoint is not None:
        default_stem = f"eval_{args.split}_{checkpoint.stem}"
    else:
        default_stem = f"eval_{args.split}_baselines"
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    out_path = args.out if args.out is not None else ROOT / "runs_agent" / f"{default_stem}_{timestamp}.json"
    markdown_path: pathlib.Path | None = None
    if not args.no_markdown:
        markdown_path = args.markdown if args.markdown is not None else out_path.with_suffix(".md")

    started = time.time()
    episodes: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    print(
        f"évaluation: {len(entries)} tokens split={args.split}, {len(policies)} politiques, "
        f"{args.seeds} seeds, folds de {args.segment_days:g} j ({segment_bars} bougies), device={device}",
        flush=True,
    )
    print(f"politiques: {', '.join(policies)}", flush=True)
    print(
        f"capital: {options.capital_sol:.6g} SOL + gas {options.gas_sol:.6g} SOL, "
        f"frais={options.fee_mode}, recenter={options.recenter_bins}, bg_synth={options.synthetic_bg}",
        flush=True,
    )

    for token_index, entry in enumerate(entries):
        spec: TokenSpec | None = None
        row: dict[str, Any] = {
            "name": entry.get("name"),
            "pool": entry.get("pool"),
            "split": entry.get("split"),
            "status": "ok",
        }
        try:
            spec = TokenSpec.from_entry(dataset, entry)
            row.update(
                {
                    "name": spec.name,
                    "pool": spec.pool,
                    "file": _display_path(spec.file),
                    "fee_rate": spec.fee_rate,
                    "lp_share": spec.lp_share,
                    "bin_step": spec.bin_step,
                    "decimals": spec.decimals,
                    "tvl_sol": spec.tvl_sol,
                    "fee_share_cap_pct": 100.0 * fee_share_cap(options.capital_sol, spec.tvl_sol),
                }
            )
            payload = load_token_payload(spec.file)
            payload_pool = str(payload.get("pool") or "")
            if payload_pool and payload_pool != spec.pool:
                raise ValueError(
                    f"{spec.name}: le fichier token contient le pool {payload_pool}, "
                    f"attendu {spec.pool} (manifest incohérent)"
                )
            bars = payload["bars"]
            row["bars"] = len(bars)
            row["days"] = len(bars) * MINUTES_PER_BAR / (24 * 60)
            segments = split_segments(bars, segment_bars, args.min_segment_bars)
            row["segments"] = len(segments)
            if not segments:
                row["status"] = "skipped"
                row["error"] = "fenêtre trop courte pour un fold"
                token_rows.append(row)
                print(f"[{token_index + 1}/{len(entries)}] {spec.name}: ignoré (fenêtre trop courte)", flush=True)
                continue
            print(
                f"[{token_index + 1}/{len(entries)}] {spec.name} ({spec.pool[:8]}…) "
                f"{len(bars)} bougies, {len(segments)} folds",
                flush=True,
            )
            token_episodes_before = len(episodes)
            segment_errors = 0
            for segment_index, (start, end) in enumerate(segments):
                segment_bars_list = list(bars[start:end])
                try:
                    bundle = build_env_bundle(spec, payload, start, end, options)
                except Exception as error:  # noqa: BLE001 - un fold peut échouer
                    segment_errors += 1
                    errors.append(
                        {
                            "name": spec.name,
                            "pool": spec.pool,
                            "segment": segment_index,
                            "policy": None,
                            "error": repr(error),
                            "traceback": traceback.format_exc()[-2000:],
                        }
                    )
                    continue
                base_ctx = EpisodeContext(
                    name=spec.name,
                    pool=spec.pool,
                    policy="",
                    seed=0,
                    segment=segment_index,
                    segment_start_day=start / BARS_PER_DAY,
                    segment_end_day=end / BARS_PER_DAY,
                    days=len(segment_bars_list) * MINUTES_PER_BAR / (24 * 60),
                    p0=bundle.p0,
                    p_end=bundle.p_end,
                )
                prices = [float(bar["close"]) for bar in segment_bars_list]
                for policy_name in policies:
                    try:
                        seeds = [
                            _episode_seed(args.seed0, token_index, segment_index, seed_index)
                            for seed_index in range(args.seeds)
                        ]
                        if policy_name in ANALYTIC_POLICIES:
                            weight = 0.5 if policy_name == "no_trade" else 1.0
                            for seed in seeds:
                                ctx = replace(base_ctx, policy=policy_name, seed=seed)
                                episodes.append(
                                    analytic_episode(
                                        ctx,
                                        prices,
                                        options.capital_sol,
                                        options.gas_sol,
                                        weight,
                                    )
                                )
                        elif policy_name.startswith("transformer"):
                            traces = run_model_group(
                                bundle,
                                spec,
                                options,
                                model,
                                device,
                                policy_name,
                                seeds,
                            )
                            for seed, trace in zip(seeds, traces):
                                ctx = replace(base_ctx, policy=policy_name, seed=seed)
                                episodes.append(finalize_episode(ctx, trace, options, spec))
                        else:
                            baseline = _make_baseline(policy_name, bundle.env)
                            for seed in seeds:
                                trace = run_episode(
                                    bundle,
                                    spec,
                                    options,
                                    policy_name,
                                    baseline,
                                    seed,
                                    model=None,
                                    device=device,
                                )
                                ctx = replace(base_ctx, policy=policy_name, seed=seed)
                                episodes.append(finalize_episode(ctx, trace, options, spec))
                    except Exception as error:  # noqa: BLE001 - on continue les autres politiques
                        segment_errors += 1
                        errors.append(
                            {
                                "name": spec.name,
                                "pool": spec.pool,
                                "segment": segment_index,
                                "policy": policy_name,
                                "error": repr(error),
                                "traceback": traceback.format_exc()[-2000:],
                            }
                        )
                        print(f"  erreur {policy_name} fold {segment_index}: {error!r}", file=sys.stderr, flush=True)
            new_episodes = len(episodes) - token_episodes_before
            row["episodes"] = new_episodes
            row["segment_errors"] = segment_errors
            print(f"  {new_episodes} épisodes" + (f", {segment_errors} erreurs" if segment_errors else ""), flush=True)
        except Exception as error:  # noqa: BLE001 - token invalide, on continue
            row["status"] = "skipped"
            row["error"] = repr(error)
            errors.append(
                {
                    "name": entry.get("name"),
                    "pool": entry.get("pool"),
                    "segment": None,
                    "policy": None,
                    "error": repr(error),
                    "traceback": traceback.format_exc()[-2000:],
                }
            )
            print(f"[{token_index + 1}/{len(entries)}] erreur token: {error!r}", file=sys.stderr, flush=True)
        token_rows.append(row)

    runtime = time.time() - started
    execution_enabled = bool(checkpoint_info is not None and checkpoint_info.execution_model)
    if execution_enabled:
        execution_limit = (
            "Le modele d'execution du checkpoint est actif : priority fee, slippage, loyers et echecs "
            "de transaction atomiques sont simules avec les parametres du checkpoint (probabilite "
            f"{checkpoint_info.env_config.execution_failure_probability:g}, "
            f"{checkpoint_info.env_config.execution_slippage_bps:g} bps). Pas de MEV/Jito, pas d'impact AMM."
        )
    else:
        execution_limit = (
            "Frais estimes en champ moyen (volume reel x fee rate x part LP x part agent x overlap) ; "
            "pas de carnet d'ordres, de slippage, de MEV ni de transactions echouees."
        )
    meta: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "created_at_unix": time.time(),
        "dataset": _display_path(dataset),
        "manifest": _display_path(manifest_path),
        "split": args.split,
        "checkpoint": _display_path(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": _file_sha256(checkpoint) if checkpoint is not None else None,
        "checkpoint_config": checkpoint_info.to_report() if checkpoint_info is not None else None,
        "policies": policies,
        "policy_labels": {policy: eval_report.policy_label(policy) for policy in policies},
        "seeds": args.seeds,
        "seed0": args.seed0,
        "segment_days": args.segment_days,
        "segment_bars": segment_bars,
        "min_segment_bars": args.min_segment_bars,
        "capital_sol": options.capital_sol,
        "gas_sol": options.gas_sol,
        "initial_sol": options.capital_sol + options.gas_sol,
        "fee_mode": options.fee_mode,
        "fee_order": options.fee_order,
        "recenter_bins": options.recenter_bins,
        "synthetic_bg": options.synthetic_bg,
        "priority_micro": options.priority_micro,
        "device": str(device),
        "runtime_s": runtime,
        "n_tokens_requested": len(entries),
        "n_tokens_ok": sum(1 for row in token_rows if row.get("status") == "ok"),
        "n_tokens_skipped": sum(1 for row in token_rows if row.get("status") != "ok"),
        "n_episodes": len(episodes),
        "n_errors": len(errors),
        "limit": args.limit,
        "token_filter": args.token,
        "notes": [
            "Évaluation sur le split test uniquement, folds walk-forward indépendants "
            "(capital réinitialisé à chaque fold).",
            "Les baselines HODL/no-trade sont déterministes et dupliquées par seed.",
            *(
                [
                    f"Checkpoint {checkpoint_info.layout}: n_features={checkpoint_info.n_features}, "
                    f"têtes={tuple(checkpoint_info.action_head_sizes)}, "
                    f"features_v2={checkpoint_info.features_v2}, widths_v2={checkpoint_info.widths_v2}, "
                    f"execution_model={checkpoint_info.execution_model}. "
                    "Dimensions validées contre feature_dim(EnvConfig) avant chargement."
                ]
                if checkpoint_info is not None
                else []
            ),
        ],
        "limits": [
            "Fenêtres post-ATH uniquement : biais de sélection baissier, les PnL absolus ne sont pas "
            "représentatifs d'un flux de tokens arbitraire.",
            "Liquidité concurrente = snapshot on-chain statique recentré au prix de début de fold ; "
            "pas d'historique réel des BinArray.",
            execution_limit,
            "En mode tvl_cap (défaut), la part de frais de l'agent est bornée par capital/(tvl+capital) : "
            "hypothèse conservatrice, car le snapshot statique surestime fortement cette part. Le mode "
            "range reproduit le modèle historique (borne haute).",
            "Les médianes de frais, coûts et IL sont calculées métrique par métrique : elles ne "
            "s'additionnent pas exactement à la médiane de l'excès (la décomposition est exacte "
            "épisode par épisode).",
            "Folds indépendants : pas de compounding, pas de position transportée entre folds.",
            "La largeur des positions est plafonnée à 70 bins ; les largeurs 20% sont tronquées "
            "pour les bin_step faibles.",
            "Le baseline fixed_range_20pct retombe sur la plus grande largeur réalisable avec le gas "
            "disponible (effective_width_pct dans le JSON) ; le gas par défaut est porté à "
            f"{MIN_BASELINE_GAS_SOL} SOL pour couvrir le loyer d'une position large.",
            "Le capital vient du checkpoint et le gas est max(checkpoint, 0.3) ; utiliser --capital-sol "
            "et --gas-sol pour reproduire exactement l'ancien benchmark à 100 $ (1.19 + 0.20 SOL), "
            "sachant que fixed_range_20pct peut alors ne jamais ouvrir.",
            "Aucune promesse de rendement : ce harness compare des politiques dans un simulateur.",
        ],
    }
    report = build_report(meta, episodes, token_rows, errors)
    report = sanitize_for_json(report)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    out_path.write_text(payload, encoding="utf-8")
    print(f"JSON: {out_path}")
    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(eval_report.render_markdown(report), encoding="utf-8")
        print(f"Markdown: {markdown_path}")
    if args.csv is not None:
        eval_report.report_to_csv(report, args.csv)
        print(f"CSV: {args.csv}")

    print("=== Résumé (tous épisodes) ===", flush=True)
    for policy in policies:
        aggregate = report["overall"].get(policy, {})
        print(
            f"{policy:24s} n={aggregate.get('episodes', 0):5d} "
            f"PnL méd.={eval_report.fmt_pct(aggregate.get('pnl_pct_median')):>8s} "
            f"%prof={eval_report.fmt_plain_pct(aggregate.get('profitable_pct'), 1):>6s} "
            f"excès méd.={eval_report.fmt_pct(aggregate.get('excess_vs_hodl_pct_median')):>8s} "
            f"%>HODL={eval_report.fmt_plain_pct(aggregate.get('beats_hodl_pct'), 1):>6s}",
            flush=True,
        )
    print(f"runtime: {runtime:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
