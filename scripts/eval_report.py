"""Rend lisibles les rapports JSON produits par ``scripts/evaluate_selected.py``.

Le module expose des fonctions pures (``render_markdown``, ``report_to_csv``)
utilisables depuis l'evaluateur ou en CLI :

    python scripts/eval_report.py runs_agent/eval_xxx.json --out runs_agent/eval_xxx.md
    python scripts/eval_report.py runs_agent/*.json --out runs_agent/comparison.md

Il ne charge aucun modele et ne touche pas au dataset : il ne lit que des JSON
deja produits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from typing import Any, Iterable, Mapping, Sequence

DASH = "—"

POLICY_LABELS: dict[str, str] = {
    "transformer": "Transformer (sample)",
    "transformer_argmax": "Transformer (argmax)",
    "fixed_range_20pct": "Fixed range 20%",
    "periodic_1h": "Periodic 1h",
    "random": "Random",
    "hodl_token": "HODL 100% token",
    "no_trade": "No-trade 50/50",
}

POLICY_ORDER: tuple[str, ...] = (
    "transformer",
    "transformer_argmax",
    "fixed_range_20pct",
    "periodic_1h",
    "random",
    "no_trade",
    "hodl_token",
)


def policy_label(policy: str) -> str:
    """Nom lisible d'une politique."""
    return POLICY_LABELS.get(policy, policy)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def fmt(value: Any, digits: int = 2, signed: bool = False, suffix: str = "") -> str:
    """Formate un nombre, avec ``—`` pour les valeurs absentes/non finies."""
    if not _is_number(value):
        return DASH
    text = f"{float(value):+.{digits}f}" if signed else f"{float(value):.{digits}f}"
    return text + suffix


def fmt_pct(value: Any, digits: int = 2) -> str:
    """Pourcentage signe (PnL, exces, frais, IL)."""
    return fmt(value, digits=digits, signed=True, suffix="%")


def fmt_plain_pct(value: Any, digits: int = 1) -> str:
    """Pourcentage non signe (drawdown, temps sous l'eau, in-range)."""
    return fmt(value, digits=digits, suffix="%")


def fmt_seconds(value: Any) -> str:
    """Duree en secondes vers un libelle compact."""
    if not _is_number(value):
        return DASH
    seconds = float(value)
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.2f} h"


def _escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _get(mapping: Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    if not isinstance(mapping, Mapping):
        return default
    return mapping.get(key, default)


def report_policies(report: Mapping[str, Any]) -> list[str]:
    """Ordre stable des politiques presentes dans un rapport."""
    meta = _get(report, "meta", {}) or {}
    declared = meta.get("policies")
    if isinstance(declared, Sequence) and not isinstance(declared, (str, bytes)):
        ordered = [str(p) for p in declared if isinstance(p, str)]
        if ordered:
            return ordered
    overall = _get(report, "overall", {}) or {}
    if isinstance(overall, Mapping) and overall:
        known = [p for p in POLICY_ORDER if p in overall]
        rest = sorted(str(p) for p in overall if p not in known)
        return known + rest
    return []


def _pools(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    pools = report.get("by_pool", [])
    if isinstance(pools, list):
        return [p for p in pools if isinstance(p, Mapping)]
    if isinstance(pools, Mapping):
        return [p for p in pools.values() if isinstance(p, Mapping)]
    return []


def _segments(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    segments = report.get("by_segment", [])
    if isinstance(segments, list):
        return [s for s in segments if isinstance(s, Mapping)]
    if isinstance(segments, Mapping):
        return [s for s in segments.values() if isinstance(s, Mapping)]
    return []


def _overall(report: Mapping[str, Any], policy: str) -> Mapping[str, Any]:
    overall = _get(report, "overall", {}) or {}
    if isinstance(overall, Mapping):
        value = overall.get(policy)
        if isinstance(value, Mapping):
            return value
    return {}


def _equal_token(report: Mapping[str, Any], policy: str) -> Mapping[str, Any]:
    overall = _get(report, "overall_equal_token", {}) or {}
    if isinstance(overall, Mapping):
        value = overall.get(policy)
        if isinstance(value, Mapping):
            return value
    return {}


def checkpoint_config(report: Mapping[str, Any]) -> Mapping[str, Any]:
    """Configuration du checkpoint stockée dans ``meta.checkpoint_config``."""
    meta = _get(report, "meta", {}) or {}
    config = meta.get("checkpoint_config")
    return config if isinstance(config, Mapping) else {}


def checkpoint_layout_label(config: Mapping[str, Any] | None) -> str:
    """Résumé compact des flags du checkpoint pour les tableaux."""
    if not isinstance(config, Mapping) or not config:
        return DASH
    layout = config.get("layout")
    if isinstance(layout, str) and layout:
        return layout
    enabled = [
        name
        for name in ("features_v2", "widths_v2", "execution_model")
        if bool(config.get(name))
    ]
    return "+".join(enabled) if enabled else "legacy"


def _fmt_widths(widths: Any) -> str:
    if not isinstance(widths, Sequence) or isinstance(widths, (str, bytes)) or not widths:
        return DASH
    labels: list[str] = []
    for value in widths:
        if value is None:
            labels.append("1 bin")
        elif _is_number(value):
            labels.append(f"{100.0 * float(value):g} %")
        else:
            labels.append(str(value))
    return ", ".join(labels)


def _fmt_heads(heads: Any) -> str:
    if not isinstance(heads, Sequence) or isinstance(heads, (str, bytes)) or not heads:
        return DASH
    return "(" + ", ".join(str(int(size)) if _is_number(size) else str(size) for size in heads) + ")"


def _checkpoint_section(report: Mapping[str, Any]) -> list[str]:
    """Section détaillant la config et les dimensions du checkpoint."""
    meta = _get(report, "meta", {}) or {}
    config = checkpoint_config(report)
    if not config:
        if not meta.get("checkpoint"):
            return []
        return [
            "## Configuration du checkpoint",
            "",
            "Rapport antérieur à l'intégration v2 : la config et les dimensions du checkpoint "
            "ne sont pas renseignées dans ce JSON. Relancer `evaluate_selected.py` pour les obtenir.",
            "",
        ]
    n_features = config.get("n_features")
    feature_dim = config.get("feature_dim")
    if isinstance(config.get("dimensions_match"), bool):
        consistent = bool(config["dimensions_match"])
    else:
        consistent = _is_number(n_features) and _is_number(feature_dim) and int(n_features) == int(feature_dim)
    lines = ["## Configuration du checkpoint", ""]
    lines.append("| Champ | Valeur |")
    lines.append("|---|---|")
    lines.append(f"| Fichier | `{_escape(meta.get('checkpoint') or config.get('path', '?'))}` |")
    if isinstance(config.get("sha256"), str) and config["sha256"]:
        lines.append(f"| SHA-256 (16) | `{_escape(config['sha256'])}` |")
    lines.append(f"| Layout | `{_escape(checkpoint_layout_label(config))}` |")
    lines.append(
        f"| Features d'entrée | **{fmt(n_features, 0)}** "
        f"(attendu `{fmt(feature_dim, 0)}`, source `{_escape(config.get('n_features_source', '?'))}`) |"
    )
    lines.append(
        f"| Têtes d'action | `{_escape(_fmt_heads(config.get('action_head_sizes')))}` "
        f"(source `{_escape(config.get('head_sizes_source', '?'))}`) |"
    )
    lines.append(
        "| Flags | "
        f"`features_v2={config.get('features_v2')}` · "
        f"`widths_v2={config.get('widths_v2')}` · "
        f"`execution_model={config.get('execution_model')}` |"
    )
    lines.append(f"| Largeurs | {_escape(_fmt_widths(config.get('width_pcts')))} |")
    lines.append(
        f"| Décisions / ctx | {fmt(config.get('decisions'), 0)} / {fmt(config.get('ctx'), 0)} "
        f"({fmt(config.get('minutes_per_decision'), 0)} min) |"
    )
    lines.append(
        f"| Modèle | d_model={fmt(config.get('d_model'), 0)} · n_layers={fmt(config.get('n_layers'), 0)} · "
        f"n_heads={fmt(config.get('n_heads'), 0)} · ff_dim={fmt(config.get('ff_dim'), 0)} |"
    )
    lines.append(
        "| Cohérence des dimensions | "
        + ("**oui** (`n_features == feature_dim(EnvConfig)`)" if consistent else "**non** — évaluation invalide")
        + " |"
    )
    unknown = config.get("unknown_env_fields")
    if isinstance(unknown, Sequence) and not isinstance(unknown, (str, bytes)) and unknown:
        lines.append(f"| Champs env ignorés | `{_escape(', '.join(str(item) for item in unknown))}` |")
    warnings = config.get("warnings")
    if isinstance(warnings, Sequence) and not isinstance(warnings, (str, bytes)) and warnings:
        lines.append(f"| Avertissements | {_escape('; '.join(str(item) for item in warnings))} |")
    lines.append("")
    return lines


def _period(day_start: Any, day_end: Any, fallback_days: Any) -> str:
    if _is_number(day_start) and _is_number(day_end):
        return f"J+{float(day_start):.1f} → J+{float(day_end):.1f}"
    if _is_number(fallback_days):
        return f"{float(fallback_days):.1f} j"
    return DASH


def _header(report: Mapping[str, Any], title: str | None) -> list[str]:
    meta = _get(report, "meta", {}) or {}
    split = meta.get("split", "?")
    heading = title or f"Évaluation LP — split `{split}`"
    lines = [f"# {heading}", ""]
    dataset = meta.get("dataset", "?")
    checkpoint = meta.get("checkpoint") or "aucun (baselines seules)"
    sha = meta.get("checkpoint_sha256")
    checkpoint_text = f"`{checkpoint}`" + (f" (`{sha}`)" if sha else "")
    config = checkpoint_config(report)
    if config:
        config_text = (
            f"`{_escape(checkpoint_layout_label(config))}` · "
            f"entrée **{fmt(config.get('n_features'), 0)}** · "
            f"têtes `{_escape(_fmt_heads(config.get('action_head_sizes')))}`"
        )
    else:
        config_text = DASH
    fee_mode = str(meta.get("fee_mode", "?"))
    fee_note = {
        "tvl_cap": "part agent ≤ capital/(TVL+capital), hypothèse conservatrice",
        "range": "part agent = valeur position / liquidité du range (borne haute)",
        "perbin": "répartition du volume par bin traversé",
    }.get(fee_mode, "modèle de frais")
    lines.extend(
        [
            f"- **Dataset** : `{dataset}` (split `{split}`, {meta.get('n_tokens_ok', '?')} tokens évalués, "
            f"{meta.get('n_tokens_skipped', 0)} ignorés)",
            f"- **Checkpoint** : {checkpoint_text}",
            f"- **Configuration** : {config_text}",
            f"- **Folds** : {fmt(meta.get('segment_days'), 2)} j ({meta.get('segment_bars', '?')} bougies 5 min), "
            f"min {meta.get('min_segment_bars', '?')} bougies — walk-forward indépendant",
            f"- **Seeds** : {meta.get('seeds', '?')} (seed0={meta.get('seed0', '?')}), "
            f"{meta.get('n_episodes', '?')} épisodes",
            f"- **Capital initial** : {fmt(meta.get('capital_sol'), 4)} SOL de trading + "
            f"{fmt(meta.get('gas_sol'), 4)} SOL de gas = {fmt(meta.get('initial_sol'), 4)} SOL",
            f"- **Frais** : mode `{fee_mode}` ({fee_note}; volume réel × fee rate × part LP), "
            f"bins recentrés: {meta.get('recenter_bins', '?')}, background synthétique: {meta.get('synthetic_bg', '?')}",
            f"- **Device** : `{meta.get('device', '?')}` — runtime {fmt_seconds(meta.get('runtime_s'))}",
            "",
        ]
    )
    notes = meta.get("notes")
    if isinstance(notes, Sequence) and not isinstance(notes, (str, bytes)) and notes:
        lines.append("> " + " ".join(str(note) for note in notes))
        lines.append("")
    return lines


def _overall_tables(report: Mapping[str, Any], policies: Sequence[str]) -> list[str]:
    lines: list[str] = []
    lines.extend(["## Vue d'ensemble (tous épisodes)", ""])
    lines.append(
        "| Politique | Épisodes | PnL méd. | PnL moy. | PnL trim. 5-95 | % profitable | % négatif | "
        "Excès HODL méd. | % > HODL | Frais méd. | IL méd. |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for policy in policies:
        agg = _overall(report, policy)
        lines.append(
            "| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} | {9} | {10} |".format(
                _escape(policy_label(policy)),
                fmt(agg.get("episodes"), 0),
                fmt_pct(agg.get("pnl_pct_median")),
                fmt_pct(agg.get("pnl_pct_mean")),
                fmt_pct(agg.get("pnl_pct_trimmed_mean")),
                fmt_plain_pct(agg.get("profitable_pct"), 1),
                fmt_plain_pct(agg.get("negative_episodes_pct"), 1),
                fmt_pct(agg.get("excess_vs_hodl_pct_median")),
                fmt_plain_pct(agg.get("beats_hodl_pct"), 1),
                fmt_pct(agg.get("fees_pct_median")),
                fmt_pct(agg.get("il_pct_median")),
            )
        )
    lines.append("")

    lines.extend(["### Risque et activité", ""])
    lines.append(
        "| Politique | Repos méd. | In-range méd. | Position méd. | Largeur eff. méd. | Bins eff. méd. | Max DD méd. | "
        "Sous l'eau méd. | % breakeven atteint | Temps breakeven méd. |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for policy in policies:
        agg = _overall(report, policy)
        lines.append(
            "| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} | {9} |".format(
                _escape(policy_label(policy)),
                fmt(agg.get("repositions_median"), 1),
                fmt_plain_pct(agg.get("in_range_pct_median"), 1),
                fmt_plain_pct(agg.get("position_pct_median"), 1),
                fmt_plain_pct(agg.get("effective_width_pct_median"), 1),
                fmt(agg.get("effective_width_bins_median"), 1),
                fmt_plain_pct(agg.get("max_drawdown_pct_median"), 1),
                fmt_plain_pct(agg.get("underwater_pct_median"), 1),
                fmt_plain_pct(agg.get("breakeven_reached_pct"), 1),
                fmt(agg.get("time_to_breakeven_hours_median"), 2, suffix=" h"),
            )
        )
    lines.append("")

    lines.extend(["### Poids égal par pool", ""])
    lines.append(
        "| Politique | Pools | PnL méd. (pool) | % pools profitables | Excès méd. (pool) | % pools > HODL |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for policy in policies:
        agg = _equal_token(report, policy)
        lines.append(
            "| {0} | {1} | {2} | {3} | {4} | {5} |".format(
                _escape(policy_label(policy)),
                fmt(agg.get("pools"), 0),
                fmt_pct(agg.get("pnl_pct_median")),
                fmt_plain_pct(agg.get("profitable_pools_pct"), 1),
                fmt_pct(agg.get("excess_vs_hodl_pct_median")),
                fmt_plain_pct(agg.get("beats_hodl_pools_pct"), 1),
            )
        )
    lines.append("")
    return lines


def _segment_table(report: Mapping[str, Any], policies: Sequence[str]) -> list[str]:
    segments = _segments(report)
    if not segments:
        return []
    lines = ["## Walk-forward par fold", ""]
    lines.append("Chaque cellule : **excès médian vs HODL / % d'épisodes profitables**.")
    lines.append("")
    header = "| Fold | Période | Jours | Tokens | " + " | ".join(_escape(policy_label(p)) for p in policies) + " |"
    lines.append(header)
    lines.append("|---:|---|---:|---:|" + "---:|" * len(policies))
    for row in segments:
        cells = []
        by_policy = row.get("policies", {}) if isinstance(row.get("policies"), Mapping) else {}
        for policy in policies:
            agg = by_policy.get(policy, {}) if isinstance(by_policy, Mapping) else {}
            cells.append(
                f"{fmt_pct(agg.get('excess_vs_hodl_pct_median'))} / "
                f"{fmt_plain_pct(agg.get('profitable_pct'), 0)}"
            )
        lines.append(
            "| {0} | {1} | {2} | {3} | {4} |".format(
                fmt(row.get("segment"), 0),
                _period(row.get("day_start"), row.get("day_end"), row.get("days")),
                fmt(row.get("days"), 1),
                fmt(row.get("tokens"), 0),
                " | ".join(cells),
            )
        )
    lines.append("")
    return lines


def _pool_table(report: Mapping[str, Any], policies: Sequence[str]) -> list[str]:
    pools = _pools(report)
    if not pools:
        return []
    model_policy = next((p for p in policies if p.startswith("transformer")), None)
    lines = ["## Agrégats par pool", ""]
    header = (
        "| Token | Pool | Jours | Folds | "
        + " | ".join(_escape(policy_label(p)) + " (excès méd.)" for p in policies)
    )
    if model_policy is not None:
        header += " | Modèle % prof. | Modèle DD méd."
    header += " |"
    lines.append(header)
    lines.append("|---|---|---:|---:|" + "---:|" * len(policies) + ("---:|---:|" if model_policy else ""))
    ordered = sorted(pools, key=lambda row: str(row.get("name", "")).lower())
    for row in ordered:
        by_policy = row.get("policies", {}) if isinstance(row.get("policies"), Mapping) else {}
        cells = []
        for policy in policies:
            agg = by_policy.get(policy, {}) if isinstance(by_policy, Mapping) else {}
            cells.append(fmt_pct(agg.get("excess_vs_hodl_pct_median")))
        tail = ""
        if model_policy is not None:
            model = by_policy.get(model_policy, {}) if isinstance(by_policy, Mapping) else {}
            tail = f" | {fmt_plain_pct(model.get('profitable_pct'), 0)} | {fmt_plain_pct(model.get('max_drawdown_pct_median'), 1)}"
        lines.append(
            "| {0} | {1} | {2} | {3} | {4}{5} |".format(
                _escape(row.get("name", "?")),
                _escape(str(row.get("pool", ""))[:8]),
                fmt(row.get("days"), 1),
                fmt(row.get("segments"), 0),
                " | ".join(cells),
                tail,
            )
        )
    lines.append("")
    return lines


def _top_bottom_table(report: Mapping[str, Any], policies: Sequence[str]) -> list[str]:
    model_policy = next((p for p in policies if p.startswith("transformer")), None)
    if model_policy is None:
        return []
    rows = []
    for row in _pools(report):
        by_policy = row.get("policies", {}) if isinstance(row.get("policies"), Mapping) else {}
        agg = by_policy.get(model_policy, {}) if isinstance(by_policy, Mapping) else {}
        value = agg.get("excess_vs_hodl_pct_median")
        if _is_number(value):
            rows.append((float(value), row, agg))
    if not rows:
        return []
    rows.sort(key=lambda item: item[0], reverse=True)
    selected = rows[:5] + (rows[-5:] if len(rows) > 5 else [])
    lines = [f"## Meilleurs et pires tokens — {_escape(policy_label(model_policy))}", ""]
    lines.append("| Token | Excès méd. | PnL méd. | % profitable | Max DD méd. | Frais méd. | IL méd. |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    seen: set[str] = set()
    for _, row, agg in selected:
        key = str(row.get("pool", row.get("name", "")))
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            "| {0} | {1} | {2} | {3} | {4} | {5} | {6} |".format(
                _escape(row.get("name", "?")),
                fmt_pct(agg.get("excess_vs_hodl_pct_median")),
                fmt_pct(agg.get("pnl_pct_median")),
                fmt_plain_pct(agg.get("profitable_pct"), 0),
                fmt_plain_pct(agg.get("max_drawdown_pct_median"), 1),
                fmt_pct(agg.get("fees_pct_median")),
                fmt_pct(agg.get("il_pct_median")),
            )
        )
    lines.append("")
    return lines


def _errors_section(report: Mapping[str, Any]) -> list[str]:
    errors = report.get("errors", [])
    if not isinstance(errors, list) or not errors:
        return []
    lines = ["## Erreurs et tokens ignorés", ""]
    lines.append("| Token | Pool | Fold | Politique | Erreur |")
    lines.append("|---|---|---:|---|---|")
    for error in errors[:50]:
        if not isinstance(error, Mapping):
            continue
        lines.append(
            "| {0} | {1} | {2} | {3} | {4} |".format(
                _escape(error.get("name", "?")),
                _escape(str(error.get("pool", "?"))[:16]),
                fmt(error.get("segment"), 0),
                _escape(error.get("policy", "?")),
                _escape(str(error.get("error", "?"))[:160]),
            )
        )
    if len(errors) > 50:
        lines.append(f"| … | | | | {len(errors) - 50} erreurs supplémentaires dans le JSON |")
    lines.append("")
    return lines


def _limits_section(report: Mapping[str, Any]) -> list[str]:
    meta = _get(report, "meta", {}) or {}
    configured = meta.get("limits")
    lines = ["## Limites et lecture des résultats", ""]
    has_configured = isinstance(configured, Sequence) and not isinstance(configured, (str, bytes)) and bool(configured)
    if has_configured:
        for item in configured:
            lines.append(f"- {item}")
    else:
        lines.extend(
            [
                "- Fenêtres **post-ATH** : biais de sélection baissier ; les PnL absolus ne sont pas une "
                "performance attendue sur un flux de tokens arbitraire.",
                "- La liquidité concurrente est un **snapshot on-chain statique** (recentré au début de chaque "
                "fold), pas l'historique réel des BinArray. Les parts de frais sont donc approximatives.",
                "- Les frais sont estimés en **champ moyen** (volume × fee rate × part LP × part agent × overlap), "
                "sans carnet d'ordres ni MEV ; le slippage et les transactions échouées ne sont pas modélisés.",
                "- Les folds sont **indépendants** : le capital est réinitialisé à chaque fold, il n'y a pas de "
                "compounding ni de positions transportées d'un fold à l'autre.",
            ]
        )
    lines.append(
        "- Les tokens du split `test` incluent des tokens benchmark exclus du train ; vérifier le manifest "
        "avant toute conclusion."
    )
    if not has_configured:
        lines.append("- **Aucune promesse de rendement** : ce harness sert à comparer des politiques dans un simulateur.")
    lines.append("")
    return lines


def render_markdown(report: Mapping[str, Any], title: str | None = None) -> str:
    """Rend un rapport JSON en Markdown lisible."""
    policies = report_policies(report)
    lines = _header(report, title)
    lines.extend(_checkpoint_section(report))
    if policies:
        lines.extend(_overall_tables(report, policies))
        lines.extend(_segment_table(report, policies))
        lines.extend(_pool_table(report, policies))
        lines.extend(_top_bottom_table(report, policies))
    else:
        lines.extend(["Aucune politique agrégée dans ce rapport.", ""])
    lines.extend(_errors_section(report))
    lines.extend(_limits_section(report))
    return "\n".join(lines).rstrip() + "\n"


def render_comparison(reports: Sequence[Mapping[str, Any]]) -> str:
    """Rend une comparaison compacte de plusieurs rapports (checkpoints)."""
    lines = ["# Comparaison d'évaluations", ""]
    lines.append(
        "| Checkpoint | Config | Entrée | Têtes | Split | Frais | Politique | Épisodes | PnL méd. | "
        "% profitable | Excès méd. | % > HODL |"
    )
    lines.append("|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|")
    for report in reports:
        meta = _get(report, "meta", {}) or {}
        config = checkpoint_config(report)
        checkpoint = pathlib.Path(str(meta.get("checkpoint") or "baselines")).name
        layout = checkpoint_layout_label(config)
        n_features = config.get("n_features")
        heads = _fmt_heads(config.get("action_head_sizes")) if config else DASH
        for policy in report_policies(report):
            agg = _overall(report, policy)
            lines.append(
                "| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} | {9} | {10} | {11} |".format(
                    _escape(checkpoint),
                    _escape(layout),
                    fmt(n_features, 0),
                    _escape(heads),
                    _escape(meta.get("split", "?")),
                    _escape(meta.get("fee_mode", "?")),
                    _escape(policy_label(policy)),
                    fmt(agg.get("episodes"), 0),
                    fmt_pct(agg.get("pnl_pct_median")),
                    fmt_plain_pct(agg.get("profitable_pct"), 1),
                    fmt_pct(agg.get("excess_vs_hodl_pct_median")),
                    fmt_plain_pct(agg.get("beats_hodl_pct"), 1),
                )
            )
    lines.append("")
    lines.extend(_limits_section({}))
    return "\n".join(lines).rstrip() + "\n"


CSV_FIELDS: tuple[str, ...] = (
    "checkpoint",
    "split",
    "token",
    "pool",
    "policy",
    "episodes",
    "pnl_pct_median",
    "pnl_pct_mean",
    "pnl_pct_trimmed_mean",
    "pnl_pct_p05",
    "pnl_pct_p95",
    "profitable_pct",
    "negative_episodes_pct",
    "excess_vs_hodl_pct_median",
    "excess_vs_hodl_pct_mean",
    "beats_hodl_pct",
    "fees_pct_median",
    "il_pct_median",
    "repositions_median",
    "in_range_pct_median",
    "position_pct_median",
    "max_drawdown_pct_median",
    "underwater_pct_median",
    "breakeven_reached_pct",
    "time_to_breakeven_hours_median",
    "effective_width_pct_median",
    "effective_width_bins_median",
    "fee_share_cap_pct_median",
    "checkpoint_layout",
    "checkpoint_n_features",
    "checkpoint_action_head_sizes",
    "features_v2",
    "widths_v2",
    "execution_model",
)


def report_to_csv(report: Mapping[str, Any], path: pathlib.Path) -> None:
    """Ecrit les agrégats par pool/politique dans un CSV plat."""
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = _get(report, "meta", {}) or {}
    config = checkpoint_config(report)
    policies = report_policies(report)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for pool in _pools(report):
            by_policy = pool.get("policies", {}) if isinstance(pool.get("policies"), Mapping) else {}
            for policy in policies:
                agg = by_policy.get(policy, {}) if isinstance(by_policy, Mapping) else {}
                row = {
                    "checkpoint": meta.get("checkpoint") or "",
                    "split": meta.get("split", ""),
                    "token": pool.get("name", ""),
                    "pool": pool.get("pool", ""),
                    "policy": policy,
                }
                for field in CSV_FIELDS[5:]:
                    if field.startswith("checkpoint_") or field in {"features_v2", "widths_v2", "execution_model"}:
                        continue
                    row[field] = agg.get(field, agg.get(field.replace("_median", ""), ""))
                row["checkpoint_layout"] = checkpoint_layout_label(config) if config else ""
                row["checkpoint_n_features"] = config.get("n_features", "")
                row["checkpoint_action_head_sizes"] = _fmt_heads(config.get("action_head_sizes")) if config else ""
                row["features_v2"] = config.get("features_v2", "")
                row["widths_v2"] = config.get("widths_v2", "")
                row["execution_model"] = config.get("execution_model", "")
                writer.writerow(row)


def _load_reports(paths: Iterable[pathlib.Path]) -> list[dict[str, Any]]:
    reports = []
    for path in paths:
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: le rapport doit être un objet JSON")
        reports.append(payload)
    return reports


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=pathlib.Path, help="un ou plusieurs JSON de evaluate_selected.py")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Markdown de sortie (stdout si absent)")
    parser.add_argument("--csv", type=pathlib.Path, default=None, help="CSV plat optionnel")
    parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args(argv)

    try:
        reports = _load_reports(args.inputs)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"erreur de lecture: {error}", file=sys.stderr)
        return 2
    if not reports:
        print("aucun rapport", file=sys.stderr)
        return 2

    markdown = render_markdown(reports[0], title=args.title) if len(reports) == 1 else render_comparison(reports)
    if args.out is None:
        print(markdown)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
        print(f"Markdown: {args.out}")
    if args.csv is not None:
        if len(reports) != 1:
            print("--csv n'est supporté que pour un seul rapport", file=sys.stderr)
            return 2
        report_to_csv(reports[0], args.csv)
        print(f"CSV: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
