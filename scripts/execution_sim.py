"""Simulation des couts d'execution sur un pool DLMM.

Le moteur DLMM fournit les notionnels reels (depots, retraits, frais) sur une
trajectoire de prix synthetique. La couche ``meteora_lp/execution.py`` facture
ensuite, pour chaque action :

- les signatures et la priority fee (plusieurs scenarios de prix) ;
- les loyers de position (remboursables) et de BinArray (irrecuperables) ;
- le slippage adverse lie a la latence ;
- les transactions echouees et les retries.

La meme trajectoire et le meme seed sont rejoues pour chaque scenario : seules
la priority fee (et donc les frais) changent. Les tirages d'echec et de
slippage sont identiques d'un scenario a l'autre, ce qui isole l'effet du prix
paye. Les couts d'execution ne modifient pas l'etat du pool (hypothese de
simulation) : les frais bruts et le PnL LP vs HODL sont ceux du moteur.

Usage :
  python scripts/execution_sim.py --days 1 --capital-sol 20 --tvl-sol 200
  python scripts/execution_sim.py --fee-mode both \
      --priority-scenarios 1000,100000,1000000,5000000 --out runs_agent/execution_sim.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.chain import LAMPORTS_PER_SOL  # noqa: E402
from meteora_lp.dlmm.pool import LbPool, PoolParams  # noqa: E402
from meteora_lp.dlmm.position import Position  # noqa: E402
from meteora_lp.dlmm.qmath import FEE_PRECISION, bin_array_index  # noqa: E402
from meteora_lp.execution import (  # noqa: E402
    ExecutionAction,
    ExecutionConfig,
    position_notional_lamports,
    simulate_action,
)
from meteora_lp.presets import PRESETS, Preset  # noqa: E402

HUGE_AMOUNT = 1 << 62
BACKGROUND_BINS = 70


@dataclass(frozen=True)
class ExecEvent:
    """Evenement d'execution genere par la simulation du pool."""

    step: int
    action: ExecutionAction
    notional_lamports: int
    new_bin_arrays: int
    timestamp: float
    note: str


@dataclass(frozen=True)
class Workload:
    """Trajectoire d'actions et economie brute du pool (avant couts d'execution)."""

    fee_mode: str
    events: tuple[ExecEvent, ...]
    capital_lamports: int
    final_value_lamports: int
    hodl_value_lamports: int
    fee_income_lamports: int
    initial_price_raw: float
    final_price_raw: float
    repositions: int
    claims: int
    compounds: int
    swaps: int
    preset_name: str
    bin_step: int
    base_fee_rate: int

    @property
    def gross_pnl_lamports(self) -> int:
        return self.final_value_lamports - self.capital_lamports

    @property
    def lp_vs_hodl_lamports(self) -> int:
        return self.final_value_lamports - self.hodl_value_lamports

    def to_dict(self) -> dict[str, object]:
        return {
            "fee_mode": self.fee_mode,
            "events": [asdict(event) | {"action": event.action.value} for event in self.events],
            "event_count": len(self.events),
            "capital_sol": self.capital_lamports / LAMPORTS_PER_SOL,
            "final_value_sol": self.final_value_lamports / LAMPORTS_PER_SOL,
            "hodl_value_sol": self.hodl_value_lamports / LAMPORTS_PER_SOL,
            "gross_pnl_sol": self.gross_pnl_lamports / LAMPORTS_PER_SOL,
            "lp_vs_hodl_sol": self.lp_vs_hodl_lamports / LAMPORTS_PER_SOL,
            "fee_income_sol": self.fee_income_lamports / LAMPORTS_PER_SOL,
            "initial_price_raw": self.initial_price_raw,
            "final_price_raw": self.final_price_raw,
            "repositions": self.repositions,
            "claims": self.claims,
            "compounds": self.compounds,
            "swaps": self.swaps,
            "preset_name": self.preset_name,
            "bin_step": self.bin_step,
            "base_fee_rate": self.base_fee_rate,
        }


def bin_of_price(price_raw: float, bin_step: int) -> int:
    return int(math.floor(math.log(price_raw) / math.log1p(bin_step / 1e4)))


def pick_preset(bin_step: int) -> Preset:
    exact = [preset for preset in PRESETS if preset.bin_step == bin_step]
    if exact:
        return exact[0]
    return min(PRESETS, key=lambda preset: abs(preset.bin_step - bin_step))


def width_bins_for(width_pct: float, bin_step: int) -> int:
    step = math.log1p(bin_step / 1e4)
    return max(2, min(70, int(math.ceil(math.log1p(width_pct) / step))))


def token_value_lamports(amount_x: int, amount_y: int, price_raw: float) -> int:
    """Valeur Y de montants bruts au prix (flottant) du pool."""
    return int(round(amount_x * price_raw)) + amount_y


def new_bin_arrays(lower: int, upper: int, initialized: set[int]) -> list[int]:
    indices = set(range(bin_array_index(lower), bin_array_index(upper) + 1))
    return sorted(indices - initialized)


def open_position(
    pool: LbPool,
    wallet_x: int,
    wallet_y: int,
    width_bins: int,
    shape: str,
    initialized: set[int],
) -> tuple[Position | None, int, int, list[int]]:
    """Ouvre et finance une position adaptee a la composition du wallet.

    Un wallet desequilibre ne peut pas financer un range centre sans swap :
    le cote rare plafonne le depot. On choisit donc un range centre si le
    wallet est equilibre, sinon un range one-sided du cote dominant (Y sous le
    prix, X au-dessus), ce qui garde le capital deploye.
    """
    active = pool.active_id
    price = max(pool.price_float(), 1e-18)
    value_x = wallet_x * price
    value_y = float(wallet_y)
    total = value_x + value_y
    ratio_y = value_y / total if total > 0 else 0.5
    if 0.25 <= ratio_y <= 0.75:
        lower = active - width_bins // 2  # range centre
    elif ratio_y > 0.75:
        lower = active - width_bins  # range sous le prix, finance en Y
    else:
        lower = active + 1  # range au-dessus, finance en X
    position = Position.open(lower, width_bins)
    arrays = new_bin_arrays(lower, position.upper_bin_id, initialized)
    used_x, used_y = position.deposit(pool, wallet_x, wallet_y, shape)
    if used_x == 0 and used_y == 0:
        return None, 0, 0, []
    initialized.update(
        range(bin_array_index(lower), bin_array_index(position.upper_bin_id) + 1)
    )
    return position, used_x, used_y, arrays


def recenter_background(
    pool: LbPool,
    background: Position | None,
    background_x: int,
    background_y: int,
    initialized: set[int],
) -> tuple[Position | None, int, int]:
    """Recentre la liquidite concurrente (autres LP) autour du prix."""
    if background is not None:
        out_x, out_y = background.withdraw_all(pool)
        fee_x, fee_y = background.claim_fees(pool)
        background_x += out_x + fee_x
        background_y += out_y + fee_y
    lower = pool.active_id - BACKGROUND_BINS // 2
    position = Position.open(lower, BACKGROUND_BINS)
    used_x, used_y = position.deposit(pool, background_x, background_y, "spot")
    if used_x == 0 and used_y == 0:
        return None, background_x, background_y
    initialized.update(
        range(bin_array_index(lower), bin_array_index(position.upper_bin_id) + 1)
    )
    return position, background_x - used_x, background_y - used_y


def arbitrage(pool: LbPool, price_raw: float, timestamp: int) -> int:
    """Deplace la bin active vers le prix externe, comme les arbitragistes."""
    pool_price = max(pool.price_float(), 1e-18)
    gap = math.log(price_raw / pool_price)
    fee_fraction = pool.total_fee_rate() / FEE_PRECISION
    if abs(gap) <= fee_fraction:
        return 0
    target = bin_of_price(price_raw, pool.params.bin_step)
    if target == pool.active_id:
        return 0
    result = pool.swap(HUGE_AMOUNT, target < pool.active_id, timestamp, stop_bin_id=target)
    return result.bins_crossed


def build_price_path(args: argparse.Namespace, decisions: int) -> np.ndarray:
    rng = np.random.default_rng(args.seed + 1)
    returns = rng.normal(0.0, args.sigma, decisions)
    jumps = rng.random(decisions) < args.jump_prob
    if jumps.any():
        returns[jumps] += rng.normal(0.0, args.jump_sigma, int(jumps.sum()))
    return np.exp(np.cumsum(returns))


def build_workload(args: argparse.Namespace, fee_mode: str) -> Workload:
    """Simule un pool et enregistre les actions d'une strategie de reference."""
    decisions = max(1, int(round(args.days * 1440.0 / args.minutes_per_decision)))
    preset = pick_preset(args.bin_step)
    if preset.bin_step == args.bin_step:
        params: PoolParams = preset.params()
        preset_name = preset.name
    else:
        # Pas de preset pour ce bin step : on garde la famille de frais du
        # preset bin100 et on ne change que le pas.
        params = replace(PRESETS[0].params(), bin_step=args.bin_step)
        preset_name = f"custom_bin{args.bin_step}"
    initialized: set[int] = set()
    price_path = build_price_path(args, decisions)
    rng = np.random.default_rng(args.seed)

    capital = int(args.capital_sol * LAMPORTS_PER_SOL)
    tvl = int(args.tvl_sol * LAMPORTS_PER_SOL)
    pool = LbPool(params, active_id=0, now=0)
    background: Position | None = None
    background_x = background_y = 0
    if tvl > 0:
        background_x = tvl // 2
        background_y = tvl - background_x
        background, background_x, background_y = recenter_background(
            pool, None, background_x, background_y, initialized
        )

    wallet_x = capital // 2
    wallet_y = capital - wallet_x
    width_bins = width_bins_for(args.width_pct, params.bin_step)
    position, used_x, used_y, arrays = open_position(
        pool, wallet_x, wallet_y, width_bins, args.shape, initialized
    )
    if position is None:
        raise SystemExit("ouverture initiale impossible : capital ou liquidite insuffisants")
    wallet_x -= used_x
    wallet_y -= used_y
    events = [
        ExecEvent(
            0,
            ExecutionAction.OPEN,
            position_notional_lamports(position, pool),
            len(arrays),
            0.0,
            f"open width={width_bins} bins",
        )
    ]
    repositions = claims = compounds = swaps = 0
    fee_income = 0
    claim_steps = max(1, int(round(args.claim_minutes / args.minutes_per_decision)))
    rebalance_steps = max(1, int(round(args.rebalance_minutes / args.minutes_per_decision)))
    # Decaler les claims entre deux repositions pour ne pas payer un claim
    # immediatement suivi d'un close qui reclame de toute facon les frais.
    claim_offset = claim_steps // 2
    background_steps = max(1, int(round(60.0 / args.minutes_per_decision)))
    min_claim = int(args.min_claim_sol * LAMPORTS_PER_SOL)
    swaps_per_decision = max(0, args.swaps_per_decision)
    volume_per_swap = (
        args.volume_sol_per_decision * LAMPORTS_PER_SOL / swaps_per_decision
        if swaps_per_decision
        else 0.0
    )

    for step in range(decisions):
        timestamp = int(step * args.minutes_per_decision * 60)
        if step > 0 and step % background_steps == 0:
            background, background_x, background_y = recenter_background(
                pool, background, background_x, background_y, initialized
            )

        if swaps_per_decision:
            count = int(rng.poisson(swaps_per_decision))
            if count:
                sizes = rng.lognormal(mean=0.0, sigma=0.8, size=count) * volume_per_swap
                buys = rng.random(count) < 0.5
                for index in range(count):
                    amount = max(1, int(sizes[index]))
                    # buy = achete X (swap_for_y=False), sell = vend X.
                    pool.swap(amount, not bool(buys[index]), timestamp + index)
                    swaps += 1

        arbitrage(pool, float(price_path[step]), timestamp + 59)

        if (
            step > 0
            and step >= claim_offset
            and (step - claim_offset) % claim_steps == 0
            and position is not None
            and fee_mode != "none"
        ):
            pending_x, pending_y = position.peek_pending_fees(pool)
            pending_value = token_value_lamports(
                pending_x, pending_y, pool.price_float()
            )
            if pending_value >= min_claim:
                fee_x, fee_y = position.claim_fees(pool)
                claimed_value = token_value_lamports(fee_x, fee_y, pool.price_float())
                fee_income += claimed_value
                if fee_mode == "compound":
                    used_fee_x, used_fee_y = position.deposit(pool, fee_x, fee_y, args.shape)
                    wallet_x += fee_x - used_fee_x
                    wallet_y += fee_y - used_fee_y
                    notional = token_value_lamports(
                        used_fee_x, used_fee_y, pool.price_float()
                    )
                    events.append(
                        ExecEvent(
                            step,
                            ExecutionAction.COMPOUND,
                            notional,
                            0,
                            timestamp,
                            "compound des frais",
                        )
                    )
                    compounds += 1
                else:
                    wallet_x += fee_x
                    wallet_y += fee_y
                    events.append(
                        ExecEvent(
                            step,
                            ExecutionAction.CLAIM,
                            claimed_value,
                            0,
                            timestamp,
                            "claim des frais",
                        )
                    )
                    claims += 1

        if step > 0 and step % rebalance_steps == 0 and position is not None:
            out_x, out_y = position.withdraw_all(pool)
            fee_x, fee_y = position.claim_fees(pool)
            wallet_x += out_x + fee_x
            wallet_y += out_y + fee_y
            closed_value = token_value_lamports(
                out_x + fee_x, out_y + fee_y, pool.price_float()
            )
            fee_income += token_value_lamports(fee_x, fee_y, pool.price_float())
            position = None
            opened, used_x, used_y, arrays = open_position(
                pool, wallet_x, wallet_y, width_bins, args.shape, initialized
            )
            if opened is None:
                events.append(
                    ExecEvent(
                        step,
                        ExecutionAction.WITHDRAW,
                        closed_value,
                        0,
                        timestamp,
                        "reposition avortee : retrait",
                    )
                )
            else:
                wallet_x -= used_x
                wallet_y -= used_y
                position = opened
                events.append(
                    ExecEvent(
                        step,
                        ExecutionAction.REPOSITION,
                        position_notional_lamports(position, pool),
                        len(arrays),
                        timestamp,
                        "reposition",
                    )
                )
                repositions += 1

    final_price = float(price_path[-1])
    if position is not None:
        out_x, out_y = position.withdraw_all(pool)
        fee_x, fee_y = position.claim_fees(pool)
        wallet_x += out_x + fee_x
        wallet_y += out_y + fee_y
        final_value = token_value_lamports(out_x + fee_x, out_y + fee_y, final_price)
        fee_income += token_value_lamports(fee_x, fee_y, final_price)
        events.append(
            ExecEvent(
                decisions,
                ExecutionAction.WITHDRAW,
                final_value,
                0,
                decisions * args.minutes_per_decision * 60.0,
                "retrait final",
            )
        )

    final_value = token_value_lamports(wallet_x, wallet_y, final_price)
    hodl_value = token_value_lamports(capital // 2, capital - capital // 2, final_price)
    return Workload(
        fee_mode=fee_mode,
        events=tuple(events),
        capital_lamports=capital,
        final_value_lamports=final_value,
        hodl_value_lamports=hodl_value,
        fee_income_lamports=fee_income,
        initial_price_raw=1.0,
        final_price_raw=final_price,
        repositions=repositions,
        claims=claims,
        compounds=compounds,
        swaps=swaps,
        preset_name=preset_name,
        bin_step=params.bin_step,
        base_fee_rate=params.base_fee_rate,
    )


def replay(
    workload: Workload,
    config: ExecutionConfig,
    seed: int,
) -> dict[str, object]:
    """Rejoue les evenements avec une config d'execution et agrege les couts."""
    rng = np.random.default_rng(seed)
    results = []
    for event in workload.events:
        result = simulate_action(
            config,
            event.action,
            event.notional_lamports,
            event.new_bin_arrays,
            rng=rng,
            timestamp=event.timestamp,
        )
        results.append((event, result))

    totals = {
        "events": len(results),
        "successful": sum(1 for _, result in results if result.success),
        "failed": sum(1 for _, result in results if not result.success),
        "failed_attempts": sum(result.failed_attempts for _, result in results),
        "attempts": sum(result.attempts for _, result in results),
        "retries": sum(result.attempts - 1 for _, result in results),
        "tx_fee_lamports": sum(result.tx_fee_lamports for _, result in results),
        "priority_lamports": sum(result.priority_lamports for _, result in results),
        "signature_lamports": sum(result.signature_lamports for _, result in results),
        "rent_paid_lamports": sum(result.rent_paid_lamports for _, result in results),
        "rent_refunded_lamports": sum(
            result.rent_refunded_lamports for _, result in results
        ),
        "sunken_rent_lamports": sum(result.sunken_rent_lamports for _, result in results),
        "slippage_lamports": sum(result.slippage_lamports for _, result in results),
        "cost_lamports": sum(result.cost_lamports for _, result in results),
        "notional_lamports": sum(result.notional_lamports for _, result in results),
        "latency_ms": sum(result.latency_ms for _, result in results),
    }
    by_action: dict[str, dict[str, object]] = {}
    for action in ExecutionAction:
        subset = [result for event, result in results if event.action is action]
        if not subset:
            continue
        by_action[action.value] = {
            "events": len(subset),
            "failed": sum(1 for result in subset if not result.success),
            "cost_lamports": sum(result.cost_lamports for result in subset),
            "mean_cost_lamports": sum(result.cost_lamports for result in subset) / len(subset),
            "tx_fee_lamports": sum(result.tx_fee_lamports for result in subset),
            "slippage_lamports": sum(result.slippage_lamports for result in subset),
        }

    cost = int(totals["cost_lamports"])
    notional = int(totals["notional_lamports"])
    fee_income = workload.fee_income_lamports
    lp_vs_hodl = workload.lp_vs_hodl_lamports
    economics = {
        "gross_pnl_sol": workload.gross_pnl_lamports / LAMPORTS_PER_SOL,
        "lp_vs_hodl_sol": lp_vs_hodl / LAMPORTS_PER_SOL,
        "fee_income_sol": fee_income / LAMPORTS_PER_SOL,
        "execution_cost_sol": cost / LAMPORTS_PER_SOL,
        "net_vs_hodl_sol": (lp_vs_hodl - cost) / LAMPORTS_PER_SOL,
        "cost_pct_capital": 100.0 * cost / max(workload.capital_lamports, 1),
        "cost_pct_fee_income": 100.0 * cost / fee_income if fee_income > 0 else None,
        "cost_per_event_sol": cost / LAMPORTS_PER_SOL / max(len(results), 1),
        "notional_sol": notional / LAMPORTS_PER_SOL,
        "realized_slippage_bps": (
            10_000.0 * int(totals["slippage_lamports"]) / notional if notional > 0 else None
        ),
        "priority_share_pct": (
            100.0 * int(totals["priority_lamports"]) / cost if cost > 0 else None
        ),
        "slippage_share_pct": (
            100.0 * int(totals["slippage_lamports"]) / cost if cost > 0 else None
        ),
        "rent_share_pct": (
            100.0 * int(totals["sunken_rent_lamports"]) / cost if cost > 0 else None
        ),
    }
    totals_sol = {
        "tx_fee_sol": totals["tx_fee_lamports"] / LAMPORTS_PER_SOL,
        "priority_sol": totals["priority_lamports"] / LAMPORTS_PER_SOL,
        "signature_sol": totals["signature_lamports"] / LAMPORTS_PER_SOL,
        "sunken_rent_sol": totals["sunken_rent_lamports"] / LAMPORTS_PER_SOL,
        "slippage_sol": totals["slippage_lamports"] / LAMPORTS_PER_SOL,
        "notional_sol": totals["notional_lamports"] / LAMPORTS_PER_SOL,
        "cost_sol": cost / LAMPORTS_PER_SOL,
    }
    return {
        "priority_micro_lamports_per_cu": config.priority_micro_lamports_per_cu,
        "totals": totals | totals_sol,
        "by_action": by_action,
        "economics": economics,
    }


def parse_priorities(text: str) -> list[float]:
    values: list[float] = []
    for part in text.split(","):
        if not part.strip():
            continue
        try:
            value = float(part)
        except ValueError as exc:
            raise SystemExit(f"priority invalide: {part!r}") from exc
        if not math.isfinite(value) or value < 0.0:
            raise SystemExit(f"priority invalide: {part!r}")
        values.append(value)
    if not values:
        raise SystemExit("--priority-scenarios est vide")
    return sorted(set(values))


def make_config(args: argparse.Namespace, priority: float) -> ExecutionConfig:
    max_slippage = min(
        10_000.0,
        max(
            100.0,
            args.slippage_bps + 5.0 * args.slippage_sigma_bps + 1.0,
            args.withdraw_slippage_bps + 1.0,
        ),
    )
    try:
        return ExecutionConfig(
            priority_micro_lamports_per_cu=priority,
            slippage_bps=args.slippage_bps,
            slippage_sigma_bps=args.slippage_sigma_bps,
            slippage_bps_per_second=args.slippage_bps_per_second,
            max_slippage_bps=max_slippage,
            withdraw_slippage_bps=args.withdraw_slippage_bps,
            claim_slippage_bps=0.0,
            compound_slippage_bps=None,
            failure_probability=args.failure_prob,
            retry_attempts=args.retries,
            retry_priority_multiplier=args.retry_multiplier,
            latency_ms=args.latency_ms,
            latency_jitter_ms=args.latency_jitter_ms,
            compute_unit_buffer=args.compute_unit_buffer,
            charge_fee_on_failure=not args.no_fee_on_failure,
        )
    except ValueError as exc:
        raise SystemExit(f"configuration d'execution invalide: {exc}") from exc


def print_workload(workload: Workload) -> None:
    print(
        f"Pool {workload.preset_name} (bin_step={workload.bin_step}, "
        f"base={100.0 * workload.base_fee_rate / FEE_PRECISION:.3f}%) | "
        f"{len(workload.events)} actions | {workload.swaps} swaps"
    )
    print(
        f"Capital {workload.capital_lamports / LAMPORTS_PER_SOL:.2f} SOL | "
        f"repositions {workload.repositions} | claims {workload.claims} | "
        f"compounds {workload.compounds} | frais bruts "
        f"{workload.fee_income_lamports / LAMPORTS_PER_SOL:+.4f} SOL | "
        f"LP vs HODL {workload.lp_vs_hodl_lamports / LAMPORTS_PER_SOL:+.4f} SOL"
    )


def print_table(rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    header = (
        f"{'scenario':<12} {'prio/CU':>11} {'cout SOL':>10} {'frais':>10} "
        f"{'slip':>9} {'loyer':>9} {'echecs':>7} {'retries':>8} {'net/HODL':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        totals = row["totals"]  # type: ignore[index]
        economics = row["economics"]  # type: ignore[index]
        print(
            f"{row['name']:<12} {row['priority_micro_lamports_per_cu']:>11.0f} "  # type: ignore[index]
            f"{totals['cost_sol']:>10.6f} {totals['tx_fee_sol']:>10.6f} "  # type: ignore[index]
            f"{totals['slippage_sol']:>9.6f} {totals['sunken_rent_sol']:>9.6f} "  # type: ignore[index]
            f"{totals['failed']:>7d} {totals['retries']:>8d} "  # type: ignore[index]
            f"{economics['net_vs_hodl_sol']:>10.6f}"  # type: ignore[index]
        )
    print()


def json_safe(value: object) -> object:
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--days", type=float, default=1.0)
    parser.add_argument("--minutes-per-decision", type=int, default=5)
    parser.add_argument("--capital-sol", type=float, default=20.0)
    parser.add_argument("--tvl-sol", type=float, default=200.0)
    parser.add_argument("--bin-step", type=int, default=100)
    parser.add_argument("--width-pct", type=float, default=0.02)
    parser.add_argument("--shape", choices=("spot", "curve", "bidask"), default="spot")
    parser.add_argument("--sigma", type=float, default=0.004, help="vol par decision (log)")
    parser.add_argument("--jump-prob", type=float, default=0.005)
    parser.add_argument("--jump-sigma", type=float, default=0.02)
    parser.add_argument("--swaps-per-decision", type=int, default=4)
    parser.add_argument("--volume-sol-per-decision", type=float, default=2.0)
    parser.add_argument("--rebalance-minutes", type=float, default=120.0)
    parser.add_argument("--claim-minutes", type=float, default=360.0)
    parser.add_argument("--min-claim-sol", type=float, default=0.001)
    parser.add_argument("--fee-mode", choices=("claim", "compound", "none", "both"), default="claim")
    parser.add_argument(
        "--priority-scenarios",
        type=str,
        default="1000,10000,100000,1000000,5000000",
        help="liste de prix en micro-lamports par CU",
    )
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    parser.add_argument("--slippage-sigma-bps", type=float, default=2.0)
    parser.add_argument("--slippage-bps-per-second", type=float, default=0.0)
    parser.add_argument("--withdraw-slippage-bps", type=float, default=0.0)
    parser.add_argument("--failure-prob", type=float, default=0.02)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-multiplier", type=float, default=1.5)
    parser.add_argument("--latency-ms", type=float, default=400.0)
    parser.add_argument("--latency-jitter-ms", type=float, default=100.0)
    parser.add_argument("--compute-unit-buffer", type=float, default=1.0)
    parser.add_argument(
        "--no-fee-on-failure",
        action="store_true",
        help="ne pas facturer les transactions echouees (hypothese de drop)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs_agent" / "execution_sim.json")
    args = parser.parse_args()

    if args.capital_sol <= 0:
        raise SystemExit("--capital-sol doit etre > 0")
    if args.tvl_sol < 0:
        raise SystemExit("--tvl-sol doit etre >= 0")
    if args.days <= 0:
        raise SystemExit("--days doit etre > 0")
    if args.minutes_per_decision <= 0:
        raise SystemExit("--minutes-per-decision doit etre > 0")
    if args.sigma < 0 or args.jump_sigma < 0:
        raise SystemExit("--sigma et --jump-sigma doivent etre >= 0")
    if not 0.0 <= args.jump_prob <= 1.0:
        raise SystemExit("--jump-prob doit etre dans [0, 1]")
    if args.width_pct <= 0:
        raise SystemExit("--width-pct doit etre > 0")
    if args.swaps_per_decision < 0 or args.volume_sol_per_decision < 0:
        raise SystemExit("les volumes de swaps doivent etre >= 0")
    if args.min_claim_sol < 0:
        raise SystemExit("--min-claim-sol doit etre >= 0")
    if args.rebalance_minutes <= 0 or args.claim_minutes <= 0:
        raise SystemExit("--rebalance-minutes et --claim-minutes doivent etre > 0")

    priorities = parse_priorities(args.priority_scenarios)
    modes = ("claim", "compound") if args.fee_mode == "both" else (args.fee_mode,)
    runs = []
    print(
        f"Simulation {args.days:g} j, {args.capital_sol:g} SOL, "
        f"TVL {args.tvl_sol:g} SOL, bin_step {args.bin_step}, "
        f"largeur {100 * args.width_pct:.2f}%\n"
    )
    for mode in modes:
        workload = build_workload(args, mode)
        print(f"=== Mode frais : {mode} ===")
        print_workload(workload)
        rows = []
        baseline_cost: int | None = None
        for priority in priorities:
            config = make_config(args, priority)
            summary = replay(workload, config, args.seed + 10_000)
            cost = int(summary["totals"]["cost_lamports"])  # type: ignore[index]
            if baseline_cost is None:
                baseline_cost = cost
            summary["name"] = f"p{int(priority)}" if priority.is_integer() else f"p{priority:g}"
            summary["extra_cost_vs_cheapest_sol"] = (cost - baseline_cost) / LAMPORTS_PER_SOL
            summary["config"] = asdict(config)
            rows.append(summary)
        print_table(rows)
        runs.append(
            {
                "fee_mode": mode,
                "workload": workload.to_dict(),
                "scenarios": rows,
            }
        )

    payload = {
        "generated_at": int(time.time()),
        "args": json_safe(vars(args)),
        "pool": {
            "bin_step": args.bin_step,
            "p0_raw": 1.0,
            "tvl_sol": args.tvl_sol,
            "background_bins": BACKGROUND_BINS,
        },
        "runs": runs,
        "notes": [
            "Trajectoire synthetique : les resultats dependent du seed et des parametres.",
            "Les couts d'execution ne modifient pas l'etat du pool (pas de feedback sur le PnL brut).",
            "La probabilite d'echec est constante : un prix plus eleve ne reduit pas les echecs.",
            "Le slippage modelise la derive de prix pendant la latence, pas un impact AMM.",
            "Le mode compound redepose les frais et augmente le notionnel des frais futurs.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Ecrit : {args.out}")


if __name__ == "__main__":
    main()
