"""Position DLMM (PositionV2) : depots, retraits et frais reclamables par bin.

Les parts de liquidite sont emises en valeur (Y equivalent au prix de la bin).
Les frais sont comptes par part (fee_per_share) : une position ne gagne que les
frais accumules apres son dernier checkpoint sur chaque bin.
"""

from __future__ import annotations

from dataclasses import dataclass

from meteora_lp.dlmm.pool import Bin, LbPool
from meteora_lp.dlmm.qmath import SCALE_OFFSET, ceil_div, mul_shr
from meteora_lp.dlmm.strategy import value_weights

MAX_BINS_PER_POSITION = 70


def _mint_shares(b: Bin, price: int, dx: int, dy: int) -> tuple[int, int, int]:
    """Retourne (parts emises, X depose, Y depose).

    Formule on-chain verifiee par execution du programme (41/41 bins) : la valeur
    du depot et la valeur du bin sont calculees en Q64.64 pleine precision,
    `depot_q64 = dx x prix + dy x 2^64`, puis `parts = depot_q64 x supply / bin_q64`.
    """
    deposit_q64 = dx * price + (dy << SCALE_OFFSET)
    if deposit_q64 <= 0:
        return 0, 0, 0
    bin_q64 = b.amount_x * price + (b.amount_y << SCALE_OFFSET)
    if b.liquidity_supply == 0 or bin_q64 == 0:
        return deposit_q64, dx, dy
    shares = deposit_q64 * b.liquidity_supply // bin_q64
    if shares <= 0:
        return 0, 0, 0
    return shares, dx, dy


@dataclass
class Position:
    lower_bin_id: int
    width: int
    shares: list[int]
    fee_ckpt_x: list[int]
    fee_ckpt_y: list[int]
    pending_x: int = 0
    pending_y: int = 0
    claimed_x: int = 0
    claimed_y: int = 0

    @classmethod
    def open(cls, lower_bin_id: int, width: int) -> Position:
        if not 1 <= width <= MAX_BINS_PER_POSITION:
            raise ValueError(f"largeur hors bornes: {width}")
        return cls(lower_bin_id, width, [0] * width, [0] * width, [0] * width)

    @property
    def upper_bin_id(self) -> int:
        return self.lower_bin_id + self.width - 1

    def bin_ids(self) -> list[int]:
        return list(range(self.lower_bin_id, self.upper_bin_id + 1))

    def _accrue(self, pool: LbPool) -> None:
        for i, bin_id in enumerate(self.bin_ids()):
            b = pool.bins.get(bin_id)
            if b is None:
                continue
            share = self.shares[i]
            if share:
                scaled_share = share >> SCALE_OFFSET
                self.pending_x += (scaled_share * (b.fee_x_per_share - self.fee_ckpt_x[i])) >> SCALE_OFFSET
                self.pending_y += (scaled_share * (b.fee_y_per_share - self.fee_ckpt_y[i])) >> SCALE_OFFSET
            self.fee_ckpt_x[i] = b.fee_x_per_share
            self.fee_ckpt_y[i] = b.fee_y_per_share

    def peek_pending_fees(self, pool: LbPool) -> tuple[int, int]:
        """Frais reclamables a l'instant courant, sans modifier la position."""
        px, py = self.pending_x, self.pending_y
        for i, bin_id in enumerate(self.bin_ids()):
            share = self.shares[i]
            if share == 0:
                continue
            scaled_share = share >> SCALE_OFFSET
            b = pool.bins[bin_id]
            px += (scaled_share * (b.fee_x_per_share - self.fee_ckpt_x[i])) >> SCALE_OFFSET
            py += (scaled_share * (b.fee_y_per_share - self.fee_ckpt_y[i])) >> SCALE_OFFSET
        return px, py

    def amounts(self, pool: LbPool) -> tuple[int, int]:
        """Tokens sous-jacents a la position (hors frais), sans modification."""
        x = y = 0
        for i, bin_id in enumerate(self.bin_ids()):
            share = self.shares[i]
            if share == 0:
                continue
            b = pool.bins[bin_id]
            x += share * b.amount_x // b.liquidity_supply
            y += share * b.amount_y // b.liquidity_supply
        return x, y

    def deposit(self, pool: LbPool, amount_x: int, amount_y: int, shape: str) -> tuple[int, int]:
        """Depose amount_x / amount_y selon la forme. Retourne les montants effectivement utilises.

        Le programme on-chain repartit une **valeur** par bin (verifie par execution
        LiteSVM) : valeur identique par bin pour Spot, ponderee par la forme pour
        Curve / BidAsk. Le cote limitant (X ou Y) plafonne la valeur totale, puis
        chaque bin convertit sa valeur en montants au prix du bin. La bin active est
        repartie selon sa composition de valeur courante.
        """
        bin_ids = self.bin_ids()
        weights = value_weights(shape, bin_ids, pool.active_id)
        active = pool.active_id
        self._accrue(pool)
        used_x = used_y = 0

        active_index = bin_ids.index(active) if active in bin_ids else None
        if active_index is not None:
            b_active = pool.bins.get(active)
            if b_active is None or (b_active.amount_x == 0 and b_active.amount_y == 0):
                s_y = 0.5
            else:
                x_value = mul_shr(b_active.amount_x, pool.price(active), SCALE_OFFSET)
                y_value = b_active.amount_y
                s_y = y_value / (x_value + y_value) if x_value + y_value else 0.5
        else:
            s_y = 0.0 if bin_ids[0] > active else 1.0

        y_capacity = 0.0
        x_capacity = 0.0
        for i, bin_id in enumerate(bin_ids):
            if bin_id < active:
                y_capacity += weights[i]
            elif bin_id > active:
                x_capacity += weights[i] * (1 << SCALE_OFFSET) / pool.price(bin_id)
            else:
                y_capacity += s_y * weights[i]
                x_capacity += (1.0 - s_y) * weights[i] * (1 << SCALE_OFFSET) / pool.price(bin_id)

        value = float("inf")
        if y_capacity > 0:
            value = min(value, amount_y / y_capacity)
        if x_capacity > 0:
            value = min(value, amount_x / x_capacity)
        if value == float("inf"):
            return 0, 0
        value_floor = int(value)

        for i, bin_id in enumerate(bin_ids):
            weight = weights[i]
            bin_value = value_floor * weight
            if bin_value <= 0:
                continue
            price = pool.price(bin_id)
            if bin_id < active:
                dx, dy = 0, int(bin_value)
            elif bin_id > active:
                dx, dy = (int(bin_value) << SCALE_OFFSET) // price, 0
            else:
                dy = int(bin_value * s_y)
                dx = ((int(bin_value) - dy) << SCALE_OFFSET) // price
            dx = min(dx, amount_x - used_x)
            dy = min(dy, amount_y - used_y)
            if dx == 0 and dy == 0:
                continue
            b = pool.bin(bin_id)
            shares, ux, uy = _mint_shares(b, price, dx, dy)
            if shares == 0:
                continue
            b.liquidity_supply += shares
            b.amount_x += ux
            b.amount_y += uy
            self.shares[i] += shares
            self.fee_ckpt_x[i] = b.fee_x_per_share
            self.fee_ckpt_y[i] = b.fee_y_per_share
            used_x += ux
            used_y += uy
        pool.reserve_x += used_x
        pool.reserve_y += used_y
        return used_x, used_y

    def withdraw_all(self, pool: LbPool) -> tuple[int, int]:
        """Retire toute la liquidite (les frais restent reclamables)."""
        self._accrue(pool)
        out_x = out_y = 0
        for i, bin_id in enumerate(self.bin_ids()):
            share = self.shares[i]
            if share == 0:
                continue
            b = pool.bins[bin_id]
            ox = share * b.amount_x // b.liquidity_supply
            oy = share * b.amount_y // b.liquidity_supply
            b.amount_x -= ox
            b.amount_y -= oy
            b.liquidity_supply -= share
            out_x += ox
            out_y += oy
            self.shares[i] = 0
            if b.liquidity_supply == 0:
                pool.retire_bin(bin_id)
        pool.reserve_x -= out_x
        pool.reserve_y -= out_y
        return out_x, out_y

    def withdraw_fraction(self, pool: LbPool, fraction: float) -> tuple[int, int]:
        """Retire une fraction des parts de chaque bin (retrait partiel).

        La position conserve les parts restantes ; les frais deja acquis sont
        accrus puis restent reclamables via :meth:`claim_fees`.
        """
        from meteora_lp.actions_v2 import withdraw_shares

        self._accrue(pool)
        removals = withdraw_shares(self.shares, fraction)
        out_x = out_y = 0
        for i, bin_id in enumerate(self.bin_ids()):
            remove = removals[i]
            if remove <= 0:
                continue
            b = pool.bins[bin_id]
            ox = remove * b.amount_x // b.liquidity_supply
            oy = remove * b.amount_y // b.liquidity_supply
            b.amount_x -= ox
            b.amount_y -= oy
            b.liquidity_supply -= remove
            self.shares[i] -= remove
            out_x += ox
            out_y += oy
            if b.liquidity_supply == 0:
                pool.retire_bin(bin_id)
        pool.reserve_x -= out_x
        pool.reserve_y -= out_y
        return out_x, out_y

    def claim_fees(self, pool: LbPool) -> tuple[int, int]:
        self._accrue(pool)
        fx, fy = self.pending_x, self.pending_y
        self.pending_x = self.pending_y = 0
        self.claimed_x += fx
        self.claimed_y += fy
        pool.reserve_x -= fx
        pool.reserve_y -= fy
        pool.claimed_fee_x += fx
        pool.claimed_fee_y += fy
        return fx, fy
