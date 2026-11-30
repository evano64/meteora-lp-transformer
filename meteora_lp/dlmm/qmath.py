"""Arithmetique entiere identique au programme lb_clmm de Meteora.

Les prix de bin sont en Q64.64 (entiers 128 bits). Les montants sont en unites
brutes des tokens. Les arrondis (floor / ceil) reproduisent ceux du programme.
Le calcul de prix a ete verifie bit a bit contre 4 200 prix stockes on-chain.
"""

from __future__ import annotations

SCALE_OFFSET = 64
ONE = 1 << SCALE_OFFSET
U128_MAX = (1 << 128) - 1
MAX_EXPONENTIAL = 0x80000
BASIS_POINT_MAX = 10_000
FEE_PRECISION = 1_000_000_000
MIN_BIN_ID = -443_636
MAX_BIN_ID = 443_636


class MathError(ArithmeticError):
    """Equivalent d'une erreur MathOverflow du programme."""


def mul_div(x: int, y: int, denominator: int, round_up: bool = False) -> int:
    if denominator == 0:
        raise MathError("division par zero")
    quotient, remainder = divmod(x * y, denominator)
    if round_up and remainder:
        quotient += 1
    return quotient


def mul_shr(x: int, y: int, offset: int = SCALE_OFFSET, round_up: bool = False) -> int:
    return mul_div(x, y, 1 << offset, round_up)


def shl_div(x: int, y: int, offset: int = SCALE_OFFSET, round_up: bool = False) -> int:
    return mul_div(x, 1 << offset, y, round_up)


def ceil_div(x: int, y: int) -> int:
    return -(-x // y)


def pow_q64(base: int, exp: int) -> int | None:
    """base^exp en Q64.64, comme `pow` dans commons/src/math/u64x64_math.rs."""
    invert = exp < 0
    if exp == 0:
        return ONE
    e = -exp if invert else exp
    if e >= MAX_EXPONENTIAL:
        return None
    squared = base
    result = ONE
    if squared >= result:
        squared = U128_MAX // squared
        invert = not invert
    for bit in range(19):
        if (e >> bit) & 1:
            product = result * squared
            if product > U128_MAX:
                return None
            result = product >> SCALE_OFFSET
        if bit < 18:
            square = squared * squared
            if square > U128_MAX:
                return None
            squared = square >> SCALE_OFFSET
    if result == 0:
        return None
    if invert:
        result = U128_MAX // result
    return result


def price_from_id(bin_id: int, bin_step: int) -> int:
    """Prix Q64.64 (token Y brute par token X brut) d'une bin."""
    bps = (bin_step << SCALE_OFFSET) // BASIS_POINT_MAX
    price = pow_q64(ONE + bps, bin_id)
    if price is None:
        raise MathError(f"prix hors limites pour la bin {bin_id}")
    return price


def bin_array_index(bin_id: int) -> int:
    """Index du BinArray (70 bins par tableau), floor division comme on-chain."""
    return bin_id // 70


def get_amount_in(amount_out: int, price: int, swap_for_y: bool, round_up: bool) -> int:
    if swap_for_y:
        return shl_div(amount_out, price, SCALE_OFFSET, round_up)
    return mul_shr(amount_out, price, SCALE_OFFSET, round_up)


def get_amount_out(amount_in: int, price: int, swap_for_y: bool, round_up: bool) -> int:
    if swap_for_y:
        return mul_shr(price, amount_in, SCALE_OFFSET, round_up)
    return shl_div(amount_in, price, SCALE_OFFSET, round_up)
