"""Repartition de la liquidite sur les bins (Spot, Curve, BidAsk).

Reproduit ts-client/src/dlmm/helpers/weight.ts du SDK Meteora : memes poids,
memes conversions en basis points (floor), memes residus ajoutes aux bins de bord.
Retourne, pour chaque bin de la range, la part de X et la part de Y en bps.
"""

from __future__ import annotations

import math

BPS = 10_000
SHAPES = ("spot", "curve", "bidask")


def _spot_bps(bin_ids: list[int], active_id: int) -> tuple[list[int], list[int]]:
    n = len(bin_ids)
    xs = [0] * n
    ys = [0] * n
    if active_id not in bin_ids:
        dist = BPS // n
        for i, bin_id in enumerate(bin_ids):
            if bin_id < active_id:
                ys[i] = dist
            else:
                xs[i] = dist
        return xs, ys
    below = sum(1 for b in bin_ids if b < active_id)
    above = sum(1 for b in bin_ids if b > active_id)
    y_bin = int(BPS / (below + 0.5))
    x_bin = int(BPS / (above + 0.5))
    y_active = BPS - y_bin * below
    x_active = BPS - x_bin * above
    for i, bin_id in enumerate(bin_ids):
        if bin_id < active_id:
            ys[i] = y_bin
        elif bin_id > active_id:
            xs[i] = x_bin
        else:
            xs[i] = x_active
            ys[i] = y_active
    return xs, ys


def _gaussian_bps(bin_ids: list[int], active_id: int, shape: str) -> tuple[list[int], list[int]]:
    smallest, largest = bin_ids[0], bin_ids[-1]
    if active_id in bin_ids:
        mean = active_id
    elif active_id < smallest:
        mean = smallest
    else:
        mean = largest
    std = (largest - smallest) / 4
    variance = max(std * std, 1.0)
    sign = -1.0 if shape == "curve" else 1.0
    weights = [math.exp(sign * (b - mean) ** 2 / (2 * variance)) for b in bin_ids]

    n = len(bin_ids)
    xs = [0] * n
    ys = [0] * n
    if active_id not in bin_ids:
        total = sum(weights)
        norm = [int((w / total) * BPS) for w in weights]
        if active_id < smallest:
            xs = norm
            loss = BPS - sum(xs)
            if shape == "curve":
                xs[0] += loss
            else:
                xs[-1] += loss
        else:
            ys = norm
            loss = BPS - sum(ys)
            if shape == "curve":
                ys[-1] += loss
            else:
                ys[0] += loss
        return xs, ys

    if shape == "curve":
        total_x = sum(w for b, w in zip(bin_ids, weights) if b > active_id)
        total_x += 0.5 * weights[bin_ids.index(active_id)]
        total_y = sum(w for b, w in zip(bin_ids, weights) if b < active_id)
        total_y += 0.5 * weights[bin_ids.index(active_id)]
        for i, bin_id in enumerate(bin_ids):
            if bin_id > active_id:
                xs[i] = int(weights[i] * BPS / total_x)
            elif bin_id < active_id:
                ys[i] = int(weights[i] * BPS / total_y)
        active_i = bin_ids.index(active_id)
        xs[active_i] = BPS - sum(xs[i] for i, b in enumerate(bin_ids) if b > active_id)
        ys[active_i] = BPS - sum(ys[i] for i, b in enumerate(bin_ids) if b < active_id)
        return xs, ys

    active_i = bin_ids.index(active_id)
    total_x = sum(w for b, w in zip(bin_ids, weights) if b > active_id) + 0.5 * weights[active_i]
    total_y = sum(w for b, w in zip(bin_ids, weights) if b < active_id) + 0.5 * weights[active_i]
    for i, bin_id in enumerate(bin_ids):
        if bin_id > active_id:
            xs[i] = int(weights[i] * BPS / total_x)
        elif bin_id < active_id:
            ys[i] = int(weights[i] * BPS / total_y)
        else:
            xs[i] = int(0.5 * weights[i] * BPS / total_x)
            ys[i] = int(0.5 * weights[i] * BPS / total_y)
    loss_x = BPS - sum(xs)
    loss_y = BPS - sum(ys)
    if loss_y:
        ys[0] += loss_y
    if loss_x:
        xs[-1] += loss_x
    return xs, ys


def value_weights(shape: str, bin_ids: list[int], active_id: int) -> list[float]:
    """Poids de **valeur** par bin (non normalises), utilises par le programme on-chain.

    Le programme DLMM repartit une valeur Y identique par bin (Spot) ou suivant la
    forme (Curve / BidAsk), puis convertit cette valeur en montants au prix du bin.
    C'est different des bps du SDK, qui repartissent des **montants**.
    """
    if shape not in SHAPES:
        raise ValueError(f"forme inconnue: {shape}")
    if not bin_ids or list(bin_ids) != sorted(bin_ids):
        raise ValueError("bin_ids doit etre non vide et trie")
    if shape == "spot":
        return [1.0] * len(bin_ids)
    smallest, largest = bin_ids[0], bin_ids[-1]
    if active_id in bin_ids:
        mean = active_id
    elif active_id < smallest:
        mean = smallest
    else:
        mean = largest
    std = (largest - smallest) / 4
    variance = max(std * std, 1.0)
    sign = -1.0 if shape == "curve" else 1.0
    return [math.exp(sign * (b - mean) ** 2 / (2 * variance)) for b in bin_ids]


def bin_weights_bps(shape: str, bin_ids: list[int], active_id: int) -> tuple[list[int], list[int]]:
    """Parts en bps de X et de Y pour chaque bin (bin_ids triees croissantes)."""
    if shape not in SHAPES:
        raise ValueError(f"forme inconnue: {shape}")
    if not bin_ids or list(bin_ids) != sorted(bin_ids):
        raise ValueError("bin_ids doit etre non vide et trie")
    if shape == "spot":
        return _spot_bps(bin_ids, active_id)
    return _gaussian_bps(bin_ids, active_id, shape)
