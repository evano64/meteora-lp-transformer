#!/usr/bin/env python3
"""Charge les cles Helius depuis ~/.config/meteora/helius.env.

Formats acceptes, un par ligne :

    HELIUS_KEY_01=xxxxxxxx
    xxxxxxxx
    SOLANA_RPC_URL=https://mainnet.helius-rpc.com/?api-key=xxxxxxxx

Les lignes vides et les lignes commencant par # sont ignorees.
Les doublons sont supprimes en gardant l'ordre.
"""

from __future__ import annotations

import pathlib
import re

DEFAULT_ENV = pathlib.Path.home() / ".config/meteora/helius.env"
DEFAULT_RPC = "https://mainnet.helius-rpc.com/?api-key={key}"


def load_keys(path: pathlib.Path | str = DEFAULT_ENV) -> list[str]:
    path = pathlib.Path(path).expanduser()
    if not path.exists():
        return []
    keys: list[str] = []
    seen: set[str] = set()
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            line = line.split("=", 1)[1].strip()
        line = line.strip().strip('"').strip("'")
        if not line:
            continue
        match = re.search(r"api-key=([A-Za-z0-9_-]+)", line)
        if match:
            line = match.group(1)
        if line.startswith("http") or "/" in line:
            continue
        if line not in seen:
            seen.add(line)
            keys.append(line)
    return keys


def key_url(key: str, template: str = DEFAULT_RPC) -> str:
    return template.format(key=key)


def mask(key: str) -> str:
    if len(key) <= 10:
        return "***"
    return f"{key[:6]}…{key[-4:]}"


if __name__ == "__main__":
    keys = load_keys()
    print(f"fichier : {DEFAULT_ENV}")
    print(f"cles    : {len(keys)}")
    for index, key in enumerate(keys, 1):
        print(f"  {index:02d}  {mask(key)}")
    if keys:
        import math

        blocks = 70 * 432_000
        print(f"couverture a 1 credit/bloc  : {len(keys) * 1_000_000 / blocks:.1%}")
        print(f"couverture a 10 credits/bloc: {len(keys) * 1_000_000 / (blocks * 10):.1%}")
        needed = math.ceil(blocks / 1_000_000)
        print(f"cles necessaires (1 credit) : {needed}")
