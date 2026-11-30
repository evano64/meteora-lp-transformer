"""Met a zero les champs de limit orders d'un snapshot, pour valider le coeur MM.

Le moteur DLMM actuel ne modelise pas les limit orders. Ce script produit un
snapshot de controle ou les ordres sont retires, toutes les autres donnees
(montants, parts, frais accumules, parametres) restant celles du pool reel.

Usage :
    python scripts/strip_limit_orders.py runs/snapshot_solusdc runs/snapshot_solusdc_nolo
"""

from __future__ import annotations

import base64
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from validate_onchain import IdlLayout, IDL_URL, http_json  # noqa: E402

BIN_SIZE = 144
ORDER_FIELDS = (48, 56, 64, 72, 112, 120, 128)
ORDER_AGE = 136
ASK_SIDE = 140
PADDING = 141


def main() -> None:
    source = pathlib.Path(sys.argv[1])
    target = pathlib.Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)

    layout = IdlLayout(http_json(IDL_URL))
    bins_offset = 8 + layout.relative_offset("BinArray", "bins")
    snapshot = json.loads((source / "snapshot.json").read_text())
    stripped = 0
    for address in snapshot["bin_arrays"]:
        data = bytearray(base64.b64decode(snapshot["accounts"][address]["data"]))
        for index in range(70):
            base = bins_offset + index * BIN_SIZE
            active = any(int.from_bytes(data[base + offset:base + offset + 8], "little") for offset in ORDER_FIELDS)
            if not active:
                continue
            stripped += 1
            for offset in ORDER_FIELDS:
                data[base + offset:base + offset + 8] = b"\0" * 8
            data[base + ORDER_AGE:base + ORDER_AGE + 4] = b"\0" * 4
            data[base + ASK_SIDE] = 0
            data[base + PADDING:base + BIN_SIZE] = b"\0" * (BIN_SIZE - PADDING)
        snapshot["accounts"][address]["data"] = base64.b64encode(bytes(data)).decode()

    snapshot["stripped_limit_order_bins"] = stripped
    (target / "snapshot.json").write_text(json.dumps(snapshot))
    (target / "program.so").write_bytes((source / "program.so").read_bytes())
    print(f"{stripped} bins avec limit orders mis a zero -> {target}")


if __name__ == "__main__":
    main()
