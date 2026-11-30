"""Couts Solana d'un LP DLMM, en lamports.

- Frais de transaction : 5 000 lamports par signature + priority fee
  (micro-lamports par unite de calcul, ceil(CU x prix / 1e6)).
- Loyers (rent) : (128 + taille des donnees) x 3 480 x 2 ans. Verifie on-chain :
  un BinArray de 10 136 octets est exempt avec 71 437 440 lamports.
- Les loyers de position sont remboursables a la fermeture ; ceux des BinArray
  crees sont des couts irrecuperables.
"""

from __future__ import annotations

from dataclasses import dataclass

LAMPORTS_PER_SOL = 1_000_000_000
SIGNATURE_FEE_LAMPORTS = 5_000
RENT_LAMPORTS_PER_BYTE_YEAR = 3_480
RENT_EXEMPTION_YEARS = 2
ACCOUNT_STORAGE_OVERHEAD = 128
LB_PAIR_ACCOUNT_SIZE = 904
BIN_ARRAY_ACCOUNT_SIZE = 10_136
POSITION_V2_ACCOUNT_SIZE = 8_120


def rent_exempt_minimum(data_len: int) -> int:
    return (ACCOUNT_STORAGE_OVERHEAD + data_len) * RENT_LAMPORTS_PER_BYTE_YEAR * RENT_EXEMPTION_YEARS


POSITION_RENT = rent_exempt_minimum(POSITION_V2_ACCOUNT_SIZE)
BIN_ARRAY_RENT = rent_exempt_minimum(BIN_ARRAY_ACCOUNT_SIZE)


@dataclass(frozen=True)
class Transaction:
    name: str
    compute_units: int
    signatures: int = 1


# Unites de calcul mesurees en executant le programme deploye dans LiteSVM sur
# l'etat d'un pool mainnet (vendor/simcheck). Les loyers mesures confirment les
# formules : BinArray 71 442 440 lamports (loyer + 5 000 de signature),
# position rendue 57 401 080 lamports (57 406 080 - 5 000).
OPEN_POSITION_TXS = (
    Transaction("initialize_position", 10_288),
    Transaction("add_liquidity_by_strategy", 261_575),
)
CLOSE_POSITION_TXS = (
    Transaction("remove_liquidity", 189_086),
    Transaction("claim_fee", 79_334),
    Transaction("close_position", 10_173),
)
INIT_BIN_ARRAY_TX = Transaction("initialize_bin_array", 211_868)


@dataclass(frozen=True)
class FeeModel:
    priority_micro_lamports_per_cu: int = 100_000
    signature_fee: int = SIGNATURE_FEE_LAMPORTS

    def tx_cost(self, tx: Transaction) -> int:
        priority = -(-tx.compute_units * self.priority_micro_lamports_per_cu // 1_000_000)
        return tx.signatures * self.signature_fee + priority

    def cost(self, txs: tuple[Transaction, ...]) -> int:
        return sum(self.tx_cost(tx) for tx in txs)

    def open_cost(self) -> int:
        return self.cost(OPEN_POSITION_TXS)

    def close_cost(self) -> int:
        return self.cost(CLOSE_POSITION_TXS)

    def bin_array_cost(self) -> int:
        return self.tx_cost(INIT_BIN_ARRAY_TX)
