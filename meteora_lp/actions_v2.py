"""Espace d'action v2 pour la gestion d'une ou deux positions DLMM.

Ce module est **independant** de :mod:`meteora_lp.env` : il ne l'importe pas et ne
le modifie pas. Il fournit un espace d'action plus fin, des fonctions pures de
validation et de traduction, et les hooks necessaires a une integration future.

Differences avec l'espace d'action de `env.py`
-----------------------------------------------
* Largeurs : 1 bin, 0.5 %, 1 %, 2 %, 5 %, 10 %, 20 %, 35 % (8 choix au lieu de 5).
  La largeur "1 bin" est exprimee en bins, les autres en pourcentage de prix puis
  converties en bins avec la regle `ceil(log1p(pct) / log1p(bin_step / 1e4))`,
  plafonnee a ``MAX_BINS`` (70, la limite on-chain d'une position).
* Types : `keep`, `open_reposition`, `withdraw_partial` (25/50/75/100 %) et
  `withdraw_total`. Un retrait partiel de 100 % ferme le slot cible ; un retrait
  total ferme tous les slots d'un coup.
* Multi-position : jusqu'a ``MAX_POSITIONS`` (2) positions par pool. Chaque
  ouverture/repositionnement cible un slot et porte une allocation de capital
  (25/50/75/100 % du capital total). Les allocations en cours peuvent prendre
  n'importe quelle valeur dans [0, 1] (un retrait partiel cree des fractions
  intermediaires) ; la somme des allocations ne doit jamais depasser 100 %.
* L'action encodee est un entier dans ``[0, action_space_size())``. Un encodage
  factorise en 7 tetes est aussi fourni pour PPO (voir ``FACTORIZED_HEAD_SIZES``).

Conventions de cote et de forme
-------------------------------
* ``side`` est la fraction de bins placee **sous** le prix actif, comme dans
  `env.py` : 0 = tout au-dessus (ordres de vente de token), 1 = tout en-dessous
  (ordres d'achat en SOL), 0.5 = centre.
* ``shape`` reprend les trois formes du programme : ``spot``, ``curve``, ``bidask``.

Toutes les fonctions sont pures : aucun etat global n'est modifie, les entrees ne
sont pas mutees, et les erreurs sont levees tot (``ValueError``/``TypeError``).
"""

from __future__ import annotations

import enum
import math
import numbers
from dataclasses import dataclass
from typing import Iterator, Sequence

__all__ = [
    "MAX_POSITIONS",
    "MAX_BINS",
    "WIDTH_LABELS",
    "WIDTH_PCTS",
    "WIDTH_OPTIONS",
    "SIDE_FRACTIONS",
    "SHAPES",
    "ALLOCATION_FRACTIONS",
    "WITHDRAW_FRACTIONS",
    "ACTION_KINDS",
    "FACTORIZED_HEAD_NAMES",
    "FACTORIZED_HEAD_SIZES",
    "ActionKind",
    "PositionPlan",
    "Action",
    "CapitalAllocation",
    "ValidationResult",
    "keep",
    "open_reposition",
    "open_position",
    "withdraw_partial",
    "withdraw_total",
    "encode_action",
    "decode_action",
    "action_space_size",
    "validate_action",
    "validate_portfolio",
    "describe_action",
    "width_bins",
    "required_bins",
    "bins_to_pct",
    "range_bounds",
    "allocate_capital",
    "withdraw_shares",
    "head_indices",
    "action_from_heads",
    "iter_actions",
]

# ---------------------------------------------------------------------------
# Constantes de l'espace d'action
# ---------------------------------------------------------------------------

MAX_POSITIONS = 2
"""Nombre maximum de positions simultanees par pool."""

MAX_BINS = 70
"""Largeur maximale d'une position (limite on-chain ``MAX_BINS_PER_POSITION``)."""

WIDTH_LABELS: tuple[str, ...] = (
    "1 bin",
    "0.5 %",
    "1 %",
    "2 %",
    "5 %",
    "10 %",
    "20 %",
    "35 %",
)
"""Libelles lisibles des 8 largeurs, dans l'ordre des indices."""

WIDTH_PCTS: tuple[float | None, ...] = (None, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35)
"""Largeur en fraction de prix ; ``None`` signifie "1 bin", quelle que soit la pool."""

WIDTH_OPTIONS: tuple[tuple[str, float | None], ...] = tuple(zip(WIDTH_LABELS, WIDTH_PCTS))
"""Paires (libelle, fraction de prix), pratique pour l'affichage et les tests."""

SIDE_FRACTIONS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
"""Fraction de bins sous le prix actif (meme convention que `env.py`)."""

SHAPES: tuple[str, ...] = ("spot", "curve", "bidask")
"""Formes de distribution de la liquidite."""

ALLOCATION_FRACTIONS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
"""Allocations de capital proposees lors d'une ouverture (fraction du total)."""

WITHDRAW_FRACTIONS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
"""Fractions de retrait d'un slot ; 100 % ferme le slot cible."""

_EPS = 1e-9


class ActionKind(enum.Enum):
    """Type d'action de haut niveau."""

    KEEP = "keep"
    OPEN_REPOSITION = "open_reposition"
    WITHDRAW_PARTIAL = "withdraw_partial"
    WITHDRAW_TOTAL = "withdraw_total"


ACTION_KINDS: tuple[ActionKind, ...] = tuple(ActionKind)
"""Ordre canonique des types ; l'indice sert a l'encodage factorise."""

FACTORIZED_HEAD_NAMES: tuple[str, ...] = (
    "kind",
    "slot",
    "width",
    "side",
    "shape",
    "allocation",
    "fraction",
)
"""Noms des 7 tetes factorisees utilisees par une politique PPO."""

FACTORIZED_HEAD_SIZES: tuple[int, ...] = (
    len(ACTION_KINDS),
    MAX_POSITIONS,
    len(WIDTH_PCTS),
    len(SIDE_FRACTIONS),
    len(SHAPES),
    len(ALLOCATION_FRACTIONS),
    len(WITHDRAW_FRACTIONS),
)
"""Tailles des 7 tetes factorisees : (4, 2, 8, 5, 3, 4, 4).

Les tetes 1 a 6 ne sont actives que pour les types correspondants :

* slot : ``open_reposition`` et ``withdraw_partial`` ;
* width / side / shape / allocation : ``open_reposition`` ;
* fraction : ``withdraw_partial``.
"""


def _as_int(value: object, name: str) -> int:
    """Convertit un entier Python ou numpy en ``int``, en refusant les bool."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} doit etre un entier, recu {type(value).__name__}")
    return int(value)


def _check_index(value: int, size: int, name: str) -> int:
    """Verifie qu'un entier est bien un index valide et le retourne."""
    integer = _as_int(value, name)
    if not 0 <= integer < size:
        raise ValueError(f"{name} hors bornes: {integer} (attendu 0..{size - 1})")
    return integer


def _check_member(value: float, table: tuple[float, ...], name: str) -> float:
    """Verifie qu'une valeur appartient a une table discrete de flottants."""
    if not any(value == candidate for candidate in table):
        raise ValueError(f"{name} invalide: {value!r} (valeurs: {table})")
    return value


# ---------------------------------------------------------------------------
# Structures de donnees
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PositionPlan:
    """Plan d'ouverture ou de repositionnement d'une position.

    Parameters
    ----------
    width:
        Index dans :data:`WIDTH_PCTS` (0 = 1 bin, 1 = 0.5 %, ..., 7 = 35 %).
    side:
        Fraction de bins sous le prix actif, dans :data:`SIDE_FRACTIONS`.
    shape:
        Forme de liquidite, dans :data:`SHAPES`.
    allocation:
        Fraction du capital total allouee a ce slot, dans
        :data:`ALLOCATION_FRACTIONS`.
    """

    width: int = 0
    side: float = 0.5
    shape: str = "spot"
    allocation: float = 1.0

    def __post_init__(self) -> None:
        _check_index(self.width, len(WIDTH_PCTS), "width")
        _check_member(self.side, SIDE_FRACTIONS, "side")
        if self.shape not in SHAPES:
            raise ValueError(f"shape invalide: {self.shape!r} (valeurs: {SHAPES})")
        _check_member(self.allocation, ALLOCATION_FRACTIONS, "allocation")

    @property
    def width_label(self) -> str:
        """Libelle de la largeur, par exemple ``"1 bin"`` ou ``"2 %"``."""
        return WIDTH_LABELS[self.width]

    @property
    def width_pct(self) -> float | None:
        """Largeur demandee en fraction de prix, ou ``None`` pour "1 bin"."""
        return WIDTH_PCTS[self.width]

    def bins(self, bin_step: int, max_bins: int = MAX_BINS) -> int:
        """Traduit la largeur en nombre de bins pour un ``bin_step`` donne."""
        return width_bins(self.width, bin_step, max_bins)

    def bounds(self, active_bin: int, bin_step: int, max_bins: int = MAX_BINS) -> tuple[int, int]:
        """Bornes ``(lower, upper)`` du range pour un prix actif donne."""
        return range_bounds(active_bin, self.bins(bin_step, max_bins), self.side)


@dataclass(frozen=True)
class Action:
    """Action decodee.

    Parameters
    ----------
    kind:
        Type d'action.
    slot:
        Slot cible (0 ou 1) pour ``open_reposition`` et ``withdraw_partial``.
    plan:
        Plan de position, obligatoire pour ``open_reposition`` et interdit sinon.
    fraction:
        Fraction de retrait pour ``withdraw_partial`` (0.25, 0.5, 0.75 ou 1.0).
        Vaut 1.0 pour les autres types.
    """

    kind: ActionKind
    slot: int = 0
    plan: PositionPlan | None = None
    fraction: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ActionKind):
            raise TypeError(f"kind doit etre un ActionKind, recu {type(self.kind).__name__}")
        _check_index(self.slot, MAX_POSITIONS, "slot")
        if self.kind is ActionKind.OPEN_REPOSITION:
            if not isinstance(self.plan, PositionPlan):
                raise TypeError(
                    "un PositionPlan est requis pour open_reposition, "
                    f"recu {type(self.plan).__name__}"
                )
        elif self.plan is not None:
            raise ValueError(f"plan interdit pour le type {self.kind.value}")
        if self.kind is ActionKind.WITHDRAW_PARTIAL:
            _check_member(self.fraction, WITHDRAW_FRACTIONS, "fraction")
        elif self.fraction != 1.0:
            raise ValueError(f"fraction doit valoir 1.0 pour le type {self.kind.value}")


@dataclass(frozen=True)
class CapitalAllocation:
    """Resultat d'une allocation entiere de capital.

    Attributes
    ----------
    total:
        Capital total disponible, en unites entieres (lamports par exemple).
    amounts:
        Montant alloue a chaque slot, dans l'ordre des slots.
    """

    total: int
    amounts: tuple[int, ...]

    @property
    def allocated(self) -> int:
        """Somme effectivement allouee."""
        return sum(self.amounts)

    @property
    def idle(self) -> int:
        """Capital non alloue (tresorerie)."""
        return self.total - self.allocated

    @property
    def fractions(self) -> tuple[float, ...]:
        """Fractions reelles allouees (vides si ``total`` vaut 0)."""
        if self.total <= 0:
            return tuple(0.0 for _ in self.amounts)
        return tuple(amount / self.total for amount in self.amounts)


@dataclass(frozen=True)
class ValidationResult:
    """Resultat d'une validation ou d'une traduction.

    Le resultat est convertible en booleen : ``if validate_action(...): ...``.

    Attributes
    ----------
    valid:
        Vrai si aucune erreur n'a ete detectee.
    action:
        Action decodee si l'entree etait un entier, sinon l'action fournie.
    errors:
        Erreurs bloquantes (l'action est invalide).
    warnings:
        Avertissements non bloquants (plafonnement a 70 bins, slot ignore...).
    bins:
        Nombre de bins du range si ``bin_step`` a ete fourni pour une ouverture.
    bounds:
        Bornes ``(lower, upper)`` si ``bin_step`` et ``active_bin`` sont fournis.
    """

    valid: bool
    action: Action | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    bins: int | None = None
    bounds: tuple[int, int] | None = None

    def __bool__(self) -> bool:
        return self.valid


# ---------------------------------------------------------------------------
# Constructeurs
# ---------------------------------------------------------------------------


def keep() -> Action:
    """Action "ne rien faire"."""
    return Action(ActionKind.KEEP)


def open_reposition(
    slot: int,
    width: int,
    side: float = 0.5,
    shape: str = "spot",
    allocation: float = 1.0,
) -> Action:
    """Ouvre ou repositionne le slot ``slot``.

    Si le slot est vide, l'action l'ouvre ; s'il est deja occupe, elle le ferme
    puis le rouvre (repositionnement). L'allocation remplace celle du slot.
    """
    return Action(
        ActionKind.OPEN_REPOSITION,
        slot=slot,
        plan=PositionPlan(width=width, side=side, shape=shape, allocation=allocation),
    )


open_position = open_reposition
"""Alias de :func:`open_reposition` (le slot vide est ouvert, le slot plein est replace)."""


def withdraw_partial(slot: int, fraction: float) -> Action:
    """Retire une fraction d'un slot (25, 50, 75 ou 100 % de ses parts).

    Une fraction de 100 % ferme le slot cible mais laisse les autres slots
    ouverts ; utiliser :func:`withdraw_total` pour tout fermer en une action.
    """
    return Action(ActionKind.WITHDRAW_PARTIAL, slot=slot, fraction=fraction)


def withdraw_total() -> Action:
    """Ferme tous les slots, reclame les frais et recupere les loyers."""
    return Action(ActionKind.WITHDRAW_TOTAL)


# ---------------------------------------------------------------------------
# Traduction largeur <-> bins et bornes de range
# ---------------------------------------------------------------------------


def _check_bin_step(bin_step: int) -> float:
    """Valide un bin step et retourne ``log1p(bin_step / 1e4)``."""
    step = _as_int(bin_step, "bin_step")
    if step <= 0:
        raise ValueError(f"bin_step doit etre strictement positif, recu {step}")
    return math.log1p(step / 10_000.0)


def required_bins(width_index: int, bin_step: int) -> int:
    """Nombre de bins necessaires pour couvrir une largeur, avant plafonnement.

    La largeur "1 bin" retourne toujours 1. Les largeurs en pourcentage utilisent
    ``ceil(log1p(pct) / log1p(bin_step / 1e4))`` : 2 % sur un bin step de 20 bps
    donne 10 bins, 0.5 % donne 3 bins.
    """
    _check_index(width_index, len(WIDTH_PCTS), "width")
    step = _check_bin_step(bin_step)
    pct = WIDTH_PCTS[width_index]
    if pct is None:
        return 1
    return max(1, int(math.ceil(math.log1p(pct) / step)))


def width_bins(width_index: int, bin_step: int, max_bins: int = MAX_BINS) -> int:
    """Traduit une largeur en nombre de bins, plafonne a ``max_bins``.

    Le plafond correspond a la limite on-chain d'une position (70 bins par
    defaut). Pour un ``bin_step`` de 20 bps, les largeurs 20 % et 35 % sont donc
    toutes deux ramenees a 70 bins.
    """
    if (
        isinstance(max_bins, bool)
        or not isinstance(max_bins, numbers.Integral)
        or max_bins < 1
    ):
        raise ValueError(f"max_bins doit etre un entier >= 1, recu {max_bins!r}")
    return min(required_bins(width_index, bin_step), int(max_bins))


def bins_to_pct(bins: int, bin_step: int) -> float:
    """Convertit un nombre de bins en fraction de prix reelle.

    Inverse de :func:`required_bins` : ``bins_to_pct(10, 20)`` vaut environ
    ``0.0202`` (10 bins de 0.2 %).
    """
    count = _as_int(bins, "bins")
    if count < 0:
        raise ValueError(f"bins doit etre >= 0, recu {count}")
    step = _check_bin_step(bin_step)
    return math.expm1(count * step)


def range_bounds(active_bin: int, width: int, side: float) -> tuple[int, int]:
    """Bornes inclusives ``(lower, upper)`` d'un range de ``width`` bins.

    Parameters
    ----------
    active_bin:
        Bin active courante du pool.
    width:
        Largeur en bins (>= 1).
    side:
        Fraction de bins sous le prix actif, dans ``[0, 1]``. Les valeurs 0 et 1
        sont exactement les conventions de `env.py` :

        * 0 : tous les bins au-dessus de l'actif, ``(active + 1, active + width)`` ;
        * 1 : tous les bins en-dessous, ``(active - width, active - 1)`` ;
        * intermediaire : le range inclut la bin active. Avec 1 bin, toutes les
          valeurs intermediaires donnent ``(active, active)``.

    Notes
    -----
    Le nombre de bins sous l'actif est
    ``n_below = clamp(floor(side * width + 0.5), 1, width)`` pour les valeurs
    intermediaires. La taille du range vaut toujours ``width``.

    Note : l'arrondi est volontairement half-up, contrairement au ``round``
    bancaire de ``env._range_bounds``. Pour 5 bins a 50 %, on obtient donc
    2 bins de chaque cote (range symetrique) au lieu de 2/3.
    """
    active = _as_int(active_bin, "active_bin")
    bins = _as_int(width, "width")
    if bins < 1:
        raise ValueError(f"width doit etre >= 1, recu {bins}")
    if isinstance(side, bool) or not isinstance(side, (int, float)):
        raise TypeError(f"side doit etre un nombre, recu {type(side).__name__}")
    if not math.isfinite(side) or not 0.0 <= side <= 1.0:
        raise ValueError(f"side doit etre dans [0, 1], recu {side!r}")
    if side == 0.0:
        return active + 1, active + bins
    if side == 1.0:
        return active - bins, active - 1
    n_below = max(1, min(bins, int(math.floor(side * bins + 0.5))))
    lower = active - n_below + 1
    upper = active + bins - n_below
    return lower, upper


# ---------------------------------------------------------------------------
# Allocation de capital et retrait partiel
# ---------------------------------------------------------------------------


def validate_portfolio(positions: Sequence[float]) -> ValidationResult:
    """Valide une allocation de capital entre les slots.

    ``positions`` contient au plus :data:`MAX_POSITIONS` fractions dans ``[0, 1]``.
    Regles :

    * au plus 2 slots ;
    * chaque fraction est finie et dans ``[0, 1]`` ;
    * la somme ne depasse pas 1 (tolerance ``1e-9``).

    Les slots sont independants : ``(0.0, 0.5)`` est valide (slot 0 vide, slot 1
    occupe), ce qui permet de fermer le slot 0 sans renumeroter le slot 1.
    """
    errors: list[str] = []
    warnings: list[str] = []
    try:
        values = tuple(float(value) for value in positions)
    except (TypeError, ValueError) as exc:
        return ValidationResult(False, errors=(f"allocations illisibles: {exc}",))
    if len(values) > MAX_POSITIONS:
        errors.append(f"trop de positions: {len(values)} > {MAX_POSITIONS}")
    for index, value in enumerate(values):
        if not math.isfinite(value):
            errors.append(f"allocation slot {index} non finie: {value!r}")
        elif not 0.0 <= value <= 1.0:
            errors.append(f"allocation slot {index} hors [0, 1]: {value!r}")
    if not errors and sum(values) > 1.0 + _EPS:
        errors.append(f"somme des allocations > 100 %: {sum(values):.6f}")
    return ValidationResult(not errors, errors=tuple(errors), warnings=tuple(warnings))


def allocate_capital(total: int, allocations: Sequence[float]) -> CapitalAllocation:
    """Repartit un capital entier selon des fractions, sans depasser le total.

    L'arrondi utilise la methode du plus fort reste : la somme des montants vaut
    exactement ``floor(total * sum(allocations))``, et le reliquat est distribue
    aux slots dont la partie fractionnaire est la plus grande (ties: slot le plus
    petit). Le capital non alloue reste disponible (``result.idle``).

    Examples
    --------
    >>> allocate_capital(1_000, (0.25, 0.25)).amounts
    (250, 250)
    >>> allocate_capital(1_000, (0.25, 0.25)).idle
    500
    """
    total = _as_int(total, "total")
    if total < 0:
        raise ValueError(f"total doit etre >= 0, recu {total}")
    check = validate_portfolio(allocations)
    if not check:
        raise ValueError("; ".join(check.errors))
    values = tuple(float(value) for value in allocations)
    if not values:
        return CapitalAllocation(total=total, amounts=())
    target = min(total, int(math.floor(total * sum(values) + _EPS)))
    raw = [total * value for value in values]
    base = [int(math.floor(value)) for value in raw]
    remainder = target - sum(base)
    if remainder > 0:
        order = sorted(
            range(len(values)),
            key=lambda index: (raw[index] - base[index], -index),
            reverse=True,
        )
        for step in range(remainder):
            base[order[step % len(order)]] += 1
    return CapitalAllocation(total=total, amounts=tuple(base))


def withdraw_shares(shares: Sequence[int], fraction: float) -> tuple[int, ...]:
    """Parts a retirer par bin pour un retrait partiel proportionnel.

    Parameters
    ----------
    shares:
        Parts detenues par bin (longueur = largeur de la position).
    fraction:
        Fraction a retirer dans ``[0, 1]``. 1.0 retire toutes les parts.

    Returns
    -------
    tuple[int, ...]
        Parts retirees par bin. La somme vaut ``floor(sum(shares) * fraction)`` ;
        le reliquat d'arrondi est reparti au plus fort reste. Aucun bin ne perd
        plus de parts qu'il n'en detient.

    Notes
    -----
    La position conserve ``shares[i] - out[i]`` parts. Les checkpoint de frais
    doivent etre accru avant le retrait (comme pour ``withdraw_all``) afin de ne
    pas perdre les frais deja acquis.
    """
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction doit etre dans [0, 1], recu {fraction!r}")
    values = tuple(_as_int(value, "shares") for value in shares)
    if any(value < 0 for value in values):
        raise ValueError("les parts doivent etre positives")
    if not values:
        return ()
    total = sum(values)
    target = min(total, int(math.floor(total * fraction + _EPS)))
    if target <= 0:
        return tuple(0 for _ in values)
    if target >= total:
        return values
    raw = [value * fraction for value in values]
    base = [int(math.floor(value)) for value in raw]
    remainder = target - sum(base)
    if remainder > 0:
        order = sorted(
            range(len(values)),
            key=lambda index: (raw[index] - base[index], -index),
            reverse=True,
        )
        for step in range(remainder):
            base[order[step % len(order)]] += 1
    return tuple(min(out, held) for out, held in zip(base, values))


# ---------------------------------------------------------------------------
# Encodage / decodage
# ---------------------------------------------------------------------------

_OPEN_COUNT = (
    MAX_POSITIONS
    * len(WIDTH_PCTS)
    * len(SIDE_FRACTIONS)
    * len(SHAPES)
    * len(ALLOCATION_FRACTIONS)
)
_PARTIAL_COUNT = MAX_POSITIONS * len(WITHDRAW_FRACTIONS)
_OPEN_BASE = 2
_PARTIAL_BASE = _OPEN_BASE + _OPEN_COUNT
_SPACE_SIZE = _PARTIAL_BASE + _PARTIAL_COUNT

# Tailles utilisees dans les divmod, nommees pour eviter les erreurs d'ordre.
_WIDTH_STRIDE = len(SIDE_FRACTIONS) * len(SHAPES) * len(ALLOCATION_FRACTIONS)
_SIDE_STRIDE = len(SHAPES) * len(ALLOCATION_FRACTIONS)
_SHAPE_STRIDE = len(ALLOCATION_FRACTIONS)


def action_space_size() -> int:
    """Taille de l'espace d'action encode (970 par defaut).

    Decomposition :

    * 1 ``keep`` ;
    * 1 ``withdraw_total`` ;
    * 2 slots x 8 largeurs x 5 cotes x 3 formes x 4 allocations = 960
      ouvertures/repositionnements ;
    * 2 slots x 4 fractions = 8 retraits partiels (25/50/75/100 %).
    """
    return _SPACE_SIZE


def encode_action(action: Action) -> int:
    """Encode une action en entier dans ``[0, action_space_size())``.

    Layout :

    * ``0`` : keep ;
    * ``1`` : withdraw_total ;
    * ``2 + slot*480 + width*60 + side*12 + shape*4 + allocation`` :
      open/reposition ;
    * ``962 + slot*4 + fraction`` : withdraw_partial.

    L'encodage est bijectif : ``decode_action(encode_action(a)) == a`` pour toute
    action constructible.
    """
    if not isinstance(action, Action):
        raise TypeError(f"action doit etre une Action, recu {type(action).__name__}")
    if action.kind is ActionKind.KEEP:
        return 0
    if action.kind is ActionKind.WITHDRAW_TOTAL:
        return 1
    if action.kind is ActionKind.WITHDRAW_PARTIAL:
        fraction_index = WITHDRAW_FRACTIONS.index(action.fraction)
        return _PARTIAL_BASE + action.slot * len(WITHDRAW_FRACTIONS) + fraction_index
    plan = action.plan
    assert plan is not None  # garanti par Action.__post_init__
    width = plan.width
    side = SIDE_FRACTIONS.index(plan.side)
    shape = SHAPES.index(plan.shape)
    allocation = ALLOCATION_FRACTIONS.index(plan.allocation)
    return (
        _OPEN_BASE
        + action.slot * (len(WIDTH_PCTS) * _WIDTH_STRIDE)
        + width * _WIDTH_STRIDE
        + side * _SIDE_STRIDE
        + shape * _SHAPE_STRIDE
        + allocation
    )


def decode_action(index: int) -> Action:
    """Decode un entier en :class:`Action` (inverse de :func:`encode_action`).

    Raises
    ------
    TypeError
        Si ``index`` n'est pas un entier (les bool qui sont des ``int`` sont
        refuses).
    ValueError
        Si ``index`` est hors de ``[0, action_space_size())``.
    """
    index = _as_int(index, "index")
    if not 0 <= index < _SPACE_SIZE:
        raise ValueError(f"index hors bornes: {index} (attendu 0..{_SPACE_SIZE - 1})")
    if index == 0:
        return keep()
    if index == 1:
        return withdraw_total()
    if index < _PARTIAL_BASE:
        relative = index - _OPEN_BASE
        slot, relative = divmod(relative, len(WIDTH_PCTS) * _WIDTH_STRIDE)
        width, relative = divmod(relative, _WIDTH_STRIDE)
        side, relative = divmod(relative, _SIDE_STRIDE)
        shape, allocation = divmod(relative, _SHAPE_STRIDE)
        return Action(
            ActionKind.OPEN_REPOSITION,
            slot=slot,
            plan=PositionPlan(
                width=width,
                side=SIDE_FRACTIONS[side],
                shape=SHAPES[shape],
                allocation=ALLOCATION_FRACTIONS[allocation],
            ),
        )
    relative = index - _PARTIAL_BASE
    slot, fraction_index = divmod(relative, len(WITHDRAW_FRACTIONS))
    return Action(
        ActionKind.WITHDRAW_PARTIAL,
        slot=slot,
        fraction=WITHDRAW_FRACTIONS[fraction_index],
    )


def iter_actions() -> Iterator[Action]:
    """Itere sur toutes les actions de l'espace, dans l'ordre des indices."""
    for index in range(_SPACE_SIZE):
        yield decode_action(index)


# ---------------------------------------------------------------------------
# Encodage factorise (PPO)
# ---------------------------------------------------------------------------


def head_indices(action: Action) -> tuple[int, int, int, int, int, int, int]:
    """Retourne les 7 indices de tetes factorisees d'une action.

    Ordre : ``(kind, slot, width, side, shape, allocation, fraction)``. Les tetes
    non pertinentes valent 0 ; l'entrainement doit les masquer (voir
    :data:`FACTORIZED_HEAD_SIZES`).
    """
    if not isinstance(action, Action):
        raise TypeError(f"action doit etre une Action, recu {type(action).__name__}")
    kind = ACTION_KINDS.index(action.kind)
    if action.kind is ActionKind.OPEN_REPOSITION:
        assert action.plan is not None
        plan = action.plan
        return (
            kind,
            action.slot,
            plan.width,
            SIDE_FRACTIONS.index(plan.side),
            SHAPES.index(plan.shape),
            ALLOCATION_FRACTIONS.index(plan.allocation),
            0,
        )
    if action.kind is ActionKind.WITHDRAW_PARTIAL:
        return (
            kind,
            action.slot,
            0,
            0,
            0,
            0,
            WITHDRAW_FRACTIONS.index(action.fraction),
        )
    return (kind, 0, 0, 0, 0, 0, 0)


def action_from_heads(heads: Sequence[int]) -> Action:
    """Reconstruit une :class:`Action` depuis 7 indices de tetes factorisees.

    Les valeurs des tetes inactives sont ignorees, mais elles doivent rester dans
    leurs bornes (ce qui est toujours le cas avec des logits valides).
    """
    if len(heads) != len(FACTORIZED_HEAD_SIZES):
        raise ValueError(
            f"7 tetes attendues, recu {len(heads)}"
        )
    values = tuple(
        _check_index(value, size, name)
        for value, size, name in zip(heads, FACTORIZED_HEAD_SIZES, FACTORIZED_HEAD_NAMES)
    )
    kind = ACTION_KINDS[values[0]]
    if kind is ActionKind.KEEP:
        return keep()
    if kind is ActionKind.WITHDRAW_TOTAL:
        return withdraw_total()
    if kind is ActionKind.OPEN_REPOSITION:
        return open_reposition(
            slot=values[1],
            width=values[2],
            side=SIDE_FRACTIONS[values[3]],
            shape=SHAPES[values[4]],
            allocation=ALLOCATION_FRACTIONS[values[5]],
        )
    return withdraw_partial(slot=values[1], fraction=WITHDRAW_FRACTIONS[values[6]])


# ---------------------------------------------------------------------------
# Validation et description
# ---------------------------------------------------------------------------


def _invalid(message: str, action: Action | None = None) -> ValidationResult:
    """Raccourci pour un resultat invalide a une erreur."""
    return ValidationResult(False, action=action, errors=(message,))


def validate_action(
    action: Action | int,
    *,
    bin_step: int | None = None,
    active_bin: int | None = None,
    positions: Sequence[float] | None = None,
    max_bins: int = MAX_BINS,
) -> ValidationResult:
    """Valide une action, structurellement puis contextuellement.

    Parameters
    ----------
    action:
        :class:`Action` ou entier encode.
    bin_step:
        Bin step du pool. Si fourni, la largeur est traduite en bins et le
        plafonnement a ``max_bins`` produit un avertissement.
    active_bin:
        Bin active du pool. Si fourni avec ``bin_step``, calcule les bornes du
        range pour une ouverture.
    positions:
        Allocations courantes des slots (jusqu'a 2 fractions, slots
        independants). Permet de verifier qu'un retrait cible un slot occupe
        et qu'une ouverture ne depasse pas le capital disponible apres les
        autres slots.
    max_bins:
        Plafond de bins par position.

    Returns
    -------
    ValidationResult
        ``valid`` faux des qu'une erreur est detectee ; les avertissements
        (plafonnement, slot ignore, retrait a 100 % d'un slot) ne bloquent pas.
    """
    errors: list[str] = []
    warnings: list[str] = []
    decoded: Action | None
    if isinstance(action, numbers.Integral) and not isinstance(action, bool):
        try:
            decoded = decode_action(action)
        except (TypeError, ValueError) as exc:
            return ValidationResult(False, errors=(str(exc),))
    elif isinstance(action, Action):
        decoded = action
    else:
        return _invalid(
            f"action doit etre une Action ou un entier, recu {type(action).__name__}"
        )

    if decoded.kind is ActionKind.WITHDRAW_TOTAL and decoded.slot != 0:
        warnings.append("slot ignore pour withdraw_total (tous les slots sont fermes)")
    if decoded.kind is ActionKind.WITHDRAW_PARTIAL and decoded.fraction == 1.0:
        warnings.append(
            f"retrait 100 % du slot {decoded.slot}: ce slot est ferme, pas les autres"
        )

    bins: int | None = None
    bounds: tuple[int, int] | None = None
    if decoded.kind is ActionKind.OPEN_REPOSITION:
        plan = decoded.plan
        assert plan is not None
        if bin_step is not None:
            try:
                bins = width_bins(plan.width, bin_step, max_bins)
                requested = required_bins(plan.width, bin_step)
            except (TypeError, ValueError) as exc:
                errors.append(str(exc))
            else:
                if requested > bins:
                    warnings.append(
                        f"largeur {plan.width_label} demandee {requested} bins, "
                        f"plafonnee a {bins}"
                    )
                if active_bin is not None:
                    try:
                        bounds = range_bounds(active_bin, bins, plan.side)
                    except (TypeError, ValueError) as exc:
                        errors.append(f"active_bin invalide: {exc}")
        elif active_bin is not None:
            warnings.append("active_bin ignore sans bin_step")

        if positions is not None:
            portfolio = validate_portfolio(positions)
            errors.extend(portfolio.errors)
            warnings.extend(portfolio.warnings)
            if portfolio.valid:
                values = tuple(float(value) for value in positions)
                other = sum(
                    value for index, value in enumerate(values) if index != decoded.slot
                )
                available = max(0.0, 1.0 - other)
                if plan.allocation > available + _EPS:
                    errors.append(
                        f"allocation {plan.allocation:.0%} > capital disponible "
                        f"{available:.0%} pour le slot {decoded.slot}"
                    )
    elif positions is not None:
        portfolio = validate_portfolio(positions)
        errors.extend(portfolio.errors)
        warnings.extend(portfolio.warnings)
        if decoded.kind is ActionKind.WITHDRAW_PARTIAL and portfolio.valid:
            values = tuple(float(value) for value in positions)
            occupied = decoded.slot < len(values) and values[decoded.slot] > 0.0
            if not occupied:
                errors.append(f"retrait impossible: slot {decoded.slot} vide")

    return ValidationResult(
        not errors,
        action=decoded,
        errors=tuple(errors),
        warnings=tuple(warnings),
        bins=bins,
        bounds=bounds,
    )


def describe_action(
    action: Action | int,
    *,
    bin_step: int | None = None,
    active_bin: int | None = None,
) -> str:
    """Description lisible d'une action, en francais.

    Si ``bin_step`` est fourni, la description inclut le nombre de bins ; si
    ``active_bin`` l'est aussi, elle inclut les bornes du range.
    """
    decoded = (
        decode_action(action)
        if isinstance(action, numbers.Integral) and not isinstance(action, bool)
        else action
    )
    if not isinstance(decoded, Action):
        raise TypeError("action doit etre une Action ou un entier")
    if decoded.kind is ActionKind.KEEP:
        return "keep : ne rien faire"
    if decoded.kind is ActionKind.WITHDRAW_TOTAL:
        return "withdraw_total : fermer tous les slots et reclamer les frais"
    if decoded.kind is ActionKind.WITHDRAW_PARTIAL:
        suffix = " (fermeture du slot)" if decoded.fraction == 1.0 else ""
        return (
            f"withdraw_partial slot {decoded.slot} : retirer "
            f"{decoded.fraction:.0%}{suffix}"
        )
    plan = decoded.plan
    assert plan is not None
    parts = [
        f"open/reposition slot {decoded.slot}",
        f"largeur {plan.width_label}",
        f"cote {plan.side:.0%}",
        f"forme {plan.shape}",
        f"allocation {plan.allocation:.0%}",
    ]
    if bin_step is not None:
        bins = width_bins(plan.width, bin_step)
        parts.append(f"{bins} bin(s)")
        if plan.width_pct is None:
            parts.append(f"soit {100.0 * bins_to_pct(bins, bin_step):.2f} %")
        if active_bin is not None:
            lower, upper = range_bounds(active_bin, bins, plan.side)
            parts.append(f"bins [{lower}, {upper}]")
    return " | ".join(parts)
