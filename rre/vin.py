"""VIN validation (ISO 3779 / NHTSA check digit).

Dealer exports are full of typo'd VINs. A bad VIN silently breaks the join
between a repair order and the vehicle history, so we validate on ingest.
"""

from __future__ import annotations

_TRANSLIT = {
    **{str(d): d for d in range(10)},
    "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8,
    "J": 1, "K": 2, "L": 3, "M": 4, "N": 5, "P": 7, "R": 9,
    "S": 2, "T": 3, "U": 4, "V": 5, "W": 6, "X": 7, "Y": 8, "Z": 9,
}
_WEIGHTS = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]


def normalize_vin(raw: str | None) -> str | None:
    if not raw:
        return None
    vin = "".join(ch for ch in raw.upper() if ch.isalnum())
    return vin or None


def check_digit(vin: str) -> str:
    total = sum(_TRANSLIT[ch] * w for ch, w in zip(vin, _WEIGHTS))
    rem = total % 11
    return "X" if rem == 10 else str(rem)


def is_valid_vin(vin: str | None) -> bool:
    if not vin or len(vin) != 17:
        return False
    if any(ch not in _TRANSLIT for ch in vin):  # I, O, Q are never legal
        return False
    return vin[8] == check_digit(vin)


def with_check_digit(vin16_or_17: str) -> str:
    """Helper for fixtures: return the VIN with a correct check digit."""
    v = vin16_or_17.upper()
    v = v[:8] + "0" + v[9:17]
    return v[:8] + check_digit(v) + v[9:]
