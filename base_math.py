"""Exact integer parsing and conversion for bases 2, 10, 12, and 60."""

from __future__ import annotations

import re

SUPPORTED_BASES = frozenset({2, 10, 12, 60})
_DIGITS = "0123456789AB"


def parse_integer(value: str, base: int) -> int:
    """Parse an integer; base-60 digits are colon-separated (for example 1:02:03)."""
    _check_base(base)
    if not isinstance(value, str):
        raise TypeError("value must be a string")

    text = value.strip().upper()
    if not text:
        raise ValueError("value must not be empty")

    sign = -1 if text.startswith("-") else 1
    if text[:1] in "+-":
        text = text[1:]
    if not text:
        raise ValueError("value must contain digits")

    if base == 60:
        tokens = text.split(":")
        if any(not re.fullmatch(r"\d+", token) for token in tokens):
            raise ValueError("base-60 digits must be colon-separated decimal integers")
        digits = [int(token, 10) for token in tokens]
    else:
        if not re.fullmatch(r"[0-9A-B]+", text):
            raise ValueError(f"invalid digit in base {base}")
        digits = [_DIGITS.index(character) for character in text]

    if any(digit >= base for digit in digits):
        raise ValueError(f"digit out of range for base {base}")

    result = 0
    for digit in digits:
        result = result * base + digit
    return sign * result


def format_integer(value: int, base: int) -> str:
    """Format an integer using A/B for base-12 and colon-delimited base-60 digits."""
    _check_base(base)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("value must be an integer")
    if value == 0:
        return "0"

    sign = "-" if value < 0 else ""
    remainder = abs(value)
    digits: list[int] = []
    while remainder:
        remainder, digit = divmod(remainder, base)
        digits.append(digit)
    digits.reverse()

    if base == 60:
        return sign + ":".join(
            str(digit) if index == 0 else f"{digit:02d}"
            for index, digit in enumerate(digits)
        )
    return sign + "".join(_DIGITS[digit] for digit in digits)


def convert_integer(value: str, from_base: int, to_base: int) -> str:
    """Convert an integer numeral between the supported bases."""
    return format_integer(parse_integer(value, from_base), to_base)


def _check_base(base: int) -> None:
    if isinstance(base, bool) or not isinstance(base, int) or base not in SUPPORTED_BASES:
        raise ValueError("base must be one of 2, 10, 12, or 60")
