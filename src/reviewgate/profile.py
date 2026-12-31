"""A review profile holds the rules and documents of one use case."""

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

# Spellings of a unit, mapped to one name so that "2 seconds" and "2 s" are the same value.
UNITS = {
    spelling: unit
    for unit, spellings in {
        "%": ("%", "percent"),
        "ms": ("ms", "millisecond", "milliseconds"),
        "s": ("s", "sec", "second", "seconds"),
        "min": ("min", "minute", "minutes"),
        "h": ("h", "hour", "hours"),
        "day": ("day", "days"),
        "week": ("week", "weeks"),
        "month": ("month", "months"),
        "mm": ("mm",),
        "cm": ("cm",),
        "m": ("m",),
        "km": ("km",),
        "km/h": ("km/h",),
        "l": ("l", "litre", "litres", "liter", "liters"),
        "V": ("v", "volt", "volts"),
        "W": ("w", "watt", "watts"),
        "dB": ("db",),
        "lux": ("lux",),
        "EUR": ("eur",),
        "°C": ("°c", "degrees celsius", "degrees"),
    }.items()
    for spelling in spellings
}
NUMBER = re.compile(
    r"(?P<number>\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?)"
    rf"(?:[\s-]*(?P<unit>{'|'.join(map(re.escape, sorted(UNITS, key=len, reverse=True)))})"
    r"(?![a-z/]))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Rule:
    """One writing rule.

    A rule with a pattern is checked by code. A rule without one is left to the model.
    ``exceptions`` are phrases the pattern ignores, such as technical terms.
    """

    id: str
    title: str
    description: str
    pattern: str | None = None
    must_match: bool = False
    exceptions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Profile:
    """The rules of one kind of document."""

    name: str
    document_kind: str
    rules: tuple[Rule, ...]

    @classmethod
    def load(cls, directory: Path) -> "Profile":
        """Read ``profile.json`` from a data directory."""
        raw: dict[str, Any] = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
        return cls(
            name=raw["name"],
            document_kind=raw["document_kind"],
            rules=tuple(
                Rule(**{**rule, "exceptions": tuple(rule.get("exceptions", ()))})
                for rule in raw["rules"]
            ),
        )

    def lint(self, text: str) -> list[dict[str, str]]:
        """Return the findings of all rules that code can check."""
        findings = []
        for rule in self.rules:
            if rule.pattern is None:
                continue
            checked = text
            for phrase in rule.exceptions:
                checked = re.sub(rf"\b{re.escape(phrase)}\b", " ", checked, flags=re.IGNORECASE)
            match = re.search(rule.pattern, checked, re.IGNORECASE)
            if rule.must_match == (match is None):
                evidence = match.group(0) if match else ""
                findings.append(
                    {"rule": rule.id, "reason": rule.title, "evidence": evidence, "source": "code"}
                )
        return findings


def _values(text: str) -> list[tuple[re.Match[str], str, str]]:
    """Return every number of a text as (match, value, unit)."""
    found = []
    for match in NUMBER.finditer(text):
        value = Decimal(match["number"].replace(",", "")).normalize()
        unit = UNITS.get((match["unit"] or "").lower(), "")
        found.append((match, format(value, "f"), unit))
    return found


def new_numbers(revised: str, known: list[str]) -> list[str]:
    """Return numbers in a revised text that appear in none of the known texts.

    Such a number was made up by the model. A person has to confirm it. A known number with a
    unit that no known text gives it is returned together with that unit.
    """
    seen = [item for text in known for item in _values(text)]
    numbers = {value for _, value, _ in seen}
    pairs = {(value, unit) for _, value, unit in seen}
    new = set()
    for match, value, unit in _values(revised):
        written = match["number"]
        if value not in numbers:
            new.add(written)
        elif unit and (value, unit) not in pairs:
            new.add(f"{written} {unit}")
    return sorted(new)


def removed_values(original: str, revised: str) -> list[str]:
    """Return values of the original text that the revised text no longer states.

    A value is a number with its unit. A changed value counts as removed, also when the new
    one comes from a related document and is therefore no assumption.
    """
    kept = _values(revised)
    numbers = {value for _, value, _ in kept}
    pairs = {(value, unit) for _, value, unit in kept}
    return sorted(
        {
            match[0]
            for match, value, unit in _values(original)
            if (value not in numbers if not unit else (value, unit) not in pairs)
        }
    )
