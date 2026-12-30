"""A review profile holds the rules and documents of one use case."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NUMBER = re.compile(r"\d+(?:\.\d+)?")


@dataclass(frozen=True)
class Rule:
    """One writing rule.

    A rule with a pattern is checked by code. A rule without one is left to the model.
    """

    id: str
    title: str
    description: str
    pattern: str | None = None
    must_match: bool = False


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
            rules=tuple(Rule(**rule) for rule in raw["rules"]),
        )

    def lint(self, text: str) -> list[dict[str, str]]:
        """Return the findings of all rules that code can check."""
        findings = []
        for rule in self.rules:
            if rule.pattern is None:
                continue
            match = re.search(rule.pattern, text, re.IGNORECASE)
            if rule.must_match == (match is None):
                evidence = match.group(0) if match else ""
                findings.append(
                    {"rule": rule.id, "reason": rule.title, "evidence": evidence, "source": "code"}
                )
        return findings


def new_numbers(revised: str, known: list[str]) -> list[str]:
    """Return numbers in a revised text that appear in none of the known texts.

    Such a number was made up by the model. A person has to confirm it.
    """
    seen = {number for text in known for number in NUMBER.findall(text)}
    return sorted({number for number in NUMBER.findall(revised) if number not in seen})
