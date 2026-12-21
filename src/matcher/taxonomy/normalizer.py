"""Find skills in free text and map them to canonical names.

The alias list lives in data/taxonomy.json, so adding a skill needs no code change.

Matching rules:
- An alias only matches as a whole token. Python's \\b treats + # . as
  non-word characters, so \\bC\\+\\+\\b fails. The mentor's lookarounds
  (?<![A-Za-z0-9_+#.]) and (?![A-Za-z0-9_+#.]) are used instead.
- A dot that ends a sentence is the one exception, so "I use Python." still
  finds Python while vue.js and main.py stay single tokens.
- Aliases listed in case_sensitive_aliases (Go, R, C, AI, ...) match only as
  written, so "let's go" and "react to feedback" stay ordinary words.
- Aliases of one or two characters also refuse - & ' and . next to them, so
  "R&D", "C-suite", "Go-to-market" and the initial in "John R. Smith" are skipped.
- When matches overlap, the longest wins: "React Native" is react-native, not react.
"""

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# Token edges from the mentor hint: no letter, digit, _ + # or . may touch an alias.
TOKEN_BEFORE = r"(?<![A-Za-z0-9_+#.])"
TOKEN_AFTER = r"(?![A-Za-z0-9_+#.])"
# One exception: a dot that ends a sentence ("I use Python.") still allows a match.
_SENTENCE_END = r"(?=\.(?:\s|$))"

_BEFORE = TOKEN_BEFORE
_AFTER = f"(?:{TOKEN_AFTER}|{_SENTENCE_END})"
# One- and two-character aliases (C, R, Go) get no sentence-end exception and also
# refuse - & and ' next to them.
_STRICT_BEFORE = r"(?<![A-Za-z0-9_+#.&'’-])"
_STRICT_AFTER = r"(?![A-Za-z0-9_+#.&'’-])"

_CANONICAL_ID = re.compile(r"[a-z0-9][a-z0-9.+#-]*")
_SHORT_ALIAS = 2


class Taxonomy(BaseModel):
    """Canonical skill id -> aliases, as stored in data/taxonomy.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    skills: dict[str, list[str]]
    case_sensitive_aliases: list[str] = []

    @field_validator("skills")
    @classmethod
    def _check_skills(cls, skills: dict[str, list[str]]) -> dict[str, list[str]]:
        if not skills:
            raise ValueError("the taxonomy has no skills")
        for skill_id, aliases in skills.items():
            if not _CANONICAL_ID.fullmatch(skill_id):
                raise ValueError(f"bad canonical id {skill_id!r}: use lowercase, digits and - . + #")
            if not aliases:
                raise ValueError(f"{skill_id!r} has no aliases")
            for alias in aliases:
                if alias != " ".join(alias.split()) or not alias:
                    raise ValueError(f"alias {alias!r} of {skill_id!r} has extra spaces or is empty")
        return skills

    @model_validator(mode="after")
    def _check_aliases(self) -> "Taxonomy":
        exact = set(self.case_sensitive_aliases)
        seen: dict[str, str] = {}
        for skill_id, aliases in self.skills.items():
            for alias in aliases:
                if alias not in exact and alias != alias.lower():
                    raise ValueError(
                        f"alias {alias!r} has capitals: write it in lowercase, "
                        "or list it in case_sensitive_aliases"
                    )
                # Case-insensitive aliases clash with anything that has the same lowercase form.
                key = alias.lower()
                if key in seen:
                    raise ValueError(f"alias {alias!r} is used by both {seen[key]!r} and {skill_id!r}")
                seen[key] = skill_id
        all_aliases = {alias for aliases in self.skills.values() for alias in aliases}
        unknown = exact - all_aliases
        if unknown:
            raise ValueError(f"case_sensitive_aliases not used by any skill: {sorted(unknown)}")
        return self

    def alias_count(self) -> int:
        return sum(len(aliases) for aliases in self.skills.values())


class SkillExtraction(BaseModel):
    """What extract_skills found in one text."""

    model_config = ConfigDict(frozen=True)

    canonical_skills: list[str]
    matched_aliases: list[str]


def load_taxonomy(path: Path = DEFAULT_TAXONOMY_PATH) -> Taxonomy:
    """Read and validate a taxonomy JSON file."""
    return Taxonomy.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _alias_regex(alias: str) -> str:
    # Any run of whitespace in the text may stand for the single space in an alias.
    return r"\s+".join(re.escape(part) for part in alias.split(" "))


class SkillNormalizer:
    """Compiles a taxonomy once and extracts skills from many texts."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy
        exact = set(taxonomy.case_sensitive_aliases)
        self._lookup: dict[str, str] = {}
        groups: dict[tuple[bool, bool], list[str]] = {}
        for skill_id, aliases in taxonomy.skills.items():
            for alias in aliases:
                case_sensitive = alias in exact
                self._lookup[alias if case_sensitive else alias.lower()] = skill_id
                strict = len(alias) <= _SHORT_ALIAS
                groups.setdefault((case_sensitive, strict), []).append(alias)

        self._patterns: list[tuple[bool, re.Pattern[str]]] = []
        for (case_sensitive, strict), aliases in groups.items():
            # Longest first, so "node.js" is tried before "node js" and "c++" before "c".
            body = "|".join(_alias_regex(a) for a in sorted(aliases, key=len, reverse=True))
            before, after = (_STRICT_BEFORE, _STRICT_AFTER) if strict else (_BEFORE, _AFTER)
            flags = 0 if case_sensitive else re.IGNORECASE
            self._patterns.append((case_sensitive, re.compile(f"{before}(?:{body}){after}", flags)))

    def extract(self, text: str) -> SkillExtraction:
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, not {type(text).__name__}")
        # NFKC turns look-alike characters (full-width ＋, non-breaking spaces) into plain ones.
        text = unicodedata.normalize("NFKC", text)

        found: list[tuple[int, int, str, str]] = []
        for case_sensitive, pattern in self._patterns:
            for m in pattern.finditer(text):
                raw = " ".join(m.group().split())
                skill_id = self._lookup[raw if case_sensitive else raw.lower()]
                found.append((m.start(), m.end(), raw, skill_id))

        # Keep the longest match where matches overlap.
        kept: list[tuple[int, int, str, str]] = []
        for match in sorted(found, key=lambda f: (f[0] - f[1], f[0])):
            if all(match[1] <= k[0] or match[0] >= k[1] for k in kept):
                kept.append(match)

        return SkillExtraction(
            canonical_skills=sorted({k[3] for k in kept}),
            matched_aliases=sorted({k[2] for k in kept}, key=lambda a: (a.lower(), a)),
        )


@lru_cache(maxsize=1)
def default_normalizer() -> SkillNormalizer:
    """The normalizer for data/taxonomy.json, built once per process."""
    return SkillNormalizer(load_taxonomy())


def extract_skills(text: str) -> dict[str, list[str]]:
    """Return the canonical skills and the raw aliases found in text.

    >>> extract_skills("NodeJS, Vue 3, C++ and sklearn")
    {'canonical_skills': ['cpp', 'nodejs', 'scikit-learn', 'vue'], 'matched_aliases': ['C++', 'NodeJS', 'sklearn', 'Vue']}
    """
    return default_normalizer().extract(text).model_dump()
