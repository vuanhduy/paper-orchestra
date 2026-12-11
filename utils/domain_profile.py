# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Domain profiles: field-specific wording for the writing and review prompts.

A profile is one JSON file under ``profiles/``. Prompt templates contain
``[[field]]`` tokens that a profile fills. Integrity rules (no leakage, no
invented citations, exact quotes) are never profile fields.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

DEFAULT_PROFILE = "ai_ml"
PROFILE_ENV = "PAPER_ORCHESTRA_DOMAIN_PROFILE"
PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"

_TOKEN = re.compile(r"\[\[([a-z][a-z0-9_]*)\]\]")
_NAME = re.compile(r"[a-z][a-z0-9_]*")

REQUIRED_FIELDS = frozenset({
    "role_title", "outline_persona", "paper_tone", "related_work_focus",
    "plot_evidence_examples", "specificity_example", "citation_coverage_subjects",
    "foundational_dependency_rules", "formalization_examples", "outline_example",
    "citation_key_example", "analysis_expectation", "intro_citation_examples",
    "answer_integration_example", "latency_question_example", "metric_examples",
    "review_venue", "figure_venue", "figure_style_name", "figure_style_short",
    "figure_style_guide", "figure_style_dir", "discovery_venues",
    "hint_subject_examples", "hint_rewrite_example",
})


class DomainProfileError(ValueError):
    """Raised for an unknown, malformed or incomplete domain profile."""


def available_profiles() -> list[str]:
    return sorted(path.stem for path in PROFILES_DIR.glob("*.json"))


@lru_cache(maxsize=None)
def load_profile(name: str) -> dict[str, str]:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise DomainProfileError(f"Invalid domain profile name: {name!r}.")
    path = PROFILES_DIR / f"{name}.json"
    if not path.is_file():
        raise DomainProfileError(
            f"Unknown domain profile {name!r}. Available: {', '.join(available_profiles())}."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DomainProfileError(f"Domain profile {name!r} is not valid JSON: {exc}.") from exc
    fields = data.get("fields") if isinstance(data, dict) else None
    if data.get("name") != name or not isinstance(fields, dict):
        raise DomainProfileError(f"Domain profile {name!r} must have a matching name and a fields object.")
    missing = sorted(REQUIRED_FIELDS - fields.keys())
    unknown = sorted(fields.keys() - REQUIRED_FIELDS)
    if missing or unknown:
        raise DomainProfileError(
            f"Domain profile {name!r} has missing fields {missing} and unknown fields {unknown}."
        )
    bad = sorted(k for k, v in fields.items() if not isinstance(v, str) or not v.strip())
    if bad:
        raise DomainProfileError(f"Domain profile {name!r} has empty or non-text fields {bad}.")
    return dict(fields)


def active_profile_name() -> str:
    return os.environ.get(PROFILE_ENV) or DEFAULT_PROFILE


def set_active_profile(name: str) -> str:
    """Validate a profile and select it for this process and its children."""
    load_profile(name)
    os.environ[PROFILE_ENV] = name
    return name


def render_prompt(template: str, *, format_safe: bool = False, profile: str | None = None) -> str:
    """Fill ``[[field]]`` tokens from the active (or named) profile.

    With ``format_safe`` the field values have braces doubled so the result can
    still be passed to ``str.format``.
    """
    fields = load_profile(profile or active_profile_name())

    def fill(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in fields:
            raise DomainProfileError(f"Prompt template uses unknown profile field {key!r}.")
        value = fields[key]
        return value.replace("{", "{{").replace("}", "}}") if format_safe else value

    return _TOKEN.sub(fill, template)


def style_guide_path(task: str, pb_dir: str | os.PathLike[str]) -> Path:
    """Path of the figure style guide for a task ("diagram" or "plot")."""
    fields = load_profile(active_profile_name())
    filename = fields["figure_style_guide"].format(task=task)
    if fields["figure_style_dir"] == "pb":
        return Path(pb_dir) / "style_guides" / filename
    return PROFILES_DIR / "style_guides" / filename
