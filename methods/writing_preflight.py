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

"""Frozen citation discovery for the writing workflow."""

import json
from pathlib import Path

from pydantic import ValidationError

from methods.agents.literature_review_agent import HybridLiteratureAgent, PaperData, WritingDiscovery
from methods.agents.outline_agent import OutlineAgent
from utils.citation_preflight import (
    CitationSnapshot, checked_dismissals, load_snapshot, read_dismissals, read_library,
    save_snapshot, select_local_candidate,
)
from utils.literature_cache import LiteratureCache
from utils.llm_adapters import ConfigurationError
from utils.workflow_config import WorkflowConfig


def _encode(discovery: WritingDiscovery) -> dict:
    return {
        "outline": discovery.outline,
        "registry": {key: paper.model_dump() for key, paper in discovery.registry.items()},
        "paper_sections": {key: sorted(sections) for key, sections in discovery.paper_sections.items()},
        "unresolved_citations": discovery.unresolved_citations,
        "cutoff_date": discovery.cutoff_date,
        "candidates": discovery.candidates,
    }


def _decode(data: dict) -> WritingDiscovery:
    try:
        if not isinstance(data, dict) or set(data) != {
            "outline", "registry", "paper_sections", "unresolved_citations", "cutoff_date", "candidates",
        }:
            raise ValueError("Invalid writing discovery.")
        if (
            not isinstance(data["outline"], dict) or not isinstance(data["registry"], dict)
            or not isinstance(data["paper_sections"], dict)
            or not isinstance(data["unresolved_citations"], list)
            or not isinstance(data["cutoff_date"], str)
            or not isinstance(data["candidates"], list)
            or any(not isinstance(item, dict) for item in data["candidates"])
        ):
            raise ValueError("Invalid writing discovery fields.")
        sections = {}
        for key, value in data["paper_sections"].items():
            if not isinstance(key, str) or not isinstance(value, list) or any(
                not isinstance(section, str) for section in value
            ):
                raise ValueError("Invalid writing discovery sections.")
            sections[key] = set(value)
        for issue in data["unresolved_citations"]:
            if not isinstance(issue, dict) or any(
                not isinstance(issue.get(field), str) or not issue[field].strip()
                for field in ("id", "hint", "section", "reason")
            ):
                raise ValueError("Invalid unresolved citation.")
        return WritingDiscovery(
            data["outline"], {key: PaperData.model_validate(value)
                              for key, value in data["registry"].items()},
            sections, data["unresolved_citations"], data["cutoff_date"], data["candidates"],
        )
    except (ValueError, TypeError, ValidationError) as exc:
        raise ConfigurationError("Invalid writing preflight discovery.") from exc


def _agent(
    directory: Path, materials: Path, template: Path, idea_filename: str,
    experimental_log_filename: str, config: WorkflowConfig, cache: LiteratureCache,
) -> HybridLiteratureAgent:
    return HybridLiteratureAgent(
        idea_path=str(materials / idea_filename),
        experimental_log_path=str(materials / experimental_log_filename),
        latex_template_path=str(template / "template.tex"),
        conference_guidelines_path=str(template / "guidelines.md"),
        output_dir=str(directory / "literature_agent_output"),
        model_name=config.model_for("literature"), max_workers=3,
        workflow_config=config, literature_cache=cache,
    )


def start_writing_preflight(
    directory: Path, materials: Path, template: Path, idea_filename: str,
    experimental_log_filename: str, cutoff: str, config: WorkflowConfig,
    cache: LiteratureCache, fingerprint: str,
) -> CitationSnapshot:
    directory.mkdir(parents=True, exist_ok=False)
    outline_path = directory / "outline.json"
    OutlineAgent(
        model_name=config.model_for("outline"), cutoff_date=cutoff, workflow_config=config,
    ).run(
        idea_file=str(materials / idea_filename),
        experimental_log_file=str(materials / experimental_log_filename),
        latex_template_file=str(template / "template.tex"),
        conference_guidelines_file=str(template / "guidelines.md"),
        output_filepath=str(outline_path),
    )
    discovery = _agent(directory, materials, template, idea_filename,
                       experimental_log_filename, config, cache).discover(
                           str(outline_path), cutoff, capture_candidates=True,
                       )
    snapshot = CitationSnapshot(
        workflow="writing", fingerprint=fingerprint,
        payload={"discovery": _encode(discovery), "review": None},
    )
    save_snapshot(directory, snapshot)
    return snapshot


def recheck_writing_preflight(
    directory: Path, materials: Path, template: Path, idea_filename: str,
    experimental_log_filename: str, config: WorkflowConfig, cache: LiteratureCache,
    fingerprint: str, library: Path | None, dismissals_path: Path | None,
    library_fingerprint: str | None, cutoff: str,
) -> CitationSnapshot:
    snapshot = load_snapshot(directory, "writing", fingerprint)
    snapshot.payload["review"] = None
    save_snapshot(directory, snapshot)
    (directory / "citation_preflight_report.json").write_text(
        json.dumps({"status": "recheck_in_progress"}, indent=2) + "\n", encoding="utf-8",
    )
    try:
        discovery = _decode(snapshot.payload["discovery"])
    except KeyError as exc:
        raise ConfigurationError("Writing preflight snapshot has no discovery.") from exc
    if discovery.cutoff_date != cutoff:
        raise ConfigurationError("The preflight discovery cutoff is inconsistent.")
    issues = discovery.unresolved_citations
    dismissals = read_dismissals(dismissals_path, issues)
    candidates = read_library(library)
    agent = _agent(directory, materials, template, idea_filename, experimental_log_filename, config, cache)
    agent.paper_sections = discovery.paper_sections
    tasks = agent._collect_search_tasks(discovery.outline)
    remaining = []
    dismissed = []
    resolved = []
    supplemental = []
    for issue in issues:
        key = (issue["id"], issue["section"])
        if key in dismissals:
            dismissed.append({**issue, "dismissal_reason": dismissals[key]})
            continue
        matching = [task for task in tasks if task["focus"] == issue["hint"]
                    and task["section"] == issue["section"]]
        if issue.get("source"):
            matching = [task for task in matching if task.get("source") == issue["source"]]
        if len(matching) != 1:
            remaining.append(issue)
            continue
        task = matching[0]
        eligible = [paper for paper in candidates
                    if agent._is_verified_before_cutoff(paper, discovery.cutoff_date)]
        selected = select_local_candidate(config, issue, eligible, exact=task["search_type"] == "targeted")
        if selected is None:
            remaining.append(issue)
            continue
        if not agent._enrich_and_register_paper(
            {"title": selected["title"], "year": selected["year"],
             "reason": "User-verified local evidence; not claim verification."},
            task, discovery.registry, discovery.cutoff_date, s2_data=selected,
        ):
            raise ConfigurationError("Selected local citation has unusable metadata.")
        resolved.append({**issue, "paper_title": selected["title"],
                         "evidence_source": selected["abstract_source"]})
    if candidates:
        eligible = [paper for paper in candidates
                    if agent._is_verified_before_cutoff(paper, discovery.cutoff_date)]
        reviewed_tasks = {(issue["hint"], issue["section"]) for issue in issues}
        for task in tasks:
            if task["search_type"] != "exploration" or (
                task["focus"], task["section"]
            ) in reviewed_tasks:
                continue
            selected = select_local_candidate(
                config, {"hint": task["focus"], "section": task["section"]}, eligible, exact=False,
            )
            if selected is not None and not agent._enrich_and_register_paper(
                {"title": selected["title"], "year": selected["year"],
                 "reason": "User-verified local evidence; not claim verification."},
                task, discovery.registry, discovery.cutoff_date, s2_data=selected,
            ):
                raise ConfigurationError("Selected local citation has unusable metadata.")
            if selected is not None:
                supplemental.append({
                    "hint": task["focus"], "section": task["section"],
                    "paper_title": selected["title"], "evidence_source": selected["abstract_source"],
                })
    discovery.paper_sections = agent.paper_sections
    discovery.unresolved_citations = remaining + dismissed
    snapshot.payload["review"] = {
        "discovery": _encode(discovery),
        "remaining": remaining,
        "dismissed": dismissed,
        "resolved": resolved,
        "supplemental": supplemental,
        "library_fingerprint": library_fingerprint,
    }
    report = {"status": "blocked" if remaining else "ready",
              "unresolved_citations": remaining, "dismissed_citations": dismissed,
              "resolved_citations": resolved, "supplemental_citations": supplemental}
    (directory / "citation_preflight_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    save_snapshot(directory, snapshot)
    return snapshot


def reviewed_writing_discovery(
    directory: Path, fingerprint: str, library_fingerprint: str | None, cutoff: str,
) -> WritingDiscovery:
    snapshot = load_snapshot(directory, "writing", fingerprint)
    review = snapshot.payload.get("review")
    if not isinstance(review, dict) or not isinstance(review.get("remaining"), list):
        raise ConfigurationError("Run citation preflight recheck before continuing.")
    if review["remaining"]:
        raise ConfigurationError("Citation preflight still has unresolved citations.")
    if review.get("library_fingerprint") != library_fingerprint:
        raise ConfigurationError("The citation library changed; recheck before continuing.")
    try:
        discovery = _decode(review["discovery"])
    except KeyError as exc:
        raise ConfigurationError("Writing preflight review has no discovery.") from exc
    dismissed = checked_dismissals(review)
    if discovery.unresolved_citations != dismissed:
        raise ConfigurationError("The reviewed citation state is inconsistent; recheck.")
    if discovery.cutoff_date != cutoff:
        raise ConfigurationError("The preflight discovery cutoff is inconsistent.")
    return discovery
