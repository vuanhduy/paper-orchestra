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

"""Frozen citation discovery for the existing-paper assessment workflow."""

import hashlib
import json
import unicodedata
from datetime import date
from pathlib import Path
from typing import Literal

from methods.agents.extension_planning_agent import (
    ExtensionPlanningAgent, cutoff_boundary, publication_interval, temporal_classification,
)
from methods.agents.paper_assessment_agent import PaperAssessmentAgent
from methods.paper_assessor import _write_json, render_report
from utils.citation_preflight import (
    CitationSnapshot, checked_dismissals, load_snapshot, read_dismissals, read_library,
    save_snapshot, select_local_candidate,
)
from utils.document_ingestion import DocumentIngestionError, SourceDocument, SourcePage, ingest_pdf
from utils.literature_cache import LiteratureCache
from utils.llm_adapters import ConfigurationError
from utils.workflow_config import WorkflowConfig


def start_assessment_preflight(
    directory: Path, source: Path, *, config: WorkflowConfig, cache: LiteratureCache,
    cutoff: str, ocr: Literal["off", "auto"], publication_date: date | None,
    context: str, journal_guidance: str, fingerprint: str,
) -> CitationSnapshot:
    cutoff_boundary(cutoff)
    if len(context) > 32000 or len(journal_guidance) > 32000:
        raise ValueError("Each optional context document is limited to 32000 characters.")
    directory.mkdir(parents=True, exist_ok=False)
    status = {
        "status": "in_progress",
        "stages": dict.fromkeys(("ingestion", "assessment", "literature", "roadmap", "report"), "pending"),
        "configuration": {
            "provider": config.provider or "legacy_model_routing",
            "review_model": config.model_for("review"),
            "literature_model": config.model_for("literature"),
            "search_provider": config.search_provider,
            "research_cutoff": cutoff,
            "publication_date": publication_date.isoformat() if publication_date else None,
            "ocr": ocr,
            "research_context_sha256": hashlib.sha256(context.encode()).hexdigest() if context else None,
            "journal_guidance_sha256": hashlib.sha256(journal_guidance.encode()).hexdigest()
            if journal_guidance else None,
        },
    }
    stage = "ingestion"
    status["stages"][stage] = "in_progress"
    _write_json(directory, "run_status.json", status)
    try:
        try:
            document = ingest_pdf(source, ocr=ocr)
        except DocumentIngestionError as exc:
            if exc.document:
                _write_json(directory, "source_pages.json", exc.document.to_dict())
            raise
        _write_json(directory, "source_pages.json", document.to_dict())
        limited = any(
            not page.text.strip() or page.method == "ocr"
            or any("coverage may be incomplete" in warning for warning in page.warnings)
            for page in document.pages
        )
        status["stages"]["ingestion"] = "partial" if limited else "complete"
        stage = "assessment"
        status["stages"][stage] = "in_progress"
        _write_json(directory, "run_status.json", status)

        def save_assessment(assessment: dict) -> None:
            _write_json(directory, "assessment.json", assessment)
            _write_json(directory, "source_pages.json", document.to_dict())

        assessment = PaperAssessmentAgent(config).run(
            document, context=context, on_progress=save_assessment,
        )
        save_assessment(assessment)
        status["stages"]["assessment"] = "partial" if limited else "complete"
        stage = "literature"
        status["stages"][stage] = "in_progress"
        _write_json(directory, "run_status.json", status)

        def save_literature(literature: dict, unresolved: dict) -> None:
            _write_json(directory, "literature.json", literature)
            _write_json(directory, "unresolved_citations.json", unresolved)

        literature, unresolved = ExtensionPlanningAgent(config, cache).discover(
            assessment, cutoff=cutoff, publication_date=publication_date, context=context,
            on_progress=save_literature, capture_candidates=True,
        )
        status["stages"]["literature"] = "partial" if unresolved["unresolved_citations"] else "complete"
        status["status"] = "awaiting_citation_review"
        snapshot = CitationSnapshot(
            workflow="assessment", fingerprint=fingerprint,
            payload={
                "document": document.to_dict(), "assessment": assessment, "status": status,
                "literature": literature, "unresolved": unresolved, "review": None,
            },
        )
        save_snapshot(directory, snapshot)
        _write_json(directory, "run_status.json", status)
    except Exception as exc:
        status["status"] = "failed"
        status["stages"][stage] = "failed"
        status["error_type"] = type(exc).__name__
        _write_json(directory, "run_status.json", status)
        raise
    return snapshot


def _normalized(value: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", value).casefold() if char.isalnum())


def _same_candidate(record: dict, local: dict) -> bool:
    if not isinstance(record.get("title"), str) or _normalized(record["title"]) != _normalized(local["title"]):
        return False
    year = record.get("year")
    if year is not None and (type(year) is not int or year != local["year"]):
        return False
    publication_date = record.get("publicationDate")
    if publication_date:
        try:
            published = date.fromisoformat(publication_date)
        except (TypeError, ValueError):
            return False
        if published.year != local["year"]:
            return False
        if local.get("publicationDate") and local["publicationDate"] != published.isoformat():
            return False
    authors = record.get("authors")
    if authors:
        if not isinstance(authors, list) or any(
            not isinstance(author, dict) or not isinstance(author.get("name"), str)
            for author in authors
        ):
            return False
        expected = [_normalized(author["name"]) for author in authors if author["name"].strip()]
        actual = [_normalized(author["name"]) for author in local["authors"]]
        if expected and expected != actual:
            return False
    return True


def _register_local(literature: dict, paper: dict, query: str, source_date: date | None) -> None:
    for existing in literature["papers"]:
        if _normalized(existing["title"]) == _normalized(paper["title"]):
            authors = [{"name": name} for name in existing["authors"]]
            if not _same_candidate({
                "title": existing["title"], "year": existing["year"], "authors": authors,
                "publicationDate": existing["publication_date"],
            }, paper):
                raise ConfigurationError("Conflicting local and discovered paper identities.")
            return
    interval = publication_interval(paper)
    if interval is None:
        raise ConfigurationError("A local citation has no usable publication date.")
    literature["papers"].append({
        "id": f"L{len(literature['papers']) + 1:04d}",
        "provider_id": paper["paperId"], "title": paper["title"],
        "authors": [author["name"] for author in paper["authors"]],
        "publication_date": paper["publicationDate"], "year": paper["year"],
        "historical_classification": temporal_classification(interval, source_date),
        "abstract": paper["abstract"][:8000],
        "abstract_truncated": len(paper["abstract"]) > 8000,
        "evidence_source": paper["abstract_source"],
        "identity_source": "user-verified local_citations.json",
        "evidence_scope": "abstract_only", "query": query,
    })


def recheck_assessment_preflight(
    directory: Path, *, config: WorkflowConfig, fingerprint: str,
    library: Path | None, dismissals_path: Path | None,
    library_fingerprint: str | None, cutoff: str,
) -> CitationSnapshot:
    snapshot = load_snapshot(directory, "assessment", fingerprint)
    snapshot.payload["review"] = None
    save_snapshot(directory, snapshot)
    _write_json(directory, "citation_preflight_report.json", {"status": "recheck_in_progress"})
    try:
        literature = json.loads(json.dumps(snapshot.payload["literature"]))
        issues = snapshot.payload["unresolved"]["unresolved_citations"]
        candidate_groups = literature.pop("preflight_candidates")
        boundary = date.fromisoformat(literature["cutoff_exclusive"])
        source_date = (date.fromisoformat(literature["source_publication_date"])
                       if literature["source_publication_date"] else None)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError("Invalid assessment preflight discovery.") from exc
    if (
        not isinstance(issues, list) or not isinstance(candidate_groups, list)
        or not isinstance(literature.get("queries"), list)
        or not isinstance(literature.get("papers"), list)
        or any(
            not isinstance(group, dict) or not isinstance(group.get("query"), str)
            or not isinstance(group.get("records"), list)
            or any(not isinstance(record, dict) for record in group["records"])
            for group in candidate_groups
        )
        or any(not isinstance(query, dict) or not isinstance(query.get("query"), str)
               for query in literature["queries"])
    ):
        raise ConfigurationError("Invalid assessment preflight discovery.")
    if boundary != cutoff_boundary(cutoff):
        raise ConfigurationError("The preflight discovery cutoff is inconsistent.")
    dismissals = read_dismissals(dismissals_path, issues)
    candidates = read_library(library)
    eligible = []
    for paper in candidates:
        interval = publication_interval(paper)
        if interval is not None and interval[1] < boundary:
            eligible.append(paper)
    selected_by_query = {}
    supplemental = []
    dismissed_queries = {
        issue["hint"] for issue in issues
        if issue["reason"] == "no_usable_candidates"
        and (issue["id"], issue["section"]) in dismissals
    }
    for query in literature["queries"]:
        text = query["query"]
        if text in dismissed_queries:
            continue
        selected = select_local_candidate(
            config, {"hint": text, "section": "assessment_literature"}, eligible, exact=False,
        )
        if selected is not None:
            selected_by_query[text] = selected
            _register_local(literature, selected, text, source_date)
            supplemental.append({
                "hint": text, "section": "assessment_literature",
                "paper_title": selected["title"], "evidence_source": selected["abstract_source"],
            })
    records = [(group["query"], record) for group in candidate_groups for record in group["records"]]
    remaining = []
    dismissed = []
    resolved = []
    for issue in issues:
        key = (issue["id"], issue["section"])
        if key in dismissals:
            dismissed.append({**issue, "dismissal_reason": dismissals[key]})
            continue
        if issue["reason"] == "no_usable_candidates":
            if issue["hint"] not in selected_by_query:
                remaining.append(issue)
            else:
                selected = selected_by_query[issue["hint"]]
                resolved.append({**issue, "paper_title": selected["title"],
                                 "evidence_source": selected["abstract_source"]})
            continue
        source_records = [(query, record) for query, record in records
                          if isinstance(record.get("title"), str)
                          and _normalized(record["title"]) == _normalized(issue["hint"])]
        provider_ids = {record["paperId"] for _, record in source_records
                        if isinstance(record.get("paperId"), str) and record["paperId"].strip()}
        matching = [paper for paper in eligible if source_records and all(
            _same_candidate(record, paper) for _, record in source_records
        )]
        if len(matching) != 1 or len(provider_ids) > 1:
            remaining.append(issue)
            continue
        _register_local(literature, matching[0], source_records[0][0], source_date)
        resolved.append({**issue, "paper_title": matching[0]["title"],
                         "evidence_source": matching[0]["abstract_source"]})
    unresolved = {"status": "partial_assessment" if remaining or dismissed else "citations_resolved",
                  "unresolved_citations": remaining + dismissed}
    snapshot.payload["review"] = {
        "literature": literature, "unresolved": unresolved,
        "remaining": remaining, "dismissed": dismissed, "resolved": resolved,
        "supplemental": supplemental, "library_fingerprint": library_fingerprint,
    }
    _write_json(directory, "citation_preflight_report.json", {
        "status": "blocked" if remaining else "ready",
        "unresolved_citations": remaining, "dismissed_citations": dismissed,
        "resolved_citations": resolved, "supplemental_citations": supplemental,
    })
    save_snapshot(directory, snapshot)
    return snapshot


def continue_assessment_preflight(
    directory: Path, output: Path, *, config: WorkflowConfig, cache: LiteratureCache,
    fingerprint: str, library_fingerprint: str | None,
    context: str, journal_guidance: str, cutoff: str,
) -> dict:
    snapshot = load_snapshot(directory, "assessment", fingerprint)
    review = snapshot.payload.get("review")
    if not isinstance(review, dict) or not isinstance(review.get("remaining"), list):
        raise ConfigurationError("Run citation preflight recheck before continuing.")
    if review["remaining"]:
        raise ConfigurationError("Citation preflight still has unresolved citations.")
    if review.get("library_fingerprint") != library_fingerprint:
        raise ConfigurationError("The citation library changed; recheck before continuing.")
    dismissed = checked_dismissals(review)
    try:
        document_data = dict(snapshot.payload["document"])
        document_data["pages"] = [SourcePage(**page) for page in document_data["pages"]]
        document = SourceDocument(**document_data)
        assessment = snapshot.payload["assessment"]
        literature = review["literature"]
        unresolved = review["unresolved"]
        configuration = snapshot.payload["status"]["configuration"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError("Invalid reviewed assessment preflight.") from exc
    if (
        not isinstance(assessment, dict) or not isinstance(literature, dict)
        or not isinstance(configuration, dict)
        or not isinstance(unresolved, dict) or unresolved.get("unresolved_citations") != dismissed
    ):
        raise ConfigurationError("The reviewed citation state is inconsistent; recheck.")
    if literature.get("cutoff_exclusive") != cutoff_boundary(cutoff).isoformat():
        raise ConfigurationError("The preflight discovery cutoff is inconsistent.")
    output.mkdir(parents=True, exist_ok=False)
    limited = any(
        not page.text.strip() or page.method == "ocr"
        or any("coverage may be incomplete" in warning for warning in page.warnings)
        for page in document.pages
    )
    status = {
        "status": "in_progress",
        "stages": {
            "ingestion": "partial" if limited else "complete",
            "assessment": "partial" if limited else "complete",
            "literature": "partial" if unresolved["unresolved_citations"] else "complete",
            "roadmap": "in_progress", "report": "pending",
        },
        "configuration": {**configuration,
                          "citation_preflight": str(directory.resolve())},
    }
    _write_json(output, "source_pages.json", document.to_dict())
    _write_json(output, "assessment.json", assessment)
    _write_json(output, "literature.json", literature)
    _write_json(output, "unresolved_citations.json", unresolved)
    _write_json(output, "run_status.json", status)
    try:
        roadmap = ExtensionPlanningAgent(config, cache).plan(
            assessment, literature, context=context, journal_guidance=journal_guidance,
        )
        _write_json(output, "extension_roadmap.json", roadmap)
        status["stages"]["roadmap"] = (
            "partial" if literature["omitted_source_ids"]
            or any(not item["literature_ids"] for item in roadmap["items"]) else "complete"
        )
        status["stages"]["report"] = "complete"
        status["status"] = "partial" if "partial" in status["stages"].values() else "complete"
        (output / "assessment_report.md").write_text(
            render_report(status, document, assessment, literature, unresolved, roadmap), encoding="utf-8",
        )
        _write_json(output, "run_status.json", status)
    except Exception as exc:
        status["status"] = "failed"
        status["stages"]["roadmap"] = "failed"
        status["error_type"] = type(exc).__name__
        _write_json(output, "run_status.json", status)
        raise
    return status
