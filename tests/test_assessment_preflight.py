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

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import paper_assessment_cli
from methods.assessment_preflight import (
    continue_assessment_preflight, recheck_assessment_preflight, start_assessment_preflight,
)
from tests.test_extension_planning import paper_record, roadmap_output
from tests.test_paper_assessment import assessment_output, workflow_config
from utils.document_ingestion import SourceDocument, SourcePage
from utils.literature_cache import LiteratureCache
from utils.llm_adapters import ConfigurationError, ProviderError


class AssessmentPreflightTests(unittest.TestCase):
    def test_cli_gate_reuses_checked_assessment_and_creates_new_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, preflight, output = root / "source.pdf", root / "preflight", root / "out"
            source.write_bytes(b"fixture")
            document = SourceDocument(str(source), "hash", [
                SourcePage(1, "We compare two methods."),
            ])
            common = [
                "--paper_pdf", str(source), "--preflight_dir", str(preflight),
                "--llm_provider", "copilot", "--llm_model", "fusion",
                "--literature_search", "semantic_scholar", "--research_cutoff", "2026-12",
            ]
            dismissals = root / "dismissals.json"
            with patch("methods.assessment_preflight.ingest_pdf", return_value=document), patch(
                "methods.agents.paper_assessment_agent.generate_for_agent",
                return_value=SimpleNamespace(output=assessment_output()),
            ), patch(
                "methods.agents.extension_planning_agent.generate_for_agent",
                return_value=SimpleNamespace(output={"queries": ["measurement stability"]}),
            ), patch(
                "methods.agents.extension_planning_agent.ExtensionPlanningAgent._search",
                return_value=[],
            ) as search:
                self.assertEqual(paper_assessment_cli.main(common + ["--citation_preflight", "start"]), 0)
            self.assertEqual(paper_assessment_cli.main(common + ["--citation_preflight", "recheck"]), 2)
            report = json.loads((preflight / "citation_preflight_report.json").read_text())
            issue = report["unresolved_citations"][0]
            dismissals.write_text(json.dumps([{
                "id": issue["id"], "section": issue["section"], "reason": "Not relevant",
            }]), encoding="utf-8")
            self.assertEqual(paper_assessment_cli.main(common + [
                "--citation_preflight", "recheck", "--citation_dismissals", str(dismissals),
            ]), 0)
            with patch("methods.assessment_preflight.ExtensionPlanningAgent.plan",
                       return_value={**roadmap_output(literature=False),
                                     "journal_policy_status": "not_assessed",
                                     "requires_researcher_approval": True}) as plan:
                result = paper_assessment_cli.main(common + [
                    "--citation_preflight", "continue", "--output_dir", str(output),
                ])
            self.assertEqual(result, 2)
            search.assert_called_once()
            plan.assert_called_once()
            self.assertIn("Dismissed: Not relevant", (output / "assessment_report.md").read_text())

    def test_repairs_specific_and_query_misses_without_repeating_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preflight, library = root / "preflight", root / "library"
            library.mkdir()
            (library / "local_citations.json").write_text(json.dumps([{
                "hint": "Repeated measurement study", "title": "Repeated measurement study",
                "authors": ["Example Researcher"], "year": 2024,
                "publication_date": "2024-06-01", "abstract": "We evaluate measurement stability.",
                "verified": True,
            }]), encoding="utf-8")
            source = root / "source.pdf"
            source.write_bytes(b"fixture")
            document = SourceDocument(str(source), "hash", [
                SourcePage(1, "We compare two methods."),
            ])
            config = workflow_config("semantic_scholar")
            cache = LiteratureCache(root / "cache")
            with patch("methods.assessment_preflight.ingest_pdf", return_value=document), patch(
                "methods.agents.paper_assessment_agent.generate_for_agent",
                return_value=SimpleNamespace(output=assessment_output()),
            ), patch(
                "methods.agents.extension_planning_agent.generate_for_agent",
                return_value=SimpleNamespace(output={"queries": ["measurement stability"]}),
            ), patch(
                "methods.agents.extension_planning_agent.ExtensionPlanningAgent._search",
                return_value=[paper_record(abstract=None)],
            ) as search:
                start_assessment_preflight(
                    preflight, source, config=config, cache=cache, cutoff="2026-12", ocr="off",
                    publication_date=None, context="", journal_guidance="", fingerprint="a" * 64,
                )
            search.assert_called_once()
            with self.assertRaisesRegex(ConfigurationError, "recheck"):
                continue_assessment_preflight(
                    preflight, root / "out", config=config, cache=cache, fingerprint="a" * 64,
                    library_fingerprint="library", context="", journal_guidance="", cutoff="2026-12",
                )
            with patch("methods.assessment_preflight.select_local_candidate",
                       side_effect=lambda config, issue, candidates, exact: candidates[0]):
                checked = recheck_assessment_preflight(
                    preflight, config=config, fingerprint="a" * 64,
                    library=library, dismissals_path=None, library_fingerprint="library", cutoff="2026-12",
                )
            self.assertEqual(checked.payload["review"]["remaining"], [])
            self.assertEqual(len(checked.payload["review"]["literature"]["papers"]), 1)
            report = json.loads((preflight / "citation_preflight_report.json").read_text())
            self.assertEqual(len(report["resolved_citations"]), 2)
            self.assertEqual(report["resolved_citations"][0]["paper_title"], "Repeated measurement study")
            with patch("methods.assessment_preflight.select_local_candidate",
                       side_effect=ProviderError("service unavailable")):
                with self.assertRaises(ProviderError):
                    recheck_assessment_preflight(
                        preflight, config=config, fingerprint="a" * 64,
                        library=library, dismissals_path=None, library_fingerprint="library", cutoff="2026-12",
                    )
            report = json.loads((preflight / "citation_preflight_report.json").read_text())
            self.assertEqual(report["status"], "recheck_in_progress")
            with patch("methods.assessment_preflight.select_local_candidate",
                       side_effect=lambda config, issue, candidates, exact: candidates[0]):
                recheck_assessment_preflight(
                    preflight, config=config, fingerprint="a" * 64,
                    library=library, dismissals_path=None, library_fingerprint="library", cutoff="2026-12",
                )
            with patch("methods.assessment_preflight.ExtensionPlanningAgent.plan",
                       return_value={**roadmap_output(), "journal_policy_status": "not_assessed",
                                     "requires_researcher_approval": True}) as plan:
                status = continue_assessment_preflight(
                    preflight, root / "out", config=config, cache=cache, fingerprint="a" * 64,
                    library_fingerprint="library", context="", journal_guidance="", cutoff="2026-12",
                )
            self.assertEqual(status["status"], "complete")
            self.assertNotIn("preflight_candidates", plan.call_args.args[1])
            self.assertIn("Repeated measurement study", (root / "out" / "assessment_report.md").read_text())

    def test_different_paper_identity_does_not_clear_a_specific_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preflight, library = root / "preflight", root / "library"
            library.mkdir()
            (library / "local_citations.json").write_text(json.dumps([{
                "hint": "Repeated measurement study", "title": "Repeated measurement study",
                "authors": ["Different Author"], "year": 2024, "abstract": "Different paper.",
                "verified": True,
            }]), encoding="utf-8")
            document = SourceDocument("source.pdf", "hash", [SourcePage(1, "We compare two methods.")])
            config = workflow_config("semantic_scholar")
            cache = LiteratureCache(root / "cache")
            with patch("methods.assessment_preflight.ingest_pdf", return_value=document), patch(
                "methods.agents.paper_assessment_agent.generate_for_agent",
                return_value=SimpleNamespace(output=assessment_output()),
            ), patch(
                "methods.agents.extension_planning_agent.generate_for_agent",
                return_value=SimpleNamespace(output={"queries": ["measurement stability"]}),
            ), patch(
                "methods.agents.extension_planning_agent.ExtensionPlanningAgent._search",
                return_value=[paper_record(abstract=None)],
            ):
                start_assessment_preflight(
                    preflight, root / "source.pdf", config=config, cache=cache, cutoff="2026-12",
                    ocr="off", publication_date=None, context="", journal_guidance="", fingerprint="a" * 64,
                )
            with patch("methods.assessment_preflight.select_local_candidate", return_value=None):
                result = recheck_assessment_preflight(
                    preflight, config=config, fingerprint="a" * 64,
                    library=library, dismissals_path=None, library_fingerprint="library", cutoff="2026-12",
                )
            self.assertTrue(any(issue["reason"] == "missing_usable_abstract"
                                for issue in result.payload["review"]["remaining"]))

    def test_dismissed_query_does_not_add_local_papers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preflight, library = root / "preflight", root / "library"
            library.mkdir()
            (library / "local_citations.json").write_text(json.dumps([{
                "hint": "Example", "title": "Example", "authors": ["A Author"],
                "year": 2020, "abstract": "Evidence.", "verified": True,
            }]))
            document = SourceDocument("source.pdf", "hash", [SourcePage(1, "We compare two methods.")])
            config, cache = workflow_config("semantic_scholar"), LiteratureCache(root / "cache")
            with patch("methods.assessment_preflight.ingest_pdf", return_value=document), patch(
                "methods.agents.paper_assessment_agent.generate_for_agent",
                return_value=SimpleNamespace(output=assessment_output()),
            ), patch(
                "methods.agents.extension_planning_agent.generate_for_agent",
                return_value=SimpleNamespace(output={"queries": ["irrelevant"]}),
            ), patch("methods.agents.extension_planning_agent.ExtensionPlanningAgent._search", return_value=[]):
                snapshot = start_assessment_preflight(
                    preflight, root / "source.pdf", config=config, cache=cache, cutoff="2026-12",
                    ocr="off", publication_date=None, context="", journal_guidance="", fingerprint="a" * 64,
                )
            issue = snapshot.payload["unresolved"]["unresolved_citations"][0]
            dismissals = root / "dismissals.json"
            dismissals.write_text(json.dumps([{
                "id": issue["id"], "section": issue["section"], "reason": "Irrelevant",
            }]))
            with patch("methods.assessment_preflight.select_local_candidate") as select:
                recheck_assessment_preflight(
                    preflight, config=config, fingerprint="a" * 64, library=library,
                    dismissals_path=dismissals, library_fingerprint="library", cutoff="2026-12",
                )
            select.assert_not_called()
