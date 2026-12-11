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
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paper_writing_cli
from methods.agents.literature_review_agent import WritingDiscovery
from methods.writing_preflight import (
    recheck_writing_preflight, reviewed_writing_discovery, start_writing_preflight,
)
from utils.literature_cache import LiteratureCache
from utils.llm_adapters import ConfigurationError, ProviderError
from utils.workflow_config import resolve_workflow_config


class WritingPreflightTests(unittest.TestCase):
    def test_cli_rejects_untracked_external_idea_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            materials, template = root / "materials", root / "template"
            materials.mkdir()
            template.mkdir()
            (materials / "experimental_log.md").write_text("log")
            (root / "outside.md").write_text("idea")
            args = [
                "paper_writing_cli.py", "--raw_materials_dir", str(materials),
                "--latex_template_dir", str(template), "--idea_filename", "../outside.md",
                "--llm_provider", "gemini", "--llm_model", "gemini-3.1-pro-preview",
                "--citation_preflight", "start", "--preflight_dir", str(root / "preflight"),
            ]
            with patch.object(sys, "argv", args), patch(
                "paper_writing_cli.validate_workflow",
            ), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                paper_writing_cli.main()
            self.assertEqual(error.exception.code, 2)
            self.assertFalse((root / "preflight").exists())

    def test_cli_gate_continues_frozen_discovery_in_both_writer_variants(self):
        for plotting in (False, True):
            with self.subTest(plotting=plotting), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                materials, template, preflight = (root / name for name in ("materials", "template", "preflight"))
                materials.mkdir()
                template.mkdir()
                for path in (materials / "idea_sparse.md", materials / "experimental_log.md",
                             template / "template.tex", template / "guidelines.md"):
                    path.write_text("test", encoding="utf-8")
                issue = {"id": "C1", "hint": "Unavailable", "section": "Methods",
                         "reason": "no_verified_match"}
                discovery = WritingDiscovery({}, {}, {}, [issue], "2024-09")
                common = [
                    "paper_writing_cli.py", "--raw_materials_dir", str(materials),
                    "--latex_template_dir", str(template), "--preflight_dir", str(preflight),
                    "--llm_provider", "gemini", "--llm_model", "gemini-3.1-pro-preview",
                    "--research_cutoff", "2024-09", "--use_plotting", str(plotting),
                ]
                dismissal = root / "dismissals.json"
                dismissal.write_text(json.dumps([{"id": "C1", "section": "Methods",
                                                 "reason": "Not relevant"}]), encoding="utf-8")
                writer = ("methods.paper_writer_with_plotting.write_single_paper" if plotting
                          else "methods.paper_writer.write_single_paper")
                with patch("paper_writing_cli.validate_workflow"), patch(
                    "methods.writing_preflight.OutlineAgent",
                ), patch(
                    "methods.writing_preflight.HybridLiteratureAgent.discover", return_value=discovery,
                ) as discover, patch(writer) as generate, contextlib.redirect_stdout(io.StringIO()):
                    with patch.object(sys, "argv", common + ["--citation_preflight", "start"]):
                        paper_writing_cli.main()
                    with patch.object(sys, "argv", common + ["--citation_preflight", "recheck"]):
                        with self.assertRaises(SystemExit) as blocked:
                            paper_writing_cli.main()
                    self.assertEqual(blocked.exception.code, 2)
                    with patch.object(sys, "argv", common + [
                        "--citation_preflight", "recheck", "--citation_dismissals", str(dismissal),
                    ]):
                        paper_writing_cli.main()
                    with patch.object(sys, "argv", common + [
                        "--citation_preflight", "continue", "--output_dir", str(root / "output"),
                    ]):
                        paper_writing_cli.main()
                discover.assert_called_once()
                generate.assert_called_once()
                resumed = generate.call_args.kwargs["preflight_discovery"]
                self.assertEqual(resumed.unresolved_citations[0]["dismissal_reason"], "Not relevant")

    def test_repair_recheck_and_explicit_continuation_use_frozen_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            materials, template, library = (root / name for name in ("materials", "template", "library"))
            for path in (materials, template, library):
                path.mkdir()
            for path in (materials / "idea", materials / "log",
                         template / "template.tex", template / "guidelines.md"):
                path.write_text("test", encoding="utf-8")
            (library / "local_citations.json").write_text(json.dumps([{
                "hint": "ViT-B", "title": "Vision Transformer", "authors": ["A Author"],
                "year": 2020, "abstract": "Evidence.", "verified": True,
            }]), encoding="utf-8")
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion", search_provider="openalex",
                dotenv_path=root / ".env",
            )
            cache = LiteratureCache(root / "cache")
            path = root / "preflight"
            outline = {"section_plan": [{"section_title": "Methods", "subsections": [{
                "subsection_title": "Backbone", "citation_hints": ["ViT-B", "ViT-B"],
            }]}]}
            issue = {"id": "C1", "hint": "ViT-B", "section": "Methods - Backbone",
                     "reason": "no_verified_match",
                     "source": "section_plan[0].subsections[0].citation_hints[0]"}
            discovery = WritingDiscovery(outline, {}, {}, [issue], "2024-09")
            with patch("methods.writing_preflight.OutlineAgent") as outline_agent, patch(
                "methods.writing_preflight.HybridLiteratureAgent.discover", return_value=discovery,
            ) as discover:
                start_writing_preflight(path, materials, template, "idea", "log", "2024-09",
                                        config, cache, "a" * 64)
            outline_agent.return_value.run.assert_called_once()
            discover.assert_called_once()
            with self.assertRaisesRegex(ConfigurationError, "recheck"):
                reviewed_writing_discovery(path, "a" * 64, "library-hash", "2024-09")
            with patch("methods.writing_preflight.select_local_candidate",
                       side_effect=lambda config, issue, candidates, exact: candidates[0]):
                recheck_writing_preflight(path, materials, template, "idea", "log",
                                         config, cache, "a" * 64, library, None, "library-hash", "2024-09")
            checked = reviewed_writing_discovery(path, "a" * 64, "library-hash", "2024-09")
            self.assertEqual(checked.unresolved_citations, [])
            self.assertEqual(next(iter(checked.registry.values())).title, "Vision Transformer")
            self.assertEqual(checked.paper_sections["visiontransformer"], {"Methods - Backbone"})
            report = json.loads((path / "citation_preflight_report.json").read_text())
            self.assertEqual(report["resolved_citations"][0]["paper_title"], "Vision Transformer")
            with self.assertRaisesRegex(ConfigurationError, "library changed"):
                reviewed_writing_discovery(path, "a" * 64, "different", "2024-09")
            with patch("methods.writing_preflight.select_local_candidate",
                       side_effect=ProviderError("service unavailable")):
                with self.assertRaises(ProviderError):
                    recheck_writing_preflight(path, materials, template, "idea", "log",
                                             config, cache, "a" * 64, library, None,
                                             "library-hash", "2024-09")
            with self.assertRaisesRegex(ConfigurationError, "recheck"):
                reviewed_writing_discovery(path, "a" * 64, "library-hash", "2024-09")
            report = json.loads((path / "citation_preflight_report.json").read_text())
            self.assertEqual(report["status"], "recheck_in_progress")

    def test_dismissal_is_recorded_and_retained_in_draft(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            materials, template = root / "materials", root / "template"
            materials.mkdir()
            template.mkdir()
            config = resolve_workflow_config(provider_override="copilot", default_model="fusion",
                                             search_provider="openalex", dotenv_path=root / ".env")
            cache = LiteratureCache(root / "cache")
            path = root / "preflight"
            issue = {"id": "C1", "hint": "Unavailable", "section": "Methods",
                     "reason": "no_verified_match"}
            discovery = WritingDiscovery({}, {}, {}, [issue], "2024-09")
            with patch("methods.writing_preflight.OutlineAgent"), patch(
                "methods.writing_preflight.HybridLiteratureAgent.discover", return_value=discovery,
            ):
                start_writing_preflight(path, materials, template, "idea", "log", "2024-09",
                                        config, cache, "a" * 64)
            dismissals = root / "dismissals.json"
            dismissals.write_text(json.dumps([{"id": "C1", "section": "Methods",
                                               "reason": "Not relevant"}]), encoding="utf-8")
            recheck_writing_preflight(path, materials, template, "idea", "log",
                                     config, cache, "a" * 64, None, dismissals, None, "2024-09")
            result = reviewed_writing_discovery(path, "a" * 64, None, "2024-09")
            self.assertEqual(result.unresolved_citations[0]["dismissal_reason"], "Not relevant")

    def test_dismissed_exploration_task_does_not_add_local_papers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            materials, template, library = (root / name for name in ("materials", "template", "library"))
            for path in (materials, template, library):
                path.mkdir()
            (library / "local_citations.json").write_text(json.dumps([{
                "hint": "Example", "title": "Example", "authors": ["A Author"],
                "year": 2020, "abstract": "Evidence.", "verified": True,
            }]))
            config = resolve_workflow_config(provider_override="copilot", default_model="fusion",
                                             search_provider="openalex", dotenv_path=root / ".env")
            issue = {"id": "C1", "hint": "Query", "section": "Introduction",
                     "reason": "empty_discovery"}
            outline = {"intro_related_work_plan": {"introduction_strategy": {
                "search_directions": ["Query"],
            }}}
            discovery = WritingDiscovery(outline, {}, {}, [issue], "2024-09")
            cache, path = LiteratureCache(root / "cache"), root / "preflight"
            with patch("methods.writing_preflight.OutlineAgent"), patch(
                "methods.writing_preflight.HybridLiteratureAgent.discover", return_value=discovery,
            ):
                start_writing_preflight(path, materials, template, "idea", "log", "2024-09",
                                        config, cache, "a" * 64)
            dismissals = root / "dismissals.json"
            dismissals.write_text(json.dumps([{"id": "C1", "section": "Introduction", "reason": "Irrelevant"}]))
            with patch("methods.writing_preflight.select_local_candidate") as select:
                recheck_writing_preflight(path, materials, template, "idea", "log", config, cache,
                                         "a" * 64, library, dismissals, "library", "2024-09")
            select.assert_not_called()

    def test_exploration_miss_is_selected_only_once_per_recheck(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            materials, template, library = (root / name for name in ("materials", "template", "library"))
            for path in (materials, template, library):
                path.mkdir()
            (library / "local_citations.json").write_text(json.dumps([{
                "hint": "Query", "title": "Example", "authors": ["A Author"],
                "year": 2020, "abstract": "Evidence.", "verified": True,
            }]))
            config = resolve_workflow_config(provider_override="copilot", default_model="fusion",
                                             search_provider="openalex", dotenv_path=root / ".env")
            issue = {"id": "C1", "hint": "Query", "section": "Introduction",
                     "reason": "empty_discovery"}
            outline = {"intro_related_work_plan": {"introduction_strategy": {
                "search_directions": ["Query"],
            }}}
            discovery = WritingDiscovery(outline, {}, {}, [issue], "2024-09")
            cache, path = LiteratureCache(root / "cache"), root / "preflight"
            with patch("methods.writing_preflight.OutlineAgent"), patch(
                "methods.writing_preflight.HybridLiteratureAgent.discover", return_value=discovery,
            ):
                start_writing_preflight(path, materials, template, "idea", "log", "2024-09",
                                        config, cache, "a" * 64)
            with patch("methods.writing_preflight.select_local_candidate",
                       side_effect=lambda config, issue, candidates, exact: candidates[0]) as select:
                result = recheck_writing_preflight(
                    path, materials, template, "idea", "log", config, cache,
                    "a" * 64, library, None, "library", "2024-09",
                )
            select.assert_called_once()
            self.assertEqual(result.payload["review"]["remaining"], [])
            self.assertEqual(result.payload["review"]["supplemental"], [])
