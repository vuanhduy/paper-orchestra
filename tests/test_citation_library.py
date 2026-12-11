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

import pymupdf

from citation_library_cli import main
from utils.citation_library import prepare_library
from utils.citation_preflight import (
    CitationSnapshot, input_fingerprint, load_snapshot, save_snapshot, select_local_candidate,
)
from utils.llm_adapters import ConfigurationError, InvalidOutputError
from utils.workflow_config import resolve_workflow_config


class CitationLibraryTests(unittest.TestCase):
    def test_prepare_pdf_with_prior_miss_is_unverified_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "paper.pdf"
            with pymupdf.open() as document:
                page = document.new_page()
                page.insert_text((72, 72), "Abstract\nEvidence from the paper.\nIntroduction")
                document.set_metadata({"title": "Example Study", "author": "A Author"})
                document.save(pdf)
            report = root / "unresolved.json"
            report.write_text(json.dumps({"unresolved_citations": [
                {"id": "C123", "hint": "Example citation", "section": "Methods"},
            ]}), encoding="utf-8")
            manifest = root / "local_citations.json"
            args = ["--pdf", str(pdf), "--manifest", str(manifest),
                    "--unresolved_report", str(report), "--link", f"{pdf}=C123"]
            self.assertEqual(main(args), 0)
            entries = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(entries[0]["hint"], "Example citation")
            self.assertEqual(entries[0]["title"], "Example Study")
            self.assertIn("Evidence from the paper.", entries[0]["abstract"])
            self.assertIsNone(entries[0]["year"])
            self.assertFalse(entries[0]["verified"])
            previous = manifest.read_bytes()
            self.assertEqual(main(args), 1)
            self.assertEqual(manifest.read_bytes(), previous)

    def test_rejects_pdf_outside_library(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "library"
            library.mkdir()
            with self.assertRaises(ConfigurationError):
                prepare_library([root / "paper.pdf"], library / "local_citations.json")

    def test_suggests_only_an_unambiguous_year_without_verifying_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, text, expected in (
                ("single", "Example study 2022", 2022),
                ("ambiguous", "Example study 2022 cites 2020", None),
            ):
                pdf = root / f"{name}.pdf"
                with pymupdf.open() as document:
                    document.new_page().insert_text((72, 72), text)
                    document.save(pdf)
                manifest = root / f"{name}.json"
                prepare_library([pdf], manifest)
                entry = json.loads(manifest.read_text())[0]
                self.assertEqual(entry["year"], expected)
                self.assertFalse(entry["verified"])

    def test_snapshot_rejects_changed_inputs_or_workflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.txt"
            source.write_text("original", encoding="utf-8")
            fingerprint = input_fingerprint({"cutoff": "2025-01"}, {"source": source})
            save_snapshot(root, CitationSnapshot(
                workflow="writing", fingerprint=fingerprint, payload={"misses": ["C1"]},
            ))
            self.assertEqual(load_snapshot(root, "writing", fingerprint).payload["misses"], ["C1"])
            with self.assertRaisesRegex(ConfigurationError, "different workflow"):
                load_snapshot(root, "assessment", fingerprint)
            source.write_text("changed", encoding="utf-8")
            changed = input_fingerprint({"cutoff": "2025-01"}, {"source": source})
            with self.assertRaisesRegex(ConfigurationError, "changed"):
                load_snapshot(root, "writing", changed)

    def test_input_fingerprint_detects_directories_and_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before = input_fingerprint({}, {"materials": root})
            (root / "figures").mkdir()
            self.assertNotEqual(before, input_fingerprint({}, {"materials": root}))
            (root / "link").symlink_to(root / "figures", target_is_directory=True)
            with self.assertRaisesRegex(ConfigurationError, "symlinks"):
                input_fingerprint({}, {"materials": root})

    def test_local_selection_rejects_model_ids_not_in_candidates(self):
        config = resolve_workflow_config(provider_override="copilot", default_model="fusion")
        issue = {"hint": "Example", "section": "Methods"}
        candidate = {"paperId": "local:example", "title": "Example", "year": 2020, "abstract": "Evidence."}
        with patch("utils.citation_preflight.generate_for_agent",
                   return_value=SimpleNamespace(output={"paper_id": "invented"})) as model:
            with self.assertRaises(InvalidOutputError):
                select_local_candidate(config, issue, [candidate], exact=True)
            self.assertIsNone(select_local_candidate(config, issue, [], exact=True))
            model.assert_called_once()

    def test_explicit_report_link_is_prioritized_for_selection(self):
        config = resolve_workflow_config(provider_override="copilot", default_model="fusion")
        issue = {"hint": "Example", "section": "Methods"}
        linked = {"paperId": "local:example", "title": "Linked", "year": 2020, "abstract": "Evidence."}
        other = {"paperId": "local:other", "title": "Other", "year": 2020, "abstract": "Evidence."}
        with patch("utils.citation_preflight.generate_for_agent",
                   return_value=SimpleNamespace(output={"paper_id": "local:example"})) as model:
            self.assertEqual(select_local_candidate(config, issue, [other, linked], exact=True), linked)
        prompt = model.call_args.args[2][0].text
        self.assertIn("Linked", prompt)
        self.assertNotIn('"title": "Other"', prompt)
