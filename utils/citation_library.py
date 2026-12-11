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

"""Prepare local citation metadata for human review."""

import json
import re
from pathlib import Path

import pymupdf

from utils.llm_adapters import ConfigurationError


def prepare_library(
    pdf_paths: list[Path], manifest_path: Path, hints: dict[Path, str] | None = None,
) -> None:
    """Create an unverified manifest; never overwrite an existing library."""
    if not pdf_paths:
        raise ConfigurationError("At least one citation PDF is required.")
    manifest_path = manifest_path.resolve()
    root = manifest_path.parent
    hints = {path.resolve(): hint for path, hint in (hints or {}).items()}
    entries = []
    seen = set()
    for supplied in pdf_paths:
        pdf = supplied.resolve()
        if not pdf.is_relative_to(root) or pdf.suffix.lower() != ".pdf":
            raise ConfigurationError("Citation PDFs must be inside the library directory.")
        if pdf in seen:
            raise ConfigurationError("Citation PDFs must not be repeated.")
        seen.add(pdf)
        with pymupdf.open(pdf) as document:
            if document.needs_pass or not document.is_pdf or not len(document):
                raise ConfigurationError(f"Cannot read citation PDF: {pdf.name}")
            metadata = document.metadata
            text = "\n".join(page.get_text() for page in document[:2])
            years = set(re.findall(r"\b(?:19|20)[0-9]{2}\b", text[:4000]))
            match = re.search(
                r"(?:^|\n)\s*abstract\s*[:.\-]?\s*(.+?)(?=\n\s*(?:keywords|"
                r"index terms|1\s*[.\s]\s*introduction|introduction)\b|\Z)",
                text, re.IGNORECASE | re.DOTALL,
            )
            entries.append({
                "hint": hints.get(pdf, ""),
                "title": (metadata.get("title") or "").strip(),
                "authors": [name.strip() for name in (metadata.get("author") or "").split(";")
                            if name.strip()],
                "year": int(next(iter(years))) if len(years) == 1 else None,
                "abstract": match.group(1).strip() if match else "",
                "verified": False,
                "pdf": str(pdf.relative_to(root)),
            })
    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(entries, file, indent=2, ensure_ascii=False)
        file.write("\n")
