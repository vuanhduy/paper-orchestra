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

"""Prepare an editable citation library from locally available PDFs."""

import argparse
import json
import sys
from pathlib import Path

from utils.citation_library import prepare_library
from utils.llm_adapters import ConfigurationError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, action="append", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--unresolved_report", type=Path)
    parser.add_argument("--link", action="append", default=[], metavar="PDF=ID")
    args = parser.parse_args(argv)
    try:
        if args.link and not args.unresolved_report:
            raise ConfigurationError("--link requires --unresolved_report.")
        hints: dict[Path, str] = {}
        if args.unresolved_report:
            report = json.loads(args.unresolved_report.read_text(encoding="utf-8"))
            if not isinstance(report, dict) or not isinstance(report.get("unresolved_citations"), list):
                raise ConfigurationError("Invalid unresolved citation report.")
            for link in args.link:
                path, separator, identifier = link.rpartition("=")
                matches = [issue.get("hint") for issue in report["unresolved_citations"]
                           if isinstance(issue, dict) and issue.get("id") == identifier]
                if (
                    not separator or not path or not matches
                    or any(not isinstance(hint, str) or not hint.strip() for hint in matches)
                    or len(set(matches)) != 1
                ):
                    raise ConfigurationError("Each --link must identify one report hint.")
                resolved = Path(path).resolve()
                if resolved in hints or resolved not in {pdf.resolve() for pdf in args.pdf}:
                    raise ConfigurationError("Each linked PDF must be supplied once with --pdf.")
                hints[resolved] = matches[0]
        prepare_library(args.pdf, args.manifest, hints)
    except (ConfigurationError, OSError, ValueError, RuntimeError) as exc:
        print(f"Citation preparation failed: {exc}", file=sys.stderr)
        return 1
    print("Review every entry and set verified to true only after checking its metadata and abstract.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
