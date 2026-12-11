# Citation preflight

Citation preflight is an opt-in workflow for writing and assessment:

1. **Start**: generate the writing outline or source assessment, discover
   literature, and save the plan, candidates, and citation misses.
2. **Recheck**: review downloaded PDFs locally, supply verified metadata, and
   recheck the saved misses. Repeat as needed.
3. **Continue**: explicitly proceed from the checked snapshot into writing or
   roadmap generation.

Preflight does not change ordinary runs. It is not an offline mode: starting
uses the configured model and search service, and rechecking may use the model
to select relevant local papers. Search-service and model failures remain
errors. A clear check means no *recorded* misses remain; it does not establish
exhaustive literature coverage or scientific validity.

The workflows share the library and checking mechanism, not the discovery
snapshot: writing starts from its outline; assessment starts from source-paper
observations. Each snapshot directory must be new and separate from the
inputs and the citation library. The normal assessment workflow still requires
a fresh output directory and does not resume a preflight automatically.

## Start

Pin the cutoff and reuse the same inputs and model options on every invocation.
For writing:

```bash
python paper_writing_cli.py \
  --raw_materials_dir /research/materials \
  --latex_template_dir templates/cvpr2025 \
  --llm_provider copilot --llm_model fusion --literature_search openalex \
  --research_cutoff 2026-12 \
  --citation_preflight start --preflight_dir /research/preflight/write_001
```

Inspect `literature_agent_output/unresolved_citations.json` inside the preflight
directory. The start stops before introduction synthesis, section writing,
plotting, and refinement.

For assessment:

```bash
python paper_assessment_cli.py \
  --paper_pdf /research/source/paper.pdf \
  --llm_provider copilot --llm_model fusion --literature_search openalex \
  --research_cutoff 2026-12 \
  --citation_preflight start --preflight_dir /research/preflight/assessment_001
```

Inspect `unresolved_citations.json` inside the preflight directory. Assessment
performs source ingestion and source assessment, then stops before the roadmap.
An assessment miss can describe a specific paper **or** a broad query for which
no usable candidates were found.

## Prepare a local library

Place downloaded PDFs in a separate library directory. Create an editable
manifest without overwriting an existing one:

```bash
python citation_library_cli.py \
  --pdf /research/citations/paper.pdf \
  --manifest /research/citations/local_citations.json \
  --unresolved_report /research/preflight/write_001/literature_agent_output/unresolved_citations.json \
  --link /research/citations/paper.pdf=CITATION_ID
```

Replace `CITATION_ID` with an ID from the report. Repeat `--pdf` and `--link`
for additional PDFs, or omit the report and links and enter each hint manually.
An ID appearing in multiple sections must have the same hint. For an assessment
report, use its own `unresolved_citations.json`; after a recheck, the
`citation_preflight_report.json` also contains the remaining misses.

PDF text and metadata are extracted locally. Suggestions may be missing or
incorrect: edit each entry, supply the verified title, author list, publication
year, abstract, and hint, and set `verified` to `true` only after checking them.
All entries in the active manifest must be complete and verified. The optional
`publication_date`, `venue`, and `url` follow the
[writing repair schema](../README.md#unresolved-citations-and-local-repair).
The `pdf` path must stay inside the library directory, and the PDF's extractable
text must contain the supplied title and abstract. Image-only PDFs need local
OCR or other text extraction before use. Preparation does not perform OCR.

To add PDFs later, prepare a separate new manifest in the same library directory,
then manually merge its reviewed entries into `local_citations.json`; preparation
never overwrites an existing manifest. Hints must be unique ignoring case and
surrounding whitespace. Keep the library outside the writing raw-materials and
template directories and outside either preflight directory.

Only confirmed metadata and abstracts are used as evidence; a PDF's full text
is not supplied to the workflows as support. Rechecking may send confirmed
titles and abstracts to the configured model provider for relevance selection.
The normal workflows also send their existing research inputs to configured
providers. Protect PDFs, manifests, snapshots, reports, and caches as sensitive
research data.

## Recheck and dismissals

Use the same writing options as in the start command, replacing the last line
with:

```text
--citation_preflight recheck --preflight_dir /research/preflight/write_001 \
--citation_library_dir /research/citations
```

For assessment, use the same assessment options and its own preflight directory.
The library is optional if no local papers are needed. Recheck writes
`citation_preflight_report.json`: exit `0` means ready and exit `2` means misses
remain. Review its resolved and supplemental paper selections before
continuing; model-based selection is not a guarantee of relevance or identity.
The original discovered candidates and tasks are reused; recheck does
not repeat the online searches. Relevant local papers supplement discovery.
A specific assessment paper miss requires matching title and any available
author/year information; ambiguous identities remain unresolved. A relevant
local paper may satisfy a broad assessment query. The exclusive research cutoff
still applies. A library entry explicitly linked to a hint is considered before
other local entries for that hint, but can still be rejected as a mismatch.

For a miss that should not be repaired, create a JSON array with its exact ID
and section from the report:

```json
[
  {"id": "C1234567890", "section": "assessment_literature", "reason": "Not relevant to this study."}
]
```

Pass `--citation_dismissals /research/dismissals.json` to **recheck**. Repeat
that option on later rechecks to retain the decisions. Unknown or duplicate
dismissals and empty reasons are rejected. Dismissals remain visible in final
outputs and do not become supporting evidence: a writing PDF remains visibly
incomplete, and an assessment remains partial.

## Continue or refresh

After recheck reports ready, use the same options and library, replacing the
last line with:

```text
--citation_preflight continue --preflight_dir /research/preflight/write_001 \
--citation_library_dir /research/citations --output_dir /research/output/write_001
```

For assessment, use its input options, preflight directory, and a new assessment
output directory. Continue does not regenerate the outline, source assessment,
queries, or search results. The output directory must not already exist. If
input contents or workflow settings changed, start a new preflight. If the
library changed after recheck, recheck again. Preflight fingerprints reject
symlinks inside input and library directories.

To refresh discovery, start a **new** preflight directory. Add
`--refresh_literature_cache` to refresh cached searches. Existing snapshots are
not overwritten or resumed as ordinary runs.
