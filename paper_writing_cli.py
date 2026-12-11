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

import argparse
import sys
import os
import shutil
from datetime import datetime
from dataclasses import asdict
from pathlib import Path

from utils.domain_profile import (
    DEFAULT_PROFILE, DomainProfileError, active_profile_name, available_profiles, load_profile,
    set_active_profile,
)
from utils.llm_adapters import BackendError, ConfigurationError
from utils.workflow_config import has_figure_files, resolve_workflow_config, validate_workflow
from utils.literature_cache import LiteratureCache


def main():
    parser = argparse.ArgumentParser(
        description="CLI for generating a single paper from the Paper Orchestra pipeline."
    )

    parser.add_argument(
        "--raw_materials_dir",
        required=True,
        help="Directory containing the raw materials (e.g. idea and experimental log).",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to output the generated paper. If not specified, an automatic folder is created.",
    )
    parser.add_argument(
        "--latex_template_dir",
        required=True,
        help="Directory containing the LaTeX template (e.g. cvpr2025/iclr2025).",
    )
    parser.add_argument(
        "--idea_filename",
        default="idea_sparse.md",
        help="Filename of the idea document within raw_materials. Default: idea_sparse.md",
    )
    parser.add_argument(
        "--experimental_log_filename",
        default="experimental_log.md",
        help="Filename of the experimental log within raw_materials. Default: experimental_log.md",
    )
    parser.add_argument(
        "--writer_model_name",
        default=None,
        help="LLM for writer and literature agents.",
    )
    parser.add_argument(
        "--reflection_model_name",
        default=None,
        help="LLM for reflection agents.",
    )
    parser.add_argument("--llm_provider", help="Writing provider: gemini, openai, or copilot.")
    parser.add_argument("--llm_model", help="Default model for the selected provider.")
    parser.add_argument(
        "--llm_timeout", type=float, metavar="SECONDS",
        help="Per-attempt model request timeout. Overrides LLM_TIMEOUT in the environment or .env; default: 1500 seconds (25 minutes).",
    )
    parser.add_argument(
        "--llm_agent_model", action="append", default=[], metavar="AGENT=MODEL",
        help="Override the model for outline, literature, section, review, refinement, or formatting.",
    )
    parser.add_argument("--llm_fusion_tier", choices=("standard", "high", "max"))
    parser.add_argument(
        "--literature_search", choices=("gemini_google", "semantic_scholar", "openalex"),
        help="Literature discovery backend, independent of the writing provider.",
    )
    parser.add_argument(
        "--refresh_literature_cache", action="store_true",
        help="Bypass saved literature responses and replace them with fresh successful responses.",
    )
    parser.add_argument(
        "--clear_literature_cache", action="store_true",
        help="Delete saved literature responses before starting this workflow.",
    )
    parser.add_argument(
        "--research_cutoff",
        default=None,
        help="Year-Month cutoff date for literature review (e.g., 2024-11). If not provided, defaults to current Year-Month.",
    )
    parser.add_argument(
        "--citation_preflight", choices=("start", "recheck", "continue"),
        help="Opt in to citation discovery, repair checks, and explicit continuation.",
    )
    parser.add_argument("--preflight_dir", type=Path, help="Directory holding the citation preflight.")
    parser.add_argument("--citation_library_dir", type=Path, help="Directory containing local_citations.json.")
    parser.add_argument("--citation_dismissals", type=Path, help="JSON list of documented citation dismissals.")
    parser.add_argument(
        "--use_plotting",
        type=lambda x: (str(x).lower() in ["true", "1", "yes"]),
        default=False,
        help="Enable plotting agent workflow to generate figures from code.",
    )
    parser.add_argument(
        "--plotting_model_name",
        default="gemini-3.1-pro-preview",
        help="LLM for the plotting agent.",
    )
    parser.add_argument(
        "--image_model_name",
        default="gemini-3-pro-image-preview",
        help="Vision model if required by plotting agent.",
    )
    parser.add_argument(
        "--plotting_max_critic_rounds",
        type=int,
        default=3,
        help="Maximum rounds of self-correction in the plotting agent.",
    )

    parser.add_argument(
        "--domain_profile",
        default=None,
        help="Domain profile for the writing and review prompts (a name under profiles/). "
        f"Available: {', '.join(available_profiles())}. Default: {DEFAULT_PROFILE}, "
        "or the PAPER_ORCHESTRA_DOMAIN_PROFILE environment variable.",
    )

    args = parser.parse_args()
    try:
        domain_profile = set_active_profile(args.domain_profile or active_profile_name())
    except DomainProfileError as exc:
        parser.error(str(exc))
    if not args.citation_preflight and any(
        (args.preflight_dir, args.citation_library_dir, args.citation_dismissals)
    ):
        parser.error("Citation preflight options require --citation_preflight.")
    if args.citation_dismissals and args.citation_preflight != "recheck":
        parser.error("--citation_dismissals is only used during preflight recheck.")
    literature_cache = LiteratureCache(
        Path(__file__).resolve().parent / ".literature_cache",
        refresh=args.refresh_literature_cache,
    )

    agent_models = {}
    for override in args.llm_agent_model:
        agent, separator, model = override.partition("=")
        if not separator or agent not in (
            "outline", "literature", "section", "review", "refinement", "formatting"
        ) or not model.strip() or agent in agent_models:
            parser.error("Each --llm_agent_model must be a unique AGENT=MODEL.")
        agent_models[agent] = model
    try:
        config = resolve_workflow_config(
            provider_override=args.llm_provider,
            default_model=args.llm_model,
            writer_model=args.writer_model_name,
            reflection_model=args.reflection_model_name,
            agent_models=agent_models,
            search_provider=args.literature_search,
            fusion_tier=args.llm_fusion_tier,
            timeout=args.llm_timeout,
        )
        for agent in ("outline", "literature", "section", "review", "refinement", "formatting"):
            config.model_for(agent)
        if args.use_plotting and config.provider in ("copilot", "openai"):
            raise ConfigurationError("Plotting is not supported with this writing provider.")
    except ConfigurationError as exc:
        parser.error(str(exc))

    if args.research_cutoff is None:
        args.research_cutoff = datetime.now().strftime("%Y-%m")

    if not os.path.exists(args.raw_materials_dir):
        print(
            f"Error: Raw materials directory '{args.raw_materials_dir}' does not exist."
        )
        sys.exit(1)

    use_configured_workflow = bool(
        config.provider or config.search_explicit or config.timeout_explicit or agent_models
    )
    if use_configured_workflow:
        try:
            validate_workflow(config, requires_section_images=has_figure_files(args.raw_materials_dir))
        except ConfigurationError as exc:
            parser.error(str(exc))

    preflight_discovery = None
    if args.citation_preflight:
        from methods.writing_preflight import (
            recheck_writing_preflight, reviewed_writing_discovery, start_writing_preflight,
        )
        from utils.citation_preflight import input_fingerprint

        if args.preflight_dir is None:
            parser.error("--preflight_dir is required with --citation_preflight.")
        if args.citation_preflight == "continue" and not args.output_dir:
            parser.error("--output_dir is required when continuing a citation preflight.")
        materials = Path(args.raw_materials_dir).resolve()
        template = Path(args.latex_template_dir).resolve()
        preflight_dir = args.preflight_dir.resolve()
        library = args.citation_library_dir.resolve() if args.citation_library_dir else None
        if not materials.is_dir() or not template.is_dir():
            parser.error("Preflight materials and template inputs must be directories.")
        for filename in (args.idea_filename, args.experimental_log_filename):
            input_path = materials / filename
            if (
                Path(filename).is_absolute() or not input_path.resolve().is_relative_to(materials)
                or not input_path.is_file()
            ):
                parser.error("Preflight idea and log files must exist inside the raw-materials directory.")
        if any(not (template / name).is_file() for name in ("template.tex", "guidelines.md")):
            parser.error("The preflight template requires template.tex and guidelines.md.")
        if any(preflight_dir.is_relative_to(path) or path.is_relative_to(preflight_dir)
               for path in (materials, template)):
            parser.error("The preflight directory must be separate from input directories.")
        if library and any(library.is_relative_to(path) or path.is_relative_to(library)
                           for path in (materials, template, preflight_dir)):
            parser.error("The citation library must be separate from input and preflight directories.")
        if library and not (library / "local_citations.json").is_file():
            parser.error("The citation library must contain local_citations.json.")
        if args.citation_preflight == "continue":
            output = Path(args.output_dir).resolve()
            if output.exists():
                parser.error("Continuing a citation preflight requires a new output directory.")
            if any(output.is_relative_to(path) or path.is_relative_to(output)
                   for path in (materials, template, preflight_dir, library) if path is not None):
                parser.error("The output directory must be separate from inputs and the preflight.")
        settings = {
            "config": asdict(config), "cutoff": args.research_cutoff,
            "idea_filename": args.idea_filename, "experimental_log_filename": args.experimental_log_filename,
            "use_plotting": args.use_plotting, "plotting_model_name": args.plotting_model_name,
            "image_model_name": args.image_model_name,
            "plotting_max_critic_rounds": args.plotting_max_critic_rounds,
            "domain_profile": domain_profile, "domain_profile_fields": load_profile(domain_profile),
        }
        try:
            fingerprint = input_fingerprint(settings, {"materials": materials, "template": template})
            library_fingerprint = (
                input_fingerprint({}, {"library": library}) if library else None
            )
            if args.citation_preflight == "start":
                if args.clear_literature_cache:
                    literature_cache.clear()
                start_writing_preflight(
                    preflight_dir, materials, template, args.idea_filename, args.experimental_log_filename,
                    args.research_cutoff, config, literature_cache, fingerprint,
                )
                print(f"Citation preflight saved in {preflight_dir}. Run recheck before continuing.")
                return
            if args.citation_preflight == "recheck":
                snapshot = recheck_writing_preflight(
                    preflight_dir, materials, template, args.idea_filename, args.experimental_log_filename,
                    config, literature_cache, fingerprint, library, args.citation_dismissals,
                    library_fingerprint, args.research_cutoff,
                )
                remaining = snapshot.payload["review"]["remaining"]
                print(f"Citation preflight: {len(remaining)} unresolved; see citation_preflight_report.json.")
                if remaining:
                    sys.exit(2)
                return
            preflight_discovery = reviewed_writing_discovery(
                preflight_dir, fingerprint, library_fingerprint, args.research_cutoff,
            )
        except (BackendError, OSError, ValueError) as exc:
            print(f"Citation preflight failed: {exc}", file=sys.stderr)
            sys.exit(1)

    if args.output_dir:
        base_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = f"./paper_output_{timestamp}"

    if preflight_discovery is not None:
        try:
            os.makedirs(base_dir, exist_ok=False)
        except OSError as exc:
            print(f"Cannot create a new preflight output directory: {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        os.makedirs(base_dir, exist_ok=True)
    if args.clear_literature_cache:
        literature_cache.clear()

    target_raw_materials = os.path.join(base_dir, "raw_materials")
    if os.path.abspath(target_raw_materials) != os.path.abspath(args.raw_materials_dir):
        if os.path.exists(target_raw_materials):
            if preflight_discovery is not None:
                print("Preflight output raw materials already exist; refusing to overwrite.", file=sys.stderr)
                sys.exit(1)
            shutil.rmtree(target_raw_materials)
        shutil.copytree(args.raw_materials_dir, target_raw_materials)

    if not args.use_plotting:
        has_figures = False
        figures_dir = os.path.join(args.raw_materials_dir, "figures")
        if os.path.exists(figures_dir):
            for f in os.listdir(figures_dir):
                if f.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
                    has_figures = True
                    break

        if not has_figures:
            print("\n" + "=" * 80)
            print(
                f"⚠️ WARNING: No figures (.pdf, .png, .jpg) detected in the {figures_dir} directory."
            )
            print(
                "Since you are running WITHOUT plotting, we are using the provided materials directly."
            )
            print(
                f"Please make sure you provide all necessary figures inside {figures_dir}."
            )
            print("If figures are missing, compilation may fail.")
            print(
                f"If you don't have figures, you can use the plotting agent to generate them by running with --use_plotting."
            )
            print("=" * 80 + "\n")

    if args.use_plotting:
        from methods.paper_writer_with_plotting import write_single_paper

        print(f"🚀 Starting Paper Generation (WITH PLOTTING) in {base_dir}")
        write_single_paper(
            base_dir=base_dir,
            latex_template_dir=args.latex_template_dir,
            idea_filename=args.idea_filename,
            experimental_log_filename=args.experimental_log_filename,
            writer_model_name=config.model_for("section"),
            reflection_model_name=config.model_for("refinement"),
            plotting_model_name=args.plotting_model_name,
            image_model_name=args.image_model_name,
            research_cutoff=args.research_cutoff,
            plotting_max_critic_rounds=args.plotting_max_critic_rounds,
            literature_cache=literature_cache,
            **({"preflight_discovery": preflight_discovery} if preflight_discovery is not None else {}),
            **({"workflow_config": config} if use_configured_workflow or preflight_discovery is not None else {}),
        )
    else:
        from methods.paper_writer import write_single_paper

        provided_figures_dir = os.path.join(args.raw_materials_dir, "figures")
        print(
            f"🚀 Starting Paper Generation (WITHOUT PLOTTING), with figures stored in {provided_figures_dir}"
        )
        write_single_paper(
            base_dir=base_dir,
            latex_template_dir=args.latex_template_dir,
            idea_filename=args.idea_filename,
            experimental_log_filename=args.experimental_log_filename,
            writer_model_name=config.model_for("section"),
            reflection_model_name=config.model_for("refinement"),
            research_cutoff=args.research_cutoff,
            literature_cache=literature_cache,
            **({"preflight_discovery": preflight_discovery} if preflight_discovery is not None else {}),
            **({"workflow_config": config} if use_configured_workflow or preflight_discovery is not None else {}),
        )


if __name__ == "__main__":
    main()
