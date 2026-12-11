import os
import re
import unittest
from hashlib import sha256
from unittest import mock

from autoraters import agent_review
from methods.prompts import (
    content_refinement_agent, format_agent, literature_review_agent, outline_agent,
    section_writing_agent,
)
from utils import domain_profile, paper_banana_utils as pb
from utils.domain_profile import DomainProfileError, render_prompt

# SHA-256 of each prompt as it was before domain profiles existed.
ORIGINAL_HASHES = {
    "outline": "90066b72283d288a7b0ec0bbfe62d6f2fc2de4af4ec3cf68ed2a2a0e29afdaaa",
    "section": "18201151a8211f1c6809759d1389e9c6687cb7a03a33a17d79001fe9ceba141f",
    "literature_writer": "a3a2d2d6aae700654a677b718693cd229f94c36a330b41e71cc8e7fc532b8878",
    "refinement": "42cb6e2dca71db2f99f80406007839c85888056cf6c263e551250861aff11ba9",
    "format": "46f2d81af45f595ff367f75f4c19fdf8185d3fcb00eca3d078122cc2b35023fa",
    "meta_reviewer": "3d48445ef32e1e138267a43a20f6fd5d42d7965601b22571bba4ace6fcd24418",
    "banana_DIAGRAM_CRITIC_AGENT_SYSTEM_PROMPT": "0635787a9a08604cf4f1bf27378984a712ba38277020d190afaa204130158532",
    "banana_DIAGRAM_PLANNER_AGENT_SYSTEM_PROMPT": "b3fc12a758ae5b8daf232e7db3cdd354f97002c46bd994d3ce37b3276567d3a6",
    "banana_DIAGRAM_RETRIEVER_AGENT_SYSTEM_PROMPT": "49803c9f5f762f34842f8303edff0a0ddffab342ec9ca89af71bb466317db508",
    "banana_DIAGRAM_STYLIST_AGENT_SYSTEM_PROMPT": "28413ec198ecea74354a9aa2b1390252b1145589ef77b527e2aa4d1138c50287",
    "banana_DIAGRAM_VISUALIZER_AGENT_SYSTEM_PROMPT": "8e8e7d19ece3283c0a872a320df6997b9b22d4a76af888ec89673b3fedcddeae",
    "banana_PLOT_CRITIC_AGENT_SYSTEM_PROMPT": "995b025a2322b495cc04cbeffe06686c663584179cd77c24d0c49be7a93e2fc6",
    "banana_PLOT_PLANNER_AGENT_SYSTEM_PROMPT": "3ee46603d1aa174d104f557953e080cb3978ba168d2ba45118ff591b0b1b5eef",
    "banana_PLOT_RETRIEVER_AGENT_SYSTEM_PROMPT": "3e36e5145ba16cb11128621c74184413d3a01730f807caa55be3c46c5b5015f4",
    "banana_PLOT_STYLIST_AGENT_SYSTEM_PROMPT": "7c0b6f8c81119a9bcfe73d28294fce5d35453a12b0ed54f9400b6e24fbdfc021",
    "banana_PLOT_VISUALIZER_AGENT_SYSTEM_PROMPT": "37abd353d197331633e310274a9839a0e21bcbd0a868f65190f69aceeb83bd20",}

ML_TERMS = re.compile(
    r"NeurIPS|ICML|CVPR|ICLR|ResNet|Transformer|\bLLMs?\b(?! reviewer)|VLM|AdamW|ImageNet|\bML\b|"
    r"machine learning|\bAI (?:researcher|conference)|video|diffusion|LoRA",
    re.IGNORECASE,
)


def _prompts():
    items = {
        "outline": (outline_agent.outline_agent_system_prompt, True),
        "section": (section_writing_agent.section_writing_agent_prompt, False),
        "literature_writer": (literature_review_agent.literature_review_agent_writter_prompt, True),
        "refinement": (content_refinement_agent.content_refinement_agent_system_prompt, False),
        "format": (format_agent.format_agent_system_prompt, False),
        "meta_reviewer": (agent_review.meta_reviewer_system_prompt, True),
    }
    for name in dir(pb):
        if name.endswith("_AGENT_SYSTEM_PROMPT"):
            items["banana_" + name] = (getattr(pb, name), False)
    return items


class DomainProfileTest(unittest.TestCase):
    def test_default_profile_renders_the_original_prompts(self):
        for name, (template, format_safe) in _prompts().items():
            with self.subTest(prompt=name):
                rendered = render_prompt(template, format_safe=format_safe, profile="ai_ml")
                self.assertEqual(ORIGINAL_HASHES[name], sha256(rendered.encode()).hexdigest())

    def test_real_time_cps_profile_has_no_ml_wording(self):
        for name, (template, format_safe) in _prompts().items():
            with self.subTest(prompt=name):
                rendered = render_prompt(template, format_safe=format_safe, profile="real_time_cps")
                self.assertNotIn("[[", rendered.replace("[[[", "").replace("]]]", ""))
                self.assertIsNone(ML_TERMS.search(rendered), ML_TERMS.search(rendered))
        fields = domain_profile.load_profile("real_time_cps")
        for key in ("discovery_venues", "hint_subject_examples", "hint_rewrite_example"):
            self.assertIsNone(ML_TERMS.search(fields[key]), key)

    def test_format_safe_prompts_survive_str_format(self):
        for profile in domain_profile.available_profiles():
            rendered = render_prompt(
                outline_agent.outline_agent_system_prompt, format_safe=True, profile=profile
            ).format(cutoff_date="2026-12")
            self.assertIn('"plotting_plan"', rendered)

    def test_unknown_profile_and_unknown_field_are_rejected(self):
        with self.assertRaises(DomainProfileError):
            domain_profile.load_profile("nope")
        with self.assertRaises(DomainProfileError):
            domain_profile.load_profile("../ai_ml")
        with self.assertRaises(DomainProfileError):
            render_prompt("[[not_a_field]]", profile="ai_ml")

    def test_every_profile_defines_the_same_fields(self):
        for name in domain_profile.available_profiles():
            self.assertEqual(domain_profile.REQUIRED_FIELDS, set(domain_profile.load_profile(name)))

    def test_active_profile_comes_from_the_environment(self):
        with mock.patch.dict(os.environ, {domain_profile.PROFILE_ENV: "real_time_cps"}):
            self.assertEqual("real_time_cps", domain_profile.active_profile_name())
            self.assertTrue(domain_profile.style_guide_path("plot", "/pb").is_file())
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual("ai_ml", domain_profile.active_profile_name())
            self.assertEqual(
                "/pb/style_guides/neurips2025_plot_style_guide.md",
                str(domain_profile.style_guide_path("plot", "/pb")),
            )


if __name__ == "__main__":
    unittest.main()
