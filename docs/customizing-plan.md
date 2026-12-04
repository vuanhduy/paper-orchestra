For literature systhesis, the current agent is using Gemini with Google search enabled to find relevent research. We need to adjut this when switching to another provider.

Extend a research paper:
- Review a given reasearch paper: identify the strength and weakness of the paper.
- Take the review as input to extend the paper.

This project is AI/ML-focus. Let adjust it to our own research domain. Here are some points of customizing:
- The strongest evidence is in the writing system prompts: the outline and writing agents explicitly assume a senior AI researcher, and the section writer asks for a top-tier ML-conference style. The outline also names AI/ML venues and models as examples (outline prompt, section-writing prompt, literature-review prompt).
- Plot styling is also tuned to NeurIPS, and the paper-review evaluators reference machine-learning conferences (plot prompts, review prompts).
- Some prompts are more general: they accept an idea, experimental log, and target template, while the shared no-leakage instruction is domain-neutral (shared prompt). The literature-search instructions follow the supplied research topic, though their venue examples lean toward AI/ML (literature agent).

