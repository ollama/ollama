---
name: skill-creator
description: Create or update a reusable Ollama skill for a recurring task or workflow.
---
Clarify the trigger, expected outcome and how to verify it. Inspect related skills and preserve existing customizations. Use .ollama/skills for a project skill, or ~/.ollama/skills for a personal skill unless OLLAMA_SKILLS overrides it.

Write NAME/SKILL.md under that root. Use lowercase letters, digits and single hyphens. Match the directory name exactly in the YAML front matter:

    ---
    name: review-release
    description: Check a release candidate against its changelog and test plan.
    ---

Give concrete steps, required inputs and a check for completion. Keep long examples in references/ and optional helpers in scripts/. Do not store secrets or grant permissions in instructions. Verify the files, then check /skills in a fresh session.
