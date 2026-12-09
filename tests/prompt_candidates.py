"""Candidate answer prompts, read from `data/prompt_eval/answer_prompts.json`.

`current` is the app's own ANSWER_SYSTEM with the plain excerpt format. (It already holds the
worked examples that won the first comparison, so no `examples` entry is kept.) Every other name is
an entry with an `excerpts` format (`plain`: `[S1] file, pages` then the text; `tagged`:
`<chunk-S1>` containers) and either a full `system` text or `extends` another prompt with
`append`ed text.
"""

import json
from pathlib import Path

from paperbookai.models import ANSWER_SYSTEM

PROMPTS_PATH = Path(__file__).parent / "data" / "prompt_eval" / "answer_prompts.json"


def load_prompt(name: str, path: Path = PROMPTS_PATH) -> tuple[str, bool]:
    """The system prompt and whether the excerpts are tagged."""
    if name == "current":
        return ANSWER_SYSTEM, False
    
    entries = json.loads(path.read_text(encoding="utf-8"))
    entry = entries[name]

    if entry["excerpts"] not in ("plain", "tagged"):
        raise ValueError(f"{name}: excerpts must be 'plain' or 'tagged'")
    if "extends" in entry:
        base, _ = load_prompt(entry["extends"], path)
        system = base + entry["append"]
    else:
        system = entry["system"]
        
    return system, entry["excerpts"] == "tagged"
