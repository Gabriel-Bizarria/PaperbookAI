from dataclasses import dataclass
from rich.console import Console
from rich.text import Text
from paperbookai.models import Notebook
from paperbookai.ui.answer import stream_answer
from paperbookai.ui.style import Core, Prompts, strip_controls

"""The slash commands of the chat prompt and the dispatcher for a typed line."""

@dataclass
class ChatContext:
    core: Core
    prompts: Prompts
    console: Console
    notebook: Notebook


COMMANDS: dict[str, str] = {
    "/back": "Back to the notebook list",
    "/help": "Show this list",
}


def _say(console: Console, text: str, style: str | None = None) -> None:
    console.print(Text(strip_controls(text), style=style or ""))


def cmd_help(ctx: ChatContext) -> None:
    width = max(len(usage) for usage in COMMANDS)

    for usage, text in COMMANDS.items():
        line = Text("  ")
        line.append(usage.ljust(width), style="bold")
        line.append(f"  {text}")
        ctx.console.print(line)
    _say(ctx.console, "Anything else is a question about this notebook's documents.", "muted")


def handle_line(ctx: ChatContext, line: str) -> bool:
    """Run one typed line. Returns False for /back, True otherwise."""
    line = line.strip()

    if not line:
        return True
    if not line.startswith("/"):
        stream_answer(ctx.console, ctx.core, ctx.notebook.id, line)
        return True
    
    name, _, _ = line.partition(" ")
    
    if name == "/back":
        return False
    if name == "/help":
        cmd_help(ctx)
    else:
        _say(ctx.console, f"Unknown command {name}. /help lists them.", "error")
    return True
