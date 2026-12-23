"""Load prompt text from markdown files under the prompts/ directory."""

from pathlib import Path

# Resolve the prompts directory relative to this file's location
_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def load_prompt(name: str) -> str:
    """Load a prompt from prompts/{name}.md and return its raw text.

    Args:
        name: Base name of the prompt file without extension (e.g. 'generator_system').

    Returns:
        The raw text content of the markdown file, stripped of leading/trailing
        whitespace. No frontmatter processing is applied.

    Raises:
        FileNotFoundError: If the prompt file does not exist.
    """
    path = _PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {path}. "
            f"Expected one of: {[p.stem for p in _PROMPTS_DIR.glob('*.md')]}"
        )
    return path.read_text(encoding="utf-8").strip()






