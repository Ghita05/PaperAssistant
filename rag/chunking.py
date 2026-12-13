import re


def strip_references(text: str) -> str:
    """Cut the reference list, which matches almost any query and adds noise."""
    matches = list(re.finditer(r"\n\s*(References|REFERENCES|Bibliography)\s*\n", text))
    late = [m for m in matches if m.start() > len(text) * 0.5]
    return text[: late[-1].start()] if late else text


def chunk(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    """Split text into overlapping character windows."""
    step = size - overlap
    pieces = (text[i : i + size] for i in range(0, len(text), step))
    return [p for p in pieces if p.strip()]
    