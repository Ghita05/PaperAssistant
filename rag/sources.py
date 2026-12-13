from pathlib import Path

import arxiv
import pymupdf
import requests

client = arxiv.Client()


def _to_dict(r: arxiv.Result) -> dict:
    return {
        "id": r.get_short_id(),
        "title": r.title,
        "authors": [a.name for a in r.authors][:5],
        "published": r.published.date().isoformat(),
        "abstract": r.summary,
        "pdf_url": r.pdf_url,
    }


def search(query: str, max_results: int = 5) -> list[dict]:
    """Phrase match first, loose match as a fallback (handles typos)."""
    def run(q):
        s = arxiv.Search(query=q, max_results=max_results,
                         sort_by=arxiv.SortCriterion.Relevance)
        return [_to_dict(r) for r in client.results(s)]
    return run(f'all:"{query}"') or run(query)


def get_papers(ids: list[str]) -> list[dict]:
    return [_to_dict(r) for r in client.results(arxiv.Search(id_list=ids))]


def download_text(pdf_url: str, dest: Path) -> str:
    """Download a PDF to dest and return its text."""
    response = requests.get(pdf_url, timeout=30)
    response.raise_for_status()
    dest.write_bytes(response.content)
    with pymupdf.open(dest) as doc:
        return "\n".join(page.get_text() for page in doc)