from pathlib import Path

import arxiv
import chromadb
import pymupdf
import requests
import re
from mcp.server.mcpserver import MCPServer

DATA = Path(__file__).parent / "data"
PDFS = DATA / "pdfs"
PDFS.mkdir(parents=True, exist_ok=True)

mcp = MCPServer("paper-assistant")
client = arxiv.Client()
db = chromadb.PersistentClient(path=str(DATA / "chroma"))
papers = db.get_or_create_collection("papers")


def _search(q: str, max_results: int) -> list:
    search = arxiv.Search(query=q, max_results=max_results,
                          sort_by=arxiv.SortCriterion.Relevance)
    return list(client.results(search))

@mcp.tool()
def search_arxiv(query: str, max_results: int = 5) -> list[dict]:
    """Search arXiv for papers matching the query, most relevant first."""
    results = _search(f'all:"{query}"', max_results) or _search(query, max_results)
    return [
        {
            "id": r.get_short_id(),
            "title": r.title,
            "authors": [a.name for a in r.authors][:5],
            "published": r.published.date().isoformat(),
            "abstract": r.summary[:800],
        }
        for r in results
    ]

def strip_references(text: str) -> str:
    """Cut the reference list, which matches almost any query and adds noise."""
    matches = list(re.finditer(r"\n\s*(References|REFERENCES|Bibliography)\s*\n", text))
    # use the last match in the second half, so a "References" mention early on doesn't cut the paper
    late = [m for m in matches if m.start() > len(text) * 0.5]
    return text[: late[-1].start()] if late else text


def chunk(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    """Split text into overlapping character windows."""
    step = size - overlap
    pieces = (text[i : i + size] for i in range(0, len(text), step))
    return [p for p in pieces if p.strip()]


@mcp.tool()
def ingest_paper(arxiv_id: str) -> str:
    """Download an arXiv paper, split it into chunks and store it for Q&A."""
    paper = next(client.results(arxiv.Search(id_list=[arxiv_id])))
    pdf_path = PDFS / f"{arxiv_id}.pdf"
    response = requests.get(paper.pdf_url, timeout=30)
    response.raise_for_status()
    pdf_path.write_bytes(response.content)
    with pymupdf.open(pdf_path) as doc:
        text = "\n".join(page.get_text() for page in doc)
    chunks = chunk(strip_references(text))
    papers.upsert(
        ids=[f"{arxiv_id}-{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[
            {"arxiv_id": arxiv_id, "title": paper.title, "chunk": i}
            for i in range(len(chunks))
        ],
    )
    return f"Ingested '{paper.title}' as {len(chunks)} chunks."


@mcp.tool()
def list_library() -> list[dict]:
    """List the papers already ingested into the local library."""
    titles = {}
    for m in papers.get(include=["metadatas"])["metadatas"]:
        titles.setdefault(m["arxiv_id"], m["title"])
    return [{"id": k, "title": v} for k, v in titles.items()]


@mcp.tool()
def ask_papers(question: str, paper_ids: list[str] | None = None, top_k: int = 6) -> list[dict]:
    """Find the passages in the library most relevant to a question.

    Returns text chunks with their paper title and chunk number so the answer
    can cite its sources. Optionally limit the search to specific arXiv IDs.
    """
    where = {"arxiv_id": {"$in": paper_ids}} if paper_ids else None
    results = papers.query(query_texts=[question], n_results=top_k, where=where)
    return [
        {
            "paper": meta["title"],
            "arxiv_id": meta["arxiv_id"],
            "chunk": meta["chunk"],
            "relevance": round(1 - dist, 3),
            "text": doc,
        }
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]

ASPECTS = {
    "method": "proposed method, approach, architecture",
    "data": "dataset, benchmark, experimental setup",
    "results": "results, performance, findings, comparison with baselines",
    "limitations": "limitations, future work",
}


@mcp.tool()
def compare_papers(paper_ids: list[str], per_aspect: int = 2) -> list[dict]:
    """Get a structured view of 2-4 ingested papers for side-by-side comparison.

    For each paper returns its title, abstract, and the most relevant passages
    about its method, data, results and limitations, each with a chunk number.
    """
    meta = {r.get_short_id(): r for r in client.results(arxiv.Search(id_list=paper_ids))}
    out = []
    for pid in paper_ids:
        paper = meta.get(pid)
        entry = {
            "arxiv_id": pid,
            "title": paper.title if paper else None,
            "abstract": paper.summary if paper else None,
        }
        for aspect, query in ASPECTS.items():
            res = papers.query(
                query_texts=[query], n_results=per_aspect, where={"arxiv_id": pid}
            )
            entry[aspect] = [
                {"chunk": m["chunk"], "text": d}
                for d, m in zip(res["documents"][0], res["metadatas"][0])
            ]
        out.append(entry)
    return out

if __name__ == "__main__":
    mcp.run()