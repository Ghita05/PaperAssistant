from pathlib import Path

import arxiv
import chromadb
import pymupdf
import requests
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
    chunks = chunk(text)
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

if __name__ == "__main__":
    mcp.run()